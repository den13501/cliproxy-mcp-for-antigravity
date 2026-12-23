"""In-memory job manager for tracking live & background code reviews."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

JobStatus = Literal["running", "completed", "failed", "cancelled"]
JobType = Literal["review", "ask", "chat"]

MAX_RETAINED_FINISHED_JOBS = 20
MAX_LIVE_BUFFER_CHARS = 24_000
DEFAULT_MAX_RUNNING_REVIEWS = 3


def _append_capped(buf: str, chunk: str, limit: int = MAX_LIVE_BUFFER_CHARS) -> str:
    combined = buf + chunk
    if len(combined) <= limit:
        return combined
    prefix = "...(earlier output trimmed)\n"
    keep = max(0, limit - len(prefix))
    if keep == 0:
        return combined[-limit:]
    return prefix + combined[-keep:]


def _max_running_reviews() -> int:
    raw = os.environ.get("CLIPROXY_MAX_RUNNING_REVIEWS", str(DEFAULT_MAX_RUNNING_REVIEWS)).strip()
    try:
        val = int(raw)
        return max(1, min(val, 20))
    except ValueError:
        return DEFAULT_MAX_RUNNING_REVIEWS


@dataclass
class ReviewJob:
    """State of a single live or background review job."""

    job_id: str
    model: str
    protocol: str
    workspace_dir: str
    explore_effort: str
    final_effort: str
    max_steps: int
    focus: str = ""
    job_type: JobType = "review"
    is_background: bool = True
    status: JobStatus = "running"
    phase: str = "starting"
    current_step: int = 0
    tool_trace: list[str] = field(default_factory=list)
    live_reasoning: str = ""
    live_content: str = ""
    result_text: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    _task: asyncio.Task[None] | None = field(default=None, repr=False)
    _done_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _on_terminal: Callable[[], None] | None = field(default=None, repr=False)
    _on_change: Callable[[], None] | None = field(default=None, repr=False)

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.created_at)

    def _notify_change(self) -> None:
        if self._on_change is not None:
            self._on_change()

    def _finalize(
        self,
        status: JobStatus,
        *,
        result_text: str | None = None,
        error: str | None = None,
    ) -> None:
        if self.status != "running":
            return
        self.status = status
        self.phase = status
        if result_text is not None:
            self.result_text = result_text
        if error is not None:
            self.error = error
        now = time.monotonic()
        self.finished_at = now
        self.last_activity_at = now
        self._done_event.set()
        self._notify_change()
        if self._on_terminal is not None:
            self._on_terminal()

    def update_progress(self, step: int, phase: str, tool_trace: list[str]) -> None:
        prev_step = self.current_step
        prev_phase = self.phase
        self.current_step = step
        self.phase = phase
        self.tool_trace = list(tool_trace)
        self.last_activity_at = time.monotonic()

        if step != prev_step or phase != prev_phase:
            label = f"\n--- [Step {step} · {phase}] ---\n"
            if self.live_reasoning:
                self.live_reasoning = _append_capped(self.live_reasoning, label)
            if phase == "synthesizing":
                self.live_content = ""
        self._notify_change()

    def append_chunk(self, kind: str, text: str) -> None:
        if not text:
            return
        self.last_activity_at = time.monotonic()
        if kind == "reasoning":
            self.live_reasoning = _append_capped(self.live_reasoning, text)
        elif kind == "content":
            self.live_content = _append_capped(self.live_content, text)
        self._notify_change()

    def finish_success(self, result_text: str) -> None:
        self._finalize("completed", result_text=result_text)

    def finish_error(self, error_text: str) -> None:
        self._finalize("failed", error=error_text)

    def finish_cancelled(self) -> None:
        self._finalize("cancelled")

    def to_list_item_dict(self) -> dict[str, Any]:
        """Lightweight summary for frequent Live Monitor polling (omits large text buffers)."""
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "model": self.model,
            "protocol": self.protocol,
            "workspace_dir": self.workspace_dir,
            "focus": self.focus,
            "explore_effort": self.explore_effort,
            "final_effort": self.final_effort,
            "max_steps": self.max_steps,
            "is_background": self.is_background,
            "status": self.status,
            "phase": self.phase,
            "current_step": self.current_step,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "tool_trace": list(self.tool_trace),
            "has_reasoning": bool(self.live_reasoning),
            "has_content": bool(self.live_content),
            "has_result": bool(self.result_text),
            "error": self.error,
        }

    def to_detail_dict(self) -> dict[str, Any]:
        """Full job detail including live reasoning, live output, and final report."""
        data = self.to_list_item_dict()
        data["live_reasoning"] = self.live_reasoning
        data["live_content"] = self.live_content
        data["result_text"] = self.result_text
        return data

    def to_summary_dict(self) -> dict[str, Any]:
        """Backward-compatible alias for lightweight list summary."""
        return self.to_list_item_dict()


class ReviewJobManager:
    """Manages async background and tracked synchronous review jobs inside the MCP server."""

    def __init__(
        self,
        *,
        max_retained_finished: int = MAX_RETAINED_FINISHED_JOBS,
        max_running: int | None = None,
    ) -> None:
        self._jobs: dict[str, ReviewJob] = {}
        self._max_retained_finished = max(1, max_retained_finished)
        self._max_running_override = max_running
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    def _bump_revision(self) -> None:
        self._revision += 1

    def _running_limit(self) -> int:
        if self._max_running_override is not None:
            return max(1, self._max_running_override)
        return _max_running_reviews()

    def _assert_running_capacity(self) -> None:
        running = sum(
            1 for j in self._jobs.values() if j.status == "running" and j.job_type == "review"
        )
        limit = self._running_limit()
        if running >= limit:
            raise RuntimeError(
                f"Maximum concurrent running reviews ({limit}) reached. "
                "Wait for an active review to finish or cancel one first."
            )

    def register_sync(
        self,
        *,
        model: str,
        protocol: str,
        workspace_dir: str,
        explore_effort: str,
        final_effort: str,
        max_steps: int,
        focus: str = "",
        job_type: JobType = "review",
        enforce_capacity: bool = True,
    ) -> ReviewJob:
        """Create a tracked job entry for a synchronous `review_code`, `ask_model`, or `chat_with_model` call."""
        if enforce_capacity and job_type == "review":
            self._assert_running_capacity()
        self._prune_old_jobs()
        job_id = uuid.uuid4().hex[:8]
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None

        job = ReviewJob(
            job_id=job_id,
            model=model,
            protocol=protocol,
            workspace_dir=workspace_dir,
            explore_effort=explore_effort,
            final_effort=final_effort,
            max_steps=max_steps,
            focus=focus,
            job_type=job_type,
            is_background=False,
            _task=current_task,
            _on_terminal=self._prune_old_jobs,
            _on_change=self._bump_revision,
        )
        self._jobs[job_id] = job
        self._bump_revision()
        return job

    def start(
        self,
        runner: Callable[[ReviewJob], Awaitable[str]],
        *,
        model: str,
        protocol: str,
        workspace_dir: str,
        explore_effort: str,
        final_effort: str,
        max_steps: int,
        focus: str = "",
    ) -> ReviewJob:
        self._assert_running_capacity()
        self._prune_old_jobs()
        job_id = uuid.uuid4().hex[:8]
        job = ReviewJob(
            job_id=job_id,
            model=model,
            protocol=protocol,
            workspace_dir=workspace_dir,
            explore_effort=explore_effort,
            final_effort=final_effort,
            max_steps=max_steps,
            focus=focus,
            is_background=True,
            _on_terminal=self._prune_old_jobs,
            _on_change=self._bump_revision,
        )

        async def _execute() -> None:
            try:
                result_text = await runner(job)
                job.finish_success(result_text)
            except asyncio.CancelledError:
                job.finish_cancelled()
                raise
            except Exception as exc:
                job.finish_error(str(exc))

        job._task = asyncio.create_task(_execute(), name=f"review-job-{job_id}")
        self._jobs[job_id] = job
        self._bump_revision()
        return job

    def get(self, job_id: str) -> ReviewJob | None:
        return self._jobs.get(job_id.strip())

    def list_jobs(self, limit: int = 10) -> list[ReviewJob]:
        """Return running jobs first (newest created), then finished jobs (most recently finished)."""
        jobs = list(self._jobs.values())
        jobs.sort(
            key=lambda j: (
                0 if j.status == "running" else 1,
                -(j.created_at if j.status == "running" else (j.finished_at if j.finished_at is not None else j.created_at)),
            )
        )
        return jobs[:limit]

    async def wait(self, job_id: str, wait_seconds: float = 90.0) -> ReviewJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        timeout = max(0.0, min(float(wait_seconds), 120.0))
        if job.status == "running" and timeout > 0:
            try:
                await asyncio.wait_for(job._done_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        return job

    def cancel(self, job_id: str) -> ReviewJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        if job.status == "running":
            if job._task is None:
                raise RuntimeError(
                    f"Cannot cancel job {job.job_id!r}: no active asyncio task is bound to it."
                )
            job._task.cancel()
            job.finish_cancelled()
        return job

    def _prune_old_jobs(self) -> None:
        finished = [j for j in self._jobs.values() if j.status != "running"]
        if len(finished) <= self._max_retained_finished:
            return
        finished.sort(key=lambda j: j.finished_at if j.finished_at is not None else j.created_at)
        for old in finished[: len(finished) - self._max_retained_finished]:
            self._jobs.pop(old.job_id, None)
