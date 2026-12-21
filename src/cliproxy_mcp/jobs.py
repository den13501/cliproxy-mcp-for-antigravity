"""In-memory job manager for tracking live & background code reviews."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

JobStatus = Literal["running", "completed", "failed", "cancelled"]

MAX_RETAINED_FINISHED_JOBS = 20
MAX_LIVE_BUFFER_CHARS = 24_000


def _append_capped(buf: str, chunk: str, limit: int = MAX_LIVE_BUFFER_CHARS) -> str:
    combined = buf + chunk
    if len(combined) > limit:
        return "...(earlier output trimmed)\n" + combined[-limit:]
    return combined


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

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.created_at)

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
                # Start fresh output buffer for the final synthesis report
                self.live_content = ""

    def append_chunk(self, kind: str, text: str) -> None:
        if not text:
            return
        self.last_activity_at = time.monotonic()
        if kind == "reasoning":
            self.live_reasoning = _append_capped(self.live_reasoning, text)
        elif kind == "content":
            self.live_content = _append_capped(self.live_content, text)

    def finish_success(self, result_text: str) -> None:
        self.result_text = result_text
        self.status = "completed"
        self.phase = "completed"
        self.finished_at = time.monotonic()
        self.last_activity_at = self.finished_at
        self._done_event.set()

    def finish_error(self, error_text: str) -> None:
        self.error = error_text
        self.status = "failed"
        self.phase = "failed"
        self.finished_at = time.monotonic()
        self.last_activity_at = self.finished_at
        self._done_event.set()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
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
            "live_reasoning": self.live_reasoning,
            "live_content": self.live_content,
            "result_text": self.result_text,
            "error": self.error,
        }


class ReviewJobManager:
    """Manages async background and tracked synchronous review jobs inside the MCP server."""

    def __init__(self) -> None:
        self._jobs: dict[str, ReviewJob] = {}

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
    ) -> ReviewJob:
        """Create a tracked job entry for a synchronous `review_code` call."""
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
            is_background=False,
        )
        self._jobs[job_id] = job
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
        )

        async def _execute() -> None:
            try:
                result_text = await runner(job)
                job.finish_success(result_text)
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.phase = "cancelled"
                job.finished_at = time.monotonic()
                job._done_event.set()
                raise
            except Exception as exc:
                job.finish_error(str(exc))

        job._task = asyncio.create_task(_execute(), name=f"review-job-{job_id}")
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> ReviewJob | None:
        return self._jobs.get(job_id.strip())

    def list_jobs(self, limit: int = 10) -> list[ReviewJob]:
        """Return running jobs first, then newest finished jobs."""
        jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: (0 if j.status == "running" else 1, -j.created_at))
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
        if job.status == "running" and job._task is not None:
            job._task.cancel()
            job.status = "cancelled"
            job.phase = "cancelled"
            job.finished_at = time.monotonic()
            job._done_event.set()
        return job

    def _prune_old_jobs(self) -> None:
        finished = [j for j in self._jobs.values() if j.status != "running"]
        if len(finished) <= MAX_RETAINED_FINISHED_JOBS:
            return
        finished.sort(key=lambda j: j.created_at)
        for old in finished[: len(finished) - MAX_RETAINED_FINISHED_JOBS]:
            self._jobs.pop(old.job_id, None)
