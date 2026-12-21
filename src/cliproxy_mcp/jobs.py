"""In-memory background job manager for long-running code reviews (>3 min MCP timeout)."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

JobStatus = Literal["running", "completed", "failed", "cancelled"]

MAX_RETAINED_FINISHED_JOBS = 20


@dataclass
class ReviewJob:
    """State of a single background review job."""

    job_id: str
    model: str
    protocol: str
    workspace_dir: str
    explore_effort: str
    final_effort: str
    max_steps: int
    status: JobStatus = "running"
    phase: str = "starting"
    current_step: int = 0
    tool_trace: list[str] = field(default_factory=list)
    result_text: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    _task: asyncio.Task[None] | None = field(default=None, repr=False)
    _done_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.created_at)

    def update_progress(self, step: int, phase: str, tool_trace: list[str]) -> None:
        self.current_step = step
        self.phase = phase
        self.tool_trace = list(tool_trace)


class ReviewJobManager:
    """Manages async background review tasks inside the MCP server process."""

    def __init__(self) -> None:
        self._jobs: dict[str, ReviewJob] = {}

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
        )

        async def _execute() -> None:
            try:
                job.result_text = await runner(job)
                job.status = "completed"
                job.phase = "completed"
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.phase = "cancelled"
                raise
            except Exception as exc:
                job.status = "failed"
                job.phase = "failed"
                job.error = str(exc)
            finally:
                job.finished_at = time.monotonic()
                job._done_event.set()

        job._task = asyncio.create_task(_execute(), name=f"review-job-{job_id}")
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> ReviewJob | None:
        return self._jobs.get(job_id.strip())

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
