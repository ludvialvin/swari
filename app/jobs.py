"""Background jobs for long-running synthesis.

A request that would take minutes should not hold an HTTP connection open, so
long text goes through a job instead:

    POST /api/jobs            -> {"id": ..., "status": "queued"}
    GET  /api/jobs/{id}       -> progress, result URL when finished
    DELETE /api/jobs/{id}     -> cancel (best effort) and forget

The runner is in-process: a bounded thread pool, a dict of job records, and a
reaper that forgets finished jobs after a retention window. That is honest about
its scope - a single-process deployment is the target. For multi-worker setups
this would need a real queue (Redis/RQ, Celery), which the README calls out.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Job:
    """One unit of background work."""

    id: str
    kind: str
    status: str = STATUS_QUEUED
    progress: float = 0.0
    message: str = ""
    created_at: str = field(default_factory=_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    cancel_requested: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": round(float(self.progress), 3),
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "params": dict(self.params),
        }

    @property
    def finished(self) -> bool:
        return self.status in {STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED}


class JobManager:
    """Bounded executor plus an in-memory registry of jobs."""

    def __init__(
        self,
        max_workers: int = 2,
        retention_seconds: float = 3600.0,
    ) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)), thread_name_prefix="swari-job"
        )
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._retention = max(60.0, float(retention_seconds))
        self._max_workers = max(1, int(max_workers))

    # ------------------------------------------------------------------ public
    def submit(
        self,
        kind: str,
        func: Callable[[Job], dict[str, Any]],
        *,
        params: dict[str, Any] | None = None,
    ) -> Job:
        """Queue ``func``; it receives the job so it can report progress."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=dict(params or {}))
        with self._lock:
            self._reap_locked()
            self._jobs[job.id] = job
        self._executor.submit(self._run, job, func)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, limit: int = 50) -> list[Job]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)
        return jobs[:limit]

    def cancel(self, job_id: str) -> Job | None:
        """Mark the job cancelled; running work notices at its next checkpoint."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if not job.finished:
                job.cancel_requested = True
                job.status = STATUS_CANCELLED
                job.message = "Dibatalkan oleh pengguna."
                job.finished_at = _now_iso()
            return job

    def forget(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            jobs = list(self._jobs.values())
        return {
            "jobs_total": len(jobs),
            "jobs_running": sum(1 for job in jobs if job.status in {STATUS_QUEUED, STATUS_RUNNING}),
            "max_workers": self._max_workers,
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ----------------------------------------------------------------- internal
    def _run(self, job: Job, func: Callable[[Job], dict[str, Any]]) -> None:
        if job.cancel_requested:
            return
        job.status = STATUS_RUNNING
        job.started_at = _now_iso()
        job.message = "Memproses…"
        try:
            result = func(job)
            if job.cancel_requested:
                return
            job.result = result
            job.progress = 1.0
            job.status = STATUS_DONE
            job.message = "Selesai."
        except Exception as exc:  # noqa: BLE001 - job failures must not kill the worker
            logger.exception("job %s failed", job.id)
            if not job.cancel_requested:
                job.status = STATUS_FAILED
                job.error = str(exc)
                job.message = "Gagal."
        finally:
            job.finished_at = job.finished_at or _now_iso()

    def _reap_locked(self) -> None:
        """Drop finished jobs past the retention window (call under the lock)."""
        cutoff = time.time() - self._retention
        stale: list[str] = []
        for job_id, job in self._jobs.items():
            if not job.finished:
                continue
            stamp = job.finished_at or job.created_at
            try:
                finished_epoch = datetime.fromisoformat(stamp).timestamp()
            except ValueError:  # pragma: no cover - defensive
                continue
            if finished_epoch < cutoff:
                stale.append(job_id)
        for job_id in stale:
            self._jobs.pop(job_id, None)
