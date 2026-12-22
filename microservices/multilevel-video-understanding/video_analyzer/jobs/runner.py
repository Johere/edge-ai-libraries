# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Runs one attempt of a job: status transitions, heartbeat, cancellation and errors.

Job bodies (see ``tasks.py``) only do the work and report progress through ``JobHandle``.
"""

import asyncio
import time
from typing import Any, Awaitable, Callable, Dict, Optional

from fastapi import HTTPException

from video_analyzer.core.settings import settings
from video_analyzer.jobs.context import JobContext, reset_current_job, set_current_job
from video_analyzer.jobs.schemas import JobEventType, JobProgress, JobStatus
from video_analyzer.jobs.store import JobStore
from video_analyzer.utils.logger import logger
from video_analyzer.utils.video_assets import AssetStore

_MAX_ERROR_CHARS = 2000


class JobHandle:
    """What a job body sees: its request, and ways to report stage, progress and events."""

    def __init__(self, store: JobStore, job_id: str, request: Dict[str, Any], attempt: int):
        self.store = store
        self.job_id = job_id
        self.request = request
        self.attempt = attempt
        self.progress = JobProgress()
        self._stage_started_at: Optional[float] = None

    async def emit(self, event_type: JobEventType, data: Optional[Dict[str, Any]] = None) -> None:
        await self.store.emit(self.job_id, event_type, data)

    async def set_stage(self, stage: str, **data: Any) -> None:
        self._stage_started_at = time.time()
        self.progress.phase_pct = 0.0
        await self.store.update(self.job_id, stage=stage, progress=self.progress, eta_s=None)
        await self.emit(JobEventType.STAGE_STARTED, {"stage": stage, **data})

    async def finish_stage(self, stage: str, **data: Any) -> None:
        await self.emit(JobEventType.STAGE_FINISHED, {"stage": stage, **data})

    async def report(self, *, phase_done: int, phase_total: int, overall_pct: float,
                     eta_s: Optional[float] = None) -> None:
        """Update progress. Without ``eta_s`` the ETA is the rest of the current stage at its
        throughput so far."""
        self.progress.phase_pct = round(100.0 * phase_done / phase_total, 1) if phase_total else 0.0
        self.progress.overall_pct = round(min(100.0, overall_pct), 1)
        if eta_s is None and self._stage_started_at and phase_done and phase_total:
            eta_s = (time.time() - self._stage_started_at) / phase_done * (phase_total - phase_done)
        await self.store.update(self.job_id, progress=self.progress,
                                eta_s=round(eta_s, 1) if eta_s is not None else None)


JobBody = Callable[[JobHandle], Awaitable[Dict[str, Any]]]


async def _heartbeat(store: JobStore, job_id: str) -> None:
    while True:
        try:
            await store.heartbeat(job_id)
        except Exception as e:                # a missed beat only delays crash recovery
            logger.debug("Job heartbeat failed: %s", e)
        await asyncio.sleep(settings.JOB_HEARTBEAT_S)


def _error_text(e: BaseException) -> str:
    if isinstance(e, HTTPException):
        detail = e.detail
        if isinstance(detail, dict):
            text = f"{detail.get('error_message', '')}: {detail.get('details', '')}".strip(": ")
        else:
            text = str(detail)
    else:
        text = f"{type(e).__name__}: {e}"
    return text[:_MAX_ERROR_CHARS]


async def _record_interruption(store: JobStore, job_ctx: JobContext, job_id: str, job_try: int) -> None:
    """A cancelled attempt: either the user cancelled the job, or the worker is shutting down."""
    await job_ctx.drain()
    if (await store.get_raw(job_id)).get("cancel_requested") == "1":
        await store.emit(job_id, JobEventType.CANCELLED, {"reason": "cancelled by request"})
        await store.finish(job_id, JobStatus.CANCELLED)
    elif job_try >= settings.JOB_MAX_TRIES:
        # arq gives up silently after max tries; record the failure ourselves.
        error = f"Interrupted by worker shutdown {job_try} times; resume the job to continue"
        await store.emit(job_id, JobEventType.ERROR, {"message": error})
        await store.finish(job_id, JobStatus.FAILED, error=error)
    else:
        await store.update(job_id, status=JobStatus.QUEUED)
        await store.emit(job_id, JobEventType.LOG,
                         {"level": "WARNING", "msg": "Worker is shutting down; the job will continue after restart"})


async def run_job(ctx: Dict[str, Any], job_id: str, body: JobBody) -> None:
    """Entry point of every arq job function. ``ctx`` is the arq worker context."""
    store: JobStore = ctx["job_store"]
    raw = await store.get_raw(job_id)
    if not raw:
        logger.warning("Job %s has no record (expired?), skipping", job_id)
        return
    if raw.get("arq_job_id") and ctx.get("job_id") and raw["arq_job_id"] != ctx["job_id"]:
        logger.info("Skipping stale attempt %s of job %s (current: %s)", ctx["job_id"], job_id, raw["arq_job_id"])
        return
    if JobStatus(raw["status"]).is_terminal:
        return

    attempt = int(raw.get("attempt") or 1)
    job_try = int(ctx.get("job_try") or 1)
    if job_try > 1:
        await store.emit(job_id, JobEventType.RETRY, {"attempt": attempt, "reason": "worker restarted"})
    now = time.time()
    await store.update(job_id, status=JobStatus.RUNNING, started_at=raw.get("started_at") or now, error=None,
                       attempt_started_at=now)
    await store.heartbeat(job_id)

    handle = JobHandle(store, job_id, await store.get_request(job_id), attempt)
    job_ctx = JobContext(store, job_id)
    token = set_current_job(job_ctx)
    heartbeat = asyncio.create_task(_heartbeat(store, job_id))
    try:
        result = await body(handle)
    except asyncio.CancelledError:
        # Shielded: awaits inside a cancelled task may be cancelled again before the state is recorded.
        await asyncio.shield(_record_interruption(store, job_ctx, job_id, job_try))
        raise
    except Exception as e:
        if not isinstance(e, HTTPException):
            logger.exception("Job %s failed", job_id)
        error = _error_text(e)
        await job_ctx.drain()
        await store.emit(job_id, JobEventType.ERROR, {"message": error})
        await store.finish(job_id, JobStatus.FAILED, error=error)
    else:
        handle.progress.overall_pct = 100.0
        await store.update(job_id, progress=handle.progress, eta_s=0)
        await job_ctx.drain()
        await store.emit(job_id, JobEventType.COMPLETED, {})
        await store.finish(job_id, JobStatus.COMPLETED, result=result)
        try:                                       # an uploaded video without persist is done with
            await asyncio.to_thread(AssetStore().release, handle.request.get("video"))
        except Exception as e:  # noqa: BLE001 - never fail a completed job over its upload
            logger.warning("Could not release the uploaded video of job %s: %s", job_id, e)
    finally:
        heartbeat.cancel()
        reset_current_job(token)
        await asyncio.shield(store.add_run_time(job_id, time.time() - now))
