# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The job worker.

``SERVICE_ROLE=all`` runs it inside the API process (started from the FastAPI lifespan);
``SERVICE_ROLE=worker`` runs it alone::

    python -m video_analyzer.jobs.worker
"""

import asyncio
import time
from typing import Any, Dict, Optional

from video_analyzer.core.settings import settings
from video_analyzer.jobs.backend import QUEUE_NAME, JobBackend
from video_analyzer.jobs.context import install_job_log_handler
from video_analyzer.jobs.schemas import JobStatus
from video_analyzer.jobs.tasks import run_memory_construct_job, run_summary_job
from video_analyzer.utils.logger import logger

# A running job whose heartbeat is older than this is treated as orphaned by a crashed worker.
_STALE_AFTER_S_FACTOR = 4


def create_worker(backend: JobBackend, *, handle_signals: bool):
    from arq.worker import Worker

    async def on_startup(ctx: Dict[str, Any]) -> None:
        ctx["job_store"] = backend.store
        ctx["job_backend"] = backend
        install_job_log_handler(logger)
        ctx["recovery_task"] = asyncio.create_task(_recovery_loop(backend))

    async def on_shutdown(ctx: Dict[str, Any]) -> None:
        task: Optional[asyncio.Task] = ctx.get("recovery_task")
        if task:
            task.cancel()

    return Worker(
        functions=[run_summary_job, run_memory_construct_job],
        redis_pool=backend.queue,
        queue_name=QUEUE_NAME,
        on_startup=on_startup,
        on_shutdown=on_shutdown,
        handle_signals=handle_signals,
        max_jobs=settings.JOB_MAX_CONCURRENT,
        job_timeout=settings.JOB_TIMEOUT_S,
        max_tries=settings.JOB_MAX_TRIES,
        keep_result=60,                 # results live in the job store, not in arq
        allow_abort_jobs=True,
    )


async def recover_orphaned_jobs(backend: JobBackend, now: Optional[float] = None) -> int:
    """Re-queue running jobs whose worker died without a graceful shutdown (a graceful one
    re-queues its jobs itself). Returns how many were re-queued."""
    now = now or time.time()
    stale_after = settings.JOB_HEARTBEAT_S * _STALE_AFTER_S_FACTOR
    recovered = 0
    for job_id in await backend.store.running_job_ids():
        raw = await backend.store.get_raw(job_id)
        heartbeat = float(raw.get("heartbeat_at") or raw.get("updated_at") or 0)
        if now - heartbeat < stale_after:
            continue
        logger.warning("Job %s lost its worker (no heartbeat for %.0fs); re-queueing", job_id, now - heartbeat)
        await backend.resume(job_id, reason="worker crashed")
        recovered += 1
    return recovered


async def cleanup_memories(backend: JobBackend) -> list:
    """MEMORY_AUTO_CLEANUP: apply the retain rules, never touching memories being built."""
    from video_analyzer.memory.construct import lock_key, memory_store

    store = memory_store()
    building = [m["memory_id"] for m in store.list() if await backend.redis.get(lock_key(m["memory_id"]))]
    return await asyncio.to_thread(store.cleanup, max_count=settings.MEMORY_RETAIN_MAX_COUNT,
                                   max_days=settings.MEMORY_RETAIN_MAX_DAYS, skip=building)


async def cleanup_videos(backend: JobBackend) -> list:
    """Uploads without persist that no queued or running job uses, older than VIDEO_ASSET_TTL_H."""
    from video_analyzer.utils.video_assets import AssetStore

    in_use = []
    for status in (JobStatus.QUEUED, JobStatus.RUNNING):
        jobs, _ = await backend.store.list(status=status, limit=500)
        for j in jobs:
            in_use.append((await backend.store.get_request(j.job_id) or {}).get("video"))
    return await asyncio.to_thread(AssetStore().cleanup, settings.VIDEO_ASSET_TTL_H, [p for p in in_use if p])


async def _recovery_loop(backend: JobBackend) -> None:
    last_cleanup = last_video_cleanup = 0.0
    while True:
        try:
            await recover_orphaned_jobs(backend)
        except Exception as e:
            logger.warning("Orphaned job recovery failed: %s", e)
        if settings.MEMORY_AUTO_CLEANUP and time.time() - last_cleanup > settings.MEMORY_CLEANUP_INTERVAL_H * 3600:
            last_cleanup = time.time()
            try:
                await cleanup_memories(backend)
            except Exception as e:
                logger.warning("Memory cleanup failed: %s", e)
        if time.time() - last_video_cleanup > 3600:
            last_video_cleanup = time.time()
            try:
                await cleanup_videos(backend)
            except Exception as e:
                logger.warning("Video cleanup failed: %s", e)
        await asyncio.sleep(settings.JOB_HEARTBEAT_S * _STALE_AFTER_S_FACTOR)


class EmbeddedWorker:
    """The worker running as a task inside the API process."""

    def __init__(self, backend: JobBackend):
        self.worker = create_worker(backend, handle_signals=False)
        self.task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self.task = asyncio.create_task(self.worker.async_run())
        logger.info("Job worker started in the API process (max %d concurrent jobs)", settings.JOB_MAX_CONCURRENT)

    async def stop(self) -> None:
        await self.worker.close()
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass


async def _main() -> None:
    backend = await JobBackend.connect()
    if backend is None:
        raise SystemExit(f"Cannot start the job worker: Redis at {settings.REDIS_URL} is unreachable")
    worker = create_worker(backend, handle_signals=True)
    try:
        await worker.main()
    finally:
        await worker.close()
        await backend.close()


if __name__ == "__main__":
    asyncio.run(_main())
