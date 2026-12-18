# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Connection to the job backend (Redis + arq queue) shared by the API and the worker."""

import time
from typing import Any, Dict, Optional

from video_analyzer.core.settings import settings
from video_analyzer.jobs.schemas import JobEventType, JobInfo, JobStatus, JobType
from video_analyzer.jobs.store import JobStore
from video_analyzer.utils.logger import logger

QUEUE_NAME = "mvu:arq:queue"
ABORT_SET = "arq:abort"            # arq.constants.abort_jobs_ss; arq polls it to cancel jobs

# arq function that runs each job type (see video_analyzer.jobs.tasks).
JOB_FUNCTIONS = {
    JobType.SUMMARY: "run_summary_job",
    JobType.MEMORY_CONSTRUCT: "run_memory_construct_job",
}


def arq_job_id(job_id: str, attempt: int) -> str:
    """A new arq job per attempt: arq refuses to enqueue an id it still remembers."""
    return f"{job_id}-{attempt}"


class JobBackend:
    """Job store plus the arq queue. ``queue`` is an ``ArqRedis`` (or anything with ``enqueue_job`` and ``zadd``)."""

    def __init__(self, redis, queue):
        self.redis = redis
        self.queue = queue
        self.store = JobStore(redis)

    @classmethod
    async def connect(cls, url: Optional[str] = None) -> Optional["JobBackend"]:
        """Connect to Redis; returns None (and logs) when it is unreachable."""
        url = url or settings.REDIS_URL
        try:
            from arq import create_pool
            from arq.connections import RedisSettings
            from redis import asyncio as aioredis

            redis = aioredis.from_url(url, decode_responses=True, socket_connect_timeout=5)
            await redis.ping()
            queue = await create_pool(RedisSettings.from_dsn(url), default_queue_name=QUEUE_NAME)
        except Exception as e:
            logger.warning("Job backend unavailable (Redis at %s): %s. Async job endpoints are disabled.",
                           _redact_url(url), e)
            return None
        logger.info("Connected to job backend at %s", _redact_url(url))
        return cls(redis, queue)

    async def close(self) -> None:
        for client in (self.queue, self.redis):
            try:
                await client.aclose()
            except Exception:
                pass

    # ------------------------------------------------------------------ lifecycle
    async def submit(self, job_type: JobType, request: Dict[str, Any], memory_id: Optional[str] = None) -> JobInfo:
        info = await self.store.create(job_type, request, memory_id=memory_id)
        await self.enqueue(info.job_id, job_type, attempt=1)
        return info

    async def enqueue(self, job_id: str, job_type: JobType, attempt: int) -> None:
        arq_id = arq_job_id(job_id, attempt)
        await self.store.update(job_id, arq_job_id=arq_id, attempt=attempt)
        await self.queue.enqueue_job(JOB_FUNCTIONS[job_type], job_id, _job_id=arq_id, _queue_name=QUEUE_NAME)

    async def cancel(self, job_id: str) -> JobInfo:
        """Cancel a queued or running job. Queued jobs are cancelled at once; a running job
        stops at its next await and then reports ``cancelled``."""
        raw = await self.store.get_raw(job_id)
        await self.store.update(job_id, cancel_requested=1)
        if raw.get("arq_job_id"):
            await self.queue.zadd(ABORT_SET, {raw["arq_job_id"]: int(time.time() * 1000)})
        if raw.get("status") == JobStatus.QUEUED.value:
            await self.store.emit(job_id, JobEventType.CANCELLED, {"reason": "cancelled before start"})
            await self.store.finish(job_id, JobStatus.CANCELLED)
        return await self.store.get(job_id)

    async def resume(self, job_id: str, reason: str = "resume requested") -> JobInfo:
        """Run a failed or cancelled job again; work already done is reused by the job itself."""
        info = await self.store.get(job_id)
        attempt = info.attempt + 1
        await self.redis.persist(f"mvu:job:{job_id}")
        await self.redis.persist(f"mvu:job:{job_id}:events")
        await self.store.update(job_id, status=JobStatus.QUEUED, error=None, finished_at=None, cancel_requested=0)
        await self.store.emit(job_id, JobEventType.RETRY, {"attempt": attempt, "reason": reason})
        await self.enqueue(job_id, info.type, attempt=attempt)
        return await self.store.get(job_id)


def _redact_url(url: str) -> str:
    """Hide a password in a redis:// URL before logging it."""
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"
