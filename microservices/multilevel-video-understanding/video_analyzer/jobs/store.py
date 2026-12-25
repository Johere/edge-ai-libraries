# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Job records and event streams in Redis.

Layout (all keys prefixed with ``mvu:``):

- ``mvu:job:<id>``         hash: the job record (status, stage, progress, request, ...)
- ``mvu:job:<id>:events``  stream: the job's events; entry ids are the polling cursors
- ``mvu:jobs``             sorted set: job ids scored by creation time, for listing

Records and streams of finished jobs expire after ``JOB_EVENT_TTL_S``. Redis only holds
coordination state; job outputs that must survive (memory artifacts) live on disk.
"""

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from video_analyzer.core.settings import settings
from video_analyzer.jobs.schemas import (
    JobEvent,
    JobEventType,
    JobInfo,
    JobProgress,
    JobStatus,
    JobType,
)

_PREFIX = "mvu:"
JOBS_INDEX_KEY = _PREFIX + "jobs"

# Hash fields stored as JSON text.
_JSON_FIELDS = ("progress", "result", "request")


def _job_key(job_id: str) -> str:
    return f"{_PREFIX}job:{job_id}"


def _events_key(job_id: str) -> str:
    return f"{_PREFIX}job:{job_id}:events"


def _encode(fields: Dict[str, Any]) -> Dict[str, str]:
    out = {}
    for k, v in fields.items():
        if k in _JSON_FIELDS:
            out[k] = json.dumps(v.model_dump() if hasattr(v, "model_dump") else v, ensure_ascii=False)
        elif v is None:
            out[k] = ""
        elif hasattr(v, "value"):          # enums
            out[k] = str(v.value)
        else:
            out[k] = str(v)
    return out


def _float_or_none(v: Optional[str]) -> Optional[float]:
    return float(v) if v else None


def _run_seconds(raw: Dict[str, str]) -> float:
    """Closed attempts plus the running one. Records from before run time was kept: first start to end."""
    now = time.time()
    if "run_seconds" not in raw and not raw.get("attempt_started_at"):
        start = _float_or_none(raw.get("started_at"))
        return (_float_or_none(raw.get("finished_at")) or now) - start if start else 0.0
    run = float(raw.get("run_seconds") or 0)
    if raw.get("attempt_started_at"):
        run += now - float(raw["attempt_started_at"])
    return run


class JobStore:
    """Async access to job records and events. ``redis`` must use ``decode_responses=True``."""

    def __init__(self, redis):
        self.redis = redis

    # ------------------------------------------------------------------ records
    async def create(self, job_type: JobType, request: Dict[str, Any], memory_id: Optional[str] = None) -> JobInfo:
        job_id = uuid.uuid4().hex
        now = time.time()
        fields = {
            "job_id": job_id,
            "type": job_type,
            "status": JobStatus.QUEUED,
            "stage": None,
            "progress": JobProgress(),
            "request": request,
            "memory_id": memory_id,
            "attempt": 1,
            "created_at": now,
            "updated_at": now,
        }
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(_job_key(job_id), mapping=_encode(fields))
            pipe.zadd(JOBS_INDEX_KEY, {job_id: now})
            await pipe.execute()
        return await self.get(job_id)

    async def get_raw(self, job_id: str) -> Dict[str, str]:
        return await self.redis.hgetall(_job_key(job_id))

    async def get(self, job_id: str) -> Optional[JobInfo]:
        raw = await self.get_raw(job_id)
        return self._to_info(raw) if raw else None

    async def get_request(self, job_id: str) -> Dict[str, Any]:
        raw = await self.redis.hget(_job_key(job_id), "request")
        return json.loads(raw) if raw else {}

    async def update(self, job_id: str, **fields: Any) -> None:
        fields["updated_at"] = time.time()
        await self.redis.hset(_job_key(job_id), mapping=_encode(fields))

    async def add_run_time(self, job_id: str, seconds: float) -> None:
        """Close the running attempt: its time goes into run_seconds."""
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hincrbyfloat(_job_key(job_id), "run_seconds", max(0.0, seconds))
            pipe.hset(_job_key(job_id), "attempt_started_at", "")
            await pipe.execute()

    async def heartbeat(self, job_id: str) -> None:
        await self.redis.hset(_job_key(job_id), "heartbeat_at", str(time.time()))

    async def finish(self, job_id: str, status: JobStatus, *, error: Optional[str] = None,
                     result: Optional[Dict[str, Any]] = None) -> None:
        """Move a job to a terminal state and start the expiry clock on its record and events."""
        now = time.time()
        fields: Dict[str, Any] = {"status": status, "finished_at": now, "updated_at": now, "error": error}
        if result is not None:
            fields["result"] = result
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(_job_key(job_id), mapping=_encode(fields))
            pipe.expire(_job_key(job_id), settings.JOB_EVENT_TTL_S)
            pipe.expire(_events_key(job_id), settings.JOB_EVENT_TTL_S)
            await pipe.execute()

    async def list(self, status: Optional[JobStatus] = None, job_type: Optional[JobType] = None,
                   limit: int = 50, cursor: Optional[str] = None) -> Tuple[List[JobInfo], Optional[str]]:
        """Newest first. ``cursor`` is an opaque offset into the index returned by the previous page."""
        offset = int(cursor) if cursor else 0
        jobs: List[JobInfo] = []
        batch = max(limit, 50)
        while len(jobs) < limit:
            ids = await self.redis.zrevrange(JOBS_INDEX_KEY, offset, offset + batch - 1)
            if not ids:
                return jobs, None
            for i, job_id in enumerate(ids):
                raw = await self.get_raw(job_id)
                if not raw:                                  # record expired: drop it from the index
                    await self.redis.zrem(JOBS_INDEX_KEY, job_id)
                    continue
                info = self._to_info(raw)
                if (status is None or info.status == status) and (job_type is None or info.type == job_type):
                    jobs.append(info)
                    if len(jobs) == limit:
                        return jobs, str(offset + i + 1)
            offset += len(ids)
        return jobs, str(offset)

    async def running_job_ids(self) -> List[str]:
        out = []
        for job_id in await self.redis.zrange(JOBS_INDEX_KEY, 0, -1):
            if await self.redis.hget(_job_key(job_id), "status") == JobStatus.RUNNING.value:
                out.append(job_id)
        return out

    @staticmethod
    def _to_info(raw: Dict[str, str]) -> JobInfo:
        result = raw.get("result")
        return JobInfo(
            job_id=raw["job_id"],
            type=JobType(raw["type"]),
            status=JobStatus(raw["status"]),
            stage=raw.get("stage") or None,
            progress=JobProgress(**json.loads(raw["progress"])) if raw.get("progress") else JobProgress(),
            eta_s=_float_or_none(raw.get("eta_s")),
            error=raw.get("error") or None,
            attempt=int(raw.get("attempt") or 1),
            memory_id=raw.get("memory_id") or None,
            result=json.loads(result) if result else None,
            created_at=float(raw["created_at"]),
            updated_at=float(raw["updated_at"]),
            started_at=_float_or_none(raw.get("started_at")),
            finished_at=_float_or_none(raw.get("finished_at")),
            run_seconds=_run_seconds(raw),
        )

    # ------------------------------------------------------------------ events
    async def emit(self, job_id: str, event_type: JobEventType, data: Optional[Dict[str, Any]] = None) -> str:
        fields = {
            "ts": str(time.time()),
            "type": event_type.value,
            "data": json.dumps(data or {}, ensure_ascii=False),
        }
        return await self.redis.xadd(_events_key(job_id), fields, maxlen=settings.JOB_EVENT_MAXLEN, approximate=True)

    async def events(self, job_id: str, cursor: Optional[str] = None, limit: int = 100) -> List[JobEvent]:
        """Events strictly after ``cursor`` (all events when ``cursor`` is None)."""
        start = f"({cursor}" if cursor else "-"
        entries = await self.redis.xrange(_events_key(job_id), min=start, max="+", count=limit)
        return [self._to_event(entry_id, fields) for entry_id, fields in entries]

    async def wait_events(self, job_id: str, cursor: Optional[str], block_ms: int, limit: int = 100) -> List[JobEvent]:
        """Like ``events`` but blocks up to ``block_ms`` when there is nothing new."""
        resp = await self.redis.xread({_events_key(job_id): cursor or "0-0"}, count=limit, block=block_ms)
        if not resp:
            return []
        _, entries = resp[0]
        return [self._to_event(entry_id, fields) for entry_id, fields in entries]

    async def all_events(self, job_id: str, event_type: Optional[JobEventType] = None) -> List[JobEvent]:
        out, cursor = [], None
        while True:
            page = await self.events(job_id, cursor=cursor, limit=1000)
            if not page:
                return out
            out.extend(e for e in page if event_type is None or e.type == event_type)
            cursor = page[-1].id

    @staticmethod
    def _to_event(entry_id: str, fields: Dict[str, str]) -> JobEvent:
        return JobEvent(
            id=entry_id,
            ts=float(fields["ts"]),
            type=JobEventType(fields["type"]),
            data=json.loads(fields.get("data") or "{}"),
        )
