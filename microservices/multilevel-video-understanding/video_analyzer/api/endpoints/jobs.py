# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Job status, progress, incremental events (polling and SSE), cancel and resume."""

import json
import re
from typing import AsyncIterator, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, status
from fastapi.responses import StreamingResponse

from video_analyzer.api.deps import get_job_backend
from video_analyzer.jobs.backend import JobBackend
from video_analyzer.jobs.schemas import (
    JOB_ID_PATTERN,
    TERMINAL_EVENT_TYPES,
    JobEvent,
    JobEventsPage,
    JobInfo,
    JobListResponse,
    JobStatus,
    JobType,
)
from video_analyzer.schemas.summarization import ErrorResponse

router = APIRouter(tags=["Jobs API"])

_CURSOR_PATTERN = re.compile(r"^\d+-\d+$")
SSE_KEEPALIVE_MS = 15000          # an SSE comment is sent when no event arrived for this long

JobIdPath = Path(..., pattern=JOB_ID_PATTERN.pattern, description="Job id returned when the job was submitted")


def _error(code: int, message: str, details: str) -> HTTPException:
    return HTTPException(status_code=code, detail=ErrorResponse(error_message=message, details=details).model_dump())


def _check_cursor(cursor: Optional[str]) -> Optional[str]:
    if cursor and not _CURSOR_PATTERN.match(cursor):
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid cursor", f"Cursor must be an event id like '1700000000000-0', got: {cursor}")
    return cursor


async def _get_job(backend: JobBackend, job_id: str) -> JobInfo:
    info = await backend.store.get(job_id)
    if info is None:
        raise _error(status.HTTP_404_NOT_FOUND, "Job not found", f"No job with id {job_id} (finished jobs expire after a while)")
    return info


@router.get("/jobs", response_model=JobListResponse, summary="List jobs, newest first")
async def list_jobs(
    status_filter: Optional[JobStatus] = Query(None, alias="status"),
    type_filter: Optional[JobType] = Query(None, alias="type"),
    limit: int = Query(50, ge=1, le=500),
    cursor: Optional[str] = Query(None, pattern=r"^\d+$"),
    backend: JobBackend = Depends(get_job_backend),
) -> JobListResponse:
    jobs, next_cursor = await backend.store.list(status=status_filter, job_type=type_filter, limit=limit, cursor=cursor)
    return JobListResponse(jobs=jobs, next_cursor=next_cursor)


@router.get("/jobs/{job_id}", response_model=JobInfo, summary="Job status, stage, progress and result")
async def get_job(job_id: str = JobIdPath, backend: JobBackend = Depends(get_job_backend)) -> JobInfo:
    return await _get_job(backend, job_id)


@router.post("/jobs/{job_id}/cancel", response_model=JobInfo, summary="Cancel a queued or running job")
async def cancel_job(job_id: str = JobIdPath, backend: JobBackend = Depends(get_job_backend)) -> JobInfo:
    info = await _get_job(backend, job_id)
    if info.status.is_terminal:
        raise _error(status.HTTP_409_CONFLICT, "Job already finished", f"Job {job_id} is {info.status.value}")
    return await backend.cancel(job_id)


@router.post("/jobs/{job_id}/resume", response_model=JobInfo, summary="Run a failed or cancelled job again, reusing finished work")
async def resume_job(job_id: str = JobIdPath, backend: JobBackend = Depends(get_job_backend)) -> JobInfo:
    info = await _get_job(backend, job_id)
    if info.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
        raise _error(status.HTTP_409_CONFLICT, "Job cannot be resumed",
                     f"Only failed or cancelled jobs can be resumed; job {job_id} is {info.status.value}")
    return await backend.resume(job_id)


@router.get("/jobs/{job_id}/events", response_model=JobEventsPage, summary="Poll the job's events after a cursor")
async def poll_job_events(
    job_id: str = JobIdPath,
    cursor: Optional[str] = Query(None, description="`next_cursor` of the previous page; omit to start from the first event"),
    limit: int = Query(100, ge=1, le=1000),
    backend: JobBackend = Depends(get_job_backend),
) -> JobEventsPage:
    _check_cursor(cursor)
    info = await _get_job(backend, job_id)
    events = await backend.store.events(job_id, cursor=cursor, limit=limit)
    next_cursor = events[-1].id if events else cursor
    return JobEventsPage(events=events, next_cursor=next_cursor,
                         finished=info.status.is_terminal and len(events) < limit)


def _sse(event: JobEvent) -> str:
    payload = json.dumps({"ts": event.ts, "data": event.data}, ensure_ascii=False)
    return f"id: {event.id}\nevent: {event.type.value}\ndata: {payload}\n\n"


@router.get(
    "/jobs/{job_id}/stream",
    summary="Stream the job's events as Server-Sent Events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def stream_job_events(
    request: Request,
    job_id: str = JobIdPath,
    cursor: Optional[str] = Query(None, description="Start after this event id; omit to replay from the first event"),
    last_event_id: Optional[str] = Header(None, description="Set by SSE clients on reconnect; takes precedence over `cursor`"),
    backend: JobBackend = Depends(get_job_backend),
) -> StreamingResponse:
    """Same events as `/events`, pushed as they happen. The stream closes after the job's
    terminal event (`completed`, `error` or `cancelled`)."""
    start = _check_cursor(last_event_id) or _check_cursor(cursor)
    await _get_job(backend, job_id)

    async def generate() -> AsyncIterator[str]:
        pos = start
        while not await request.is_disconnected():
            events = await backend.store.wait_events(job_id, pos, block_ms=SSE_KEEPALIVE_MS)
            if not events:
                info = await backend.store.get(job_id)
                if info is None or info.status.is_terminal:
                    return
                yield ": keepalive\n\n"
                continue
            for event in events:
                yield _sse(event)
                pos = event.id
            if events[-1].type.value in TERMINAL_EVENT_TYPES:
                info = await backend.store.get(job_id)
                if info is None or info.status.is_terminal:     # not resumed since
                    return

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
