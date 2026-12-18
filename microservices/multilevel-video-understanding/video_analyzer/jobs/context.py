# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Per-job context, and forwarding of service logs to the running job's event stream.

Several jobs share one process and one ``video_analyzer`` logger, so the job a log record
belongs to is taken from a context variable. asyncio tasks and ``asyncio.to_thread`` copy
the context, so logs emitted anywhere below a job's coroutine reach that job's stream.
"""

import asyncio
import contextvars
import logging
from typing import Any, Dict, Optional, Set

from video_analyzer.core.settings import settings
from video_analyzer.jobs.schemas import JobEventType
from video_analyzer.utils.summarization_utils import redact_base64

_MAX_LOG_CHARS = 1000

_current_job: contextvars.ContextVar[Optional["JobContext"]] = contextvars.ContextVar("mvu_current_job", default=None)


class JobContext:
    """Emits events for one job from any coroutine or worker thread of that job."""

    def __init__(self, store, job_id: str):
        self.store = store
        self.job_id = job_id
        self.loop = asyncio.get_running_loop()
        self._pending: Set[asyncio.Future] = set()

    def emit_nowait(self, event_type: JobEventType, data: Dict[str, Any]) -> None:
        coro = self.store.emit(self.job_id, event_type, data)
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            fut = self.loop.create_task(coro)
        else:
            fut = asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self.loop), loop=self.loop)
        self._pending.add(fut)
        fut.add_done_callback(self._done)

    def _done(self, fut: asyncio.Future) -> None:
        self._pending.discard(fut)
        if not fut.cancelled():
            fut.exception()          # logging failures must never surface; mark the exception retrieved

    async def drain(self) -> None:
        """Wait for queued events, so a terminal event is always the last one in the stream."""
        if self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)


def current_job() -> Optional[JobContext]:
    return _current_job.get()


def set_current_job(ctx: Optional[JobContext]) -> contextvars.Token:
    return _current_job.set(ctx)


def reset_current_job(token: contextvars.Token) -> None:
    _current_job.reset(token)


class JobLogHandler(logging.Handler):
    """Forwards records logged inside a job to that job's stream as ``log`` events."""

    def emit(self, record: logging.LogRecord) -> None:
        ctx = _current_job.get()
        if ctx is None:
            return
        try:
            msg = redact_base64(record.getMessage())[:_MAX_LOG_CHARS]
            ctx.emit_nowait(JobEventType.LOG, {"level": record.levelname, "msg": msg})
        except Exception:
            pass


def install_job_log_handler(logger: logging.Logger) -> None:
    if any(isinstance(h, JobLogHandler) for h in logger.handlers):
        return
    handler = JobLogHandler(level=getattr(logging, settings.JOB_LOG_EVENT_LEVEL))
    logger.addHandler(handler)
