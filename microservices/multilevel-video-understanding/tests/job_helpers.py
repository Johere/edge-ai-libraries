"""Test doubles for the async job layer: an in-memory arq queue and a scripted summarizer."""

import asyncio
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from fakeredis import aioredis as fake_aioredis
from fastapi import HTTPException, status

from video_analyzer.jobs.backend import JobBackend
from video_analyzer.utils.logger import logger


class FakeQueue:
    """Stands in for ArqRedis: records enqueued jobs and abort requests."""

    def __init__(self):
        self.enqueued: List[tuple] = []
        self.aborted: Dict[str, int] = {}

    async def enqueue_job(self, function, *args, _job_id=None, _queue_name=None, **kwargs):
        self.enqueued.append((function, args, _job_id))
        return SimpleNamespace(job_id=_job_id)

    async def zadd(self, key, mapping):
        self.aborted.update(mapping)

    async def aclose(self):
        pass


def make_backend() -> JobBackend:
    return JobBackend(fake_aioredis.FakeRedis(decode_responses=True), FakeQueue())


def worker_ctx(backend: JobBackend, job_id: str, attempt: int = 1, job_try: int = 1) -> Dict[str, Any]:
    """The arq context a job function receives."""
    return {"job_store": backend.store, "job_id": f"{job_id}-{attempt}", "job_try": job_try}


def make_fake_summarizer(n_chunks: int = 3, fail_at: Optional[int] = None,
                         gate: Optional[threading.Event] = None, waiting: Optional[threading.Event] = None):
    """A VideoSummarizer stand-in that walks through the same events as the real one.

    fail_at: raise an HTTPException (as the real summarizer does) before captioning that chunk
    gate:    before captioning, wait until this event is set (``waiting`` is set while waiting)
    """

    class FakeSummarizer:
        instances: List["FakeSummarizer"] = []

        def __init__(self, on_event=None, **kwargs):
            self.on_event = on_event
            self.kwargs = kwargs
            self.chunks = [SimpleNamespace(id=i, time_st=10.0 * i, time_end=10.0 * (i + 1), desc="")
                           for i in range(n_chunks)]
            self.chunklist_dict = {0: self.chunks}
            self.rootLevel = 1
            self.chunking_params = {"chunking_method": "uniform", "chunk_duration": 10.0}
            self.prefilled_input: Dict[int, Dict[str, Any]] = {}
            self.prefilled_ids = set()
            FakeSummarizer.instances.append(self)

        def apply_prefilled_captions(self, captions, tolerance_s: float = 0.5) -> int:
            self.prefilled_input = captions
            for chunk in self.chunks:
                if chunk.id in captions:
                    chunk.desc = captions[chunk.id]["text"]
                    self.prefilled_ids.add(chunk.id)
            return len(self.prefilled_ids)

        async def summarize(self):
            logger.info("fake summarizer started")
            await self.on_event("stage_started", {"stage": "caption", "total": n_chunks,
                                                  "prefilled": len(self.prefilled_ids)})
            for chunk in self.chunks:
                if chunk.id in self.prefilled_ids:
                    continue
                if fail_at == chunk.id:
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                        detail={"error_message": "Summarization failed", "details": "model down"})
                if gate is not None:
                    if waiting is not None:
                        waiting.set()
                    while not gate.is_set():
                        await asyncio.sleep(0.01)
                chunk.desc = f"caption {chunk.id}"
                await self.on_event("chunk_caption", {"chunk_id": chunk.id, "start": chunk.time_st,
                                                      "end": chunk.time_end, "text": chunk.desc})
            await self.on_event("stage_finished", {"stage": "caption"})
            await self.on_event("stage_started", {"stage": "global", "total": 1})
            await self.on_event("macro_summary", {"level": 1, "chunk_id": 0, "start": 0.0,
                                                  "end": 10.0 * n_chunks, "text": "the summary", "is_global": True})
            await self.on_event("stage_finished", {"stage": "global"})
            return "ignored", {"summary": "the summary", "video_duration": 10.0 * n_chunks,
                               "usage": {"prompt_tokens": 1, "image_tokens": 0, "completion_tokens": 1, "total_tokens": 2}}

    return FakeSummarizer
