"""Job runner: failure + resume reusing captions, cancel vs. worker shutdown, crash recovery."""

import asyncio
import threading
import time
from unittest.mock import patch

import pytest

from tests.job_helpers import make_backend, make_fake_summarizer, worker_ctx
from video_analyzer.jobs.context import install_job_log_handler
from video_analyzer.jobs.schemas import JobEventType, JobStatus, JobType
from video_analyzer.jobs.tasks import run_summary_job
from video_analyzer.jobs.worker import recover_orphaned_jobs
from video_analyzer.utils.logger import logger

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

REQUEST = {"video": "/tmp/demo.mp4", "task": "summary", "method": "SIMPLE", "processor_kwargs": {}}


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def _types(backend, job_id):
    return [e.type for e in await backend.store.all_events(job_id)]


async def test_failed_job_resumes_and_reuses_captions():
    backend = make_backend()
    install_job_log_handler(logger)
    info = await backend.submit(JobType.SUMMARY, REQUEST)

    with patch("video_analyzer.jobs.tasks.VideoSummarizer", make_fake_summarizer(n_chunks=3, fail_at=2)):
        await run_summary_job(worker_ctx(backend, info.job_id), info.job_id)
    failed = await backend.store.get(info.job_id)
    assert failed.status == JobStatus.FAILED and "model down" in failed.error
    assert failed.progress.captions_done == 2
    run1 = failed.run_seconds
    assert run1 > 0                                        # the attempt's time is kept when it ends
    types = await _types(backend, info.job_id)
    assert types.count(JobEventType.CHUNK_CAPTION) == 2 and types[-1] == JobEventType.ERROR
    assert JobEventType.LOG in types                       # service logs are forwarded to the job

    await backend.resume(info.job_id)
    fake = make_fake_summarizer(n_chunks=3)
    with patch("video_analyzer.jobs.tasks.VideoSummarizer", fake):
        await run_summary_job(worker_ctx(backend, info.job_id, attempt=2), info.job_id)
    done = await backend.store.get(info.job_id)
    assert done.status == JobStatus.COMPLETED and done.attempt == 2
    assert done.run_seconds > run1                         # summed over attempts
    assert done.result["summary"] == "the summary" and done.progress.overall_pct == 100.0
    assert sorted(fake.instances[0].prefilled_input) == [0, 1]   # only chunk 2 is captioned again
    assert (await _types(backend, info.job_id))[-1] == JobEventType.COMPLETED


async def test_stale_attempt_is_skipped():
    backend = make_backend()
    info = await backend.submit(JobType.SUMMARY, REQUEST)
    fake = make_fake_summarizer()
    with patch("video_analyzer.jobs.tasks.VideoSummarizer", fake):
        await run_summary_job(worker_ctx(backend, info.job_id, attempt=7), info.job_id)
    assert fake.instances == [] and (await backend.store.get(info.job_id)).status == JobStatus.QUEUED


@pytest.mark.parametrize("cancel_requested, expected", [(True, JobStatus.CANCELLED), (False, JobStatus.QUEUED)])
async def test_cancel_by_request_vs_worker_shutdown(cancel_requested, expected):
    backend = make_backend()
    info = await backend.submit(JobType.SUMMARY, REQUEST)
    waiting = threading.Event()
    with patch("video_analyzer.jobs.tasks.VideoSummarizer", make_fake_summarizer(gate=threading.Event(), waiting=waiting)):
        task = asyncio.create_task(run_summary_job(worker_ctx(backend, info.job_id), info.job_id))
        while not waiting.is_set():
            await asyncio.sleep(0.01)
        if cancel_requested:
            await backend.cancel(info.job_id)
            assert backend.queue.aborted                    # arq is asked to abort the attempt
        task.cancel()                                       # what arq does on abort and on shutdown
        with pytest.raises(asyncio.CancelledError):
            await task
    assert (await backend.store.get(info.job_id)).status == expected


async def test_orphaned_running_job_is_requeued():
    backend = make_backend()
    orphan = await backend.submit(JobType.SUMMARY, REQUEST)
    alive = await backend.submit(JobType.SUMMARY, REQUEST)
    now = time.time()
    await backend.store.update(orphan.job_id, status=JobStatus.RUNNING, heartbeat_at=now - 3600)
    await backend.store.update(alive.job_id, status=JobStatus.RUNNING, heartbeat_at=now)

    assert await recover_orphaned_jobs(backend, now=now) == 1
    requeued = await backend.store.get(orphan.job_id)
    assert requeued.status == JobStatus.QUEUED and requeued.attempt == 2
    assert backend.queue.enqueued[-1][2] == f"{orphan.job_id}-2"
    assert (await backend.store.get(alive.job_id)).status == JobStatus.RUNNING
