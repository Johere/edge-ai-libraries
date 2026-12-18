"""Async summary jobs through the HTTP API: submit, progress, events (polling + SSE), cancel, resume."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tests.job_helpers import make_backend, make_fake_summarizer, worker_ctx
from video_analyzer.api.deps import get_job_backend
from video_analyzer.core.settings import settings
from video_analyzer.jobs.tasks import run_summary_job

pytestmark = pytest.mark.api


@pytest.fixture
def jobs_client(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", "redis://127.0.0.1:1/0")    # nothing listens: no real backend
    from video_analyzer.main import app

    with TestClient(app) as client:
        backend = client.portal.call(_async_make_backend)
        app.dependency_overrides[get_job_backend] = lambda: backend
        try:
            yield client, backend
        finally:
            app.dependency_overrides.pop(get_job_backend, None)


async def _async_make_backend():
    return make_backend()


@patch("video_analyzer.api.endpoints.summarization.validate_video_path", return_value="/tmp/demo.mp4")
def test_summary_job_lifecycle(_validate, jobs_client):
    client, backend = jobs_client
    resp = client.post("/v1/summary/jobs", json={"video": "/tmp/demo.mp4", "method": "SIMPLE"})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert backend.queue.enqueued == [("run_summary_job", (job_id,), f"{job_id}-1")]

    with patch("video_analyzer.jobs.tasks.VideoSummarizer", make_fake_summarizer(n_chunks=3)):
        client.portal.call(run_summary_job, worker_ctx(backend, job_id), job_id)

    job = client.get(f"/v1/jobs/{job_id}").json()
    assert job["status"] == "completed" and job["result"]["summary"] == "the summary"
    assert job["progress"]["captions_done"] == job["progress"]["captions_total"] == 3

    # Polling with a cursor returns each event once, in order
    first = client.get(f"/v1/jobs/{job_id}/events", params={"limit": 4}).json()
    rest = client.get(f"/v1/jobs/{job_id}/events", params={"cursor": first["next_cursor"]}).json()
    events = first["events"] + rest["events"]
    assert not first["finished"] and rest["finished"]
    assert [e["data"]["chunk_id"] for e in events if e["type"] == "chunk_caption"] == [0, 1, 2]
    assert events[-1]["type"] == "completed"

    # SSE replays the same events and resumes after Last-Event-ID
    with client.stream("GET", f"/v1/jobs/{job_id}/stream", headers={"Last-Event-ID": events[-3]["id"]}) as stream:
        body = "".join(stream.iter_text())
    assert body.count("id: ") == 2 and "event: completed" in body

    assert client.get("/v1/jobs", params={"status": "completed"}).json()["jobs"][0]["job_id"] == job_id
    assert client.post(f"/v1/jobs/{job_id}/cancel").status_code == 409


@patch("video_analyzer.api.endpoints.summarization.validate_video_path", return_value="/tmp/demo.mp4")
def test_cancel_queued_job_then_resume(_validate, jobs_client):
    client, backend = jobs_client
    job_id = client.post("/v1/summary/jobs", json={"video": "/tmp/demo.mp4"}).json()["job_id"]

    assert client.post(f"/v1/jobs/{job_id}/cancel").json()["status"] == "cancelled"
    resumed = client.post(f"/v1/jobs/{job_id}/resume").json()
    assert resumed["status"] == "queued" and resumed["attempt"] == 2
    assert backend.queue.enqueued[-1][2] == f"{job_id}-2"
    assert client.post(f"/v1/jobs/{job_id}/resume").status_code == 409


def test_job_endpoints_without_redis(test_client):
    assert test_client.post("/v1/summary/jobs", json={"video": "/tmp/demo.mp4"}).status_code == 503
    assert test_client.get("/v1/jobs/" + "0" * 32).status_code == 503
