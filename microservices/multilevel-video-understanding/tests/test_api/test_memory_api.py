"""Memory API: submit, join a running build, reuse a finished memory, captions while building, delete."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.job_helpers import make_backend
from video_analyzer.api.deps import get_job_backend
from video_analyzer.core.settings import settings
from video_analyzer.memory.construct import memory_store

pytestmark = pytest.mark.api

FP = {"video_hash": "00112233445566aa", "num_frames": 100, "fps": 25.0, "width": 64, "height": 64, "duration": 4.0}


@pytest.fixture
def memory_client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setattr(settings, "VIDEO_SUMMARY_CACHE", str(tmp_path))
    from video_analyzer.main import app

    async def _make():
        return make_backend()

    with TestClient(app) as client, \
            patch("video_analyzer.api.endpoints.memory.validate_video_path", return_value="/tmp/my demo.mp4"), \
            patch("video_analyzer.api.endpoints.memory._cached_fingerprint", AsyncMock(return_value=FP)):
        backend = client.portal.call(_make)
        app.dependency_overrides[get_job_backend] = lambda: backend
        try:
            yield client, backend
        finally:
            app.dependency_overrides.pop(get_job_backend, None)


def test_construct_join_and_reuse(memory_client):
    client, backend = memory_client
    first = client.post("/v1/memory", json={"video": "/tmp/my demo.mp4"})
    assert first.status_code == 202
    body = first.json()
    assert body["memory_id"].startswith("my_demo-00112233445566aa-")      # readable name + content hash
    assert backend.queue.enqueued[0][0] == "run_memory_construct_job"

    again = client.post("/v1/memory", json={"video": "/tmp/my demo.mp4"}).json()
    assert again["job_id"] == body["job_id"] and len(backend.queue.enqueued) == 1   # joins the running build

    # a finished memory is reused without a job; its captions are readable
    store = memory_store()
    store.register(FP["video_hash"], body["memory_id"].rsplit("-", 1)[1], body["memory_id"])
    store.create(body["memory_id"], {"complete": True})
    store.append_caption(body["memory_id"], {"chunk_id": 0, "start": 0.0, "end": 60.0, "text": "a kitchen"})
    ready = client.post("/v1/memory", json={"video": "/tmp/my demo.mp4"})
    assert ready.status_code == 200 and ready.json() == {"status": "ready", "memory_id": body["memory_id"], "job_id": None,
                                                         "overview": None}
    caps = client.get(f"/v1/memory/{body['memory_id']}/captions").json()
    assert caps["complete"] and caps["captions"][0]["text"] == "a kitchen"

    # a different chunking is a different memory
    other = client.post("/v1/memory", json={"video": "/tmp/my demo.mp4", "processor_kwargs": {"chunk_duration": 30}})
    assert other.status_code == 202 and other.json()["memory_id"] != body["memory_id"]


def test_construct_rejects_non_chunking_kwargs(memory_client):
    client, _ = memory_client
    resp = client.post("/v1/memory", json={"video": "/tmp/my demo.mp4", "processor_kwargs": {"levels": 3}})
    assert resp.status_code == 400


def test_pin_and_clear(memory_client):
    client, _ = memory_client
    store = memory_store()
    for mid in ("a-00112233445566aa-0a1b2c3d", "b-00112233445566bb-0a1b2c3d"):
        store.create(mid, {"complete": True})
    client.patch("/v1/memory/a-00112233445566aa-0a1b2c3d", json={"pinned": True})
    assert client.delete("/v1/memory").status_code == 400                 # confirm=true required
    cleared = client.delete("/v1/memory", params={"confirm": "true"}).json()
    assert cleared["deleted"] == ["b-00112233445566bb-0a1b2c3d"]
    assert cleared["skipped"] == ["a-00112233445566aa-0a1b2c3d"]


SRT = "1\n00:00:05,000 --> 00:00:08,000\nWelcome to the show.\n\n2\n00:01:30,000 --> 00:01:33,000\nToday we bake bread.\n"


def test_text_only_memory_from_subtitles(memory_client):
    client, backend = memory_client
    body = {"video": "none", "video_subtitles": {"text": SRT}, "processor_kwargs": {"chunk_duration": 60}}
    resp = client.post("/v1/memory", json=body)
    assert resp.status_code == 202
    memory_id = resp.json()["memory_id"]
    assert memory_id.startswith("subtitles-")
    store = memory_store()
    assert len(store.read_json(memory_id, "subtitles.json")) == 2          # kept on disk for the job
    assert backend.queue.enqueued[0][0] == "run_memory_construct_job"
    # frame chunking does not apply without a video; subtitles do not apply with one
    assert client.post("/v1/memory", json=body | {"processor_kwargs": {"process_fps": 1}}).status_code == 400
    assert client.post("/v1/memory", json={"video": "/tmp/my demo.mp4", "video_subtitles": {"text": SRT}}).status_code == 400

    from video_analyzer.memory.importer import subtitle_chunks
    chunks = subtitle_chunks(store.read_json(memory_id, "subtitles.json"), 60)
    assert [(c.start, c.end, c.text) for c in chunks] == [(0, 60, "Welcome to the show."),
                                                          (60, 93.0, "Today we bake bread.")]


def _state(duration=120.0):
    return {"duration": duration, "overview": "A baking show.",
            "chapters": [{"id": "c01", "title": "Bread"}],
            "scenes": [{"id": "s001", "chapter": "c01", "title": "Kitchen", "start": 0, "end": duration,
                        "present": ["ann"]}],
            "entities": [{"id": "ann", "name": "Ann", "kind": "person"}],
            "events": [{"id": "ev0001", "scene": "s001", "start": 10, "end": 30, "text": "Ann kneads dough.",
                        "who": ["ann"]}],
            "relations": []}


def test_import_memory(memory_client):
    client, _ = memory_client
    resp = client.post("/v1/memory/import", json={"name": "bake", "state": _state()})
    assert resp.status_code == 201 and resp.json()["overview"] == "A baking show."
    memory_id = resp.json()["memory_id"]
    assert client.get(f"/v1/memory/{memory_id}/state").json()["events"][0]["text"] == "Ann kneads dough."
    units = client.get(f"/v1/memory/{memory_id}/units").json()["units"]
    assert units and all(u["frame_times"] == [] for u in units)            # no video: text-only
    assert client.get(f"/v1/memory/{memory_id}/index").json()["units"][0]["id"] == units[0]["unit_id"]
    ops = client.post(f"/v1/memory/{memory_id}/query/graph-ops", json={"ops": [
        {"id": "a", "op": "entity", "entity_id": "ann"}, {"id": "t", "op": "time_window", "windows": [[25, 35]]}]}).json()
    assert ops["results"]["a"]["units"] == ["u0", "u1"]                     # ev0001 spans 10-30 s
    assert ops["scores"] == {"u0": 0.3, "u1": 10.3}                         # entity 0.3 + time_window 10
    assert ops["resident_memory"].startswith("Overview: A baking show.")

    import io, zipfile
    z = zipfile.ZipFile(io.BytesIO(client.get("/v1/memory/export", params={"ids": [memory_id]}).content))
    assert sorted(z.namelist()) == [f"{memory_id}/manifest.json", f"{memory_id}/state.json"]

    assert client.post("/v1/memory/import", json={"name": "bake", "state": _state()}).status_code == 409
    bad = _state()
    bad["events"][0]["who"] = ["bob"]                                     # unknown entity
    bad["events"][0]["end"] = 500                                          # outside the video
    err = client.post("/v1/memory/import", json={"name": "bake2", "state": bad})
    assert err.status_code == 400 and "bob" in err.json()["detail"]["details"]
