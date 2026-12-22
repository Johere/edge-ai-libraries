"""Uploaded videos: upload, use as a local path, deleted after use unless persisted."""

import pytest
from fastapi.testclient import TestClient

from video_analyzer.core.settings import settings
from video_analyzer.utils.file_utils import validate_video_path
from video_analyzer.utils.video_assets import AssetStore

pytestmark = pytest.mark.api


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setattr(settings, "VIDEO_SUMMARY_CACHE", str(tmp_path))
    monkeypatch.setattr(settings, "VIDEO_ALLOWED_PATHS", ["/nonexistent"])
    from video_analyzer.main import app
    with TestClient(app) as c:
        yield c


def test_upload_use_and_release(client):
    up = client.post("/v1/videos", files={"file": ("my clip.mp4", b"\0" * 1000, "video/mp4")})
    assert up.status_code == 201
    a = up.json()
    assert a["filename"] == "my_clip.mp4" and a["size_bytes"] == 1000 and not a["persist"]
    assert validate_video_path(a["video"]) == a["video"]          # accepted outside VIDEO_ALLOWED_PATHS

    kept = client.post("/v1/videos", files={"file": ("b.mkv", b"\0" * 10)}, data={"persist": "true"}).json()
    assert {v["asset_id"] for v in client.get("/v1/videos").json()["videos"]} == {a["asset_id"], kept["asset_id"]}

    store = AssetStore()
    assert store.release(a["video"]) and client.get(f"/v1/videos/{a['asset_id']}").status_code == 404
    assert not store.release(kept["video"])                       # persisted: kept after use
    assert client.patch(f"/v1/videos/{kept['asset_id']}", json={"persist": False}).json()["persist"] is False
    assert store.cleanup(ttl_hours=0) == [kept["asset_id"]]       # unused past the TTL

    assert client.post("/v1/videos", files={"file": ("notes.txt", b"x")}).status_code == 400
