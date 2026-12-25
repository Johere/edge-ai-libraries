"""Memory store (index, captions, cleanup, permissions) and the graph operators."""

import os
import stat
import time

import pytest

from video_analyzer.memory.query.graph_ops import evaluate, suggested_ops
from video_analyzer.memory.query.qindex import QIndex
from video_analyzer.memory.store import MemoryStore

pytestmark = pytest.mark.unit

MID = "demo-0123456789abcdef-0a1b2c3d"


def _mid(i: int) -> str:
    return f"v{i}-{i:016x}-0a1b2c3d"


def test_store_index_captions_and_permissions(tmp_path):
    store = MemoryStore(tmp_path / "memory")
    assert store.register("0123456789abcdef", "0a1b2c3d", MID) == MID
    store.create(MID, {"video": "/tmp/demo.mp4"})
    # the same content + config keeps its first id, whatever name a later request derives
    assert store.register("0123456789abcdef", "0a1b2c3d", "other-0123456789abcdef-0a1b2c3d") == MID
    assert store.lookup("0123456789abcdef", "0a1b2c3d") == MID

    store.append_caption(MID, {"chunk_id": 1, "start": 60, "end": 120, "text": "b"})
    store.append_caption(MID, {"chunk_id": 0, "start": 0, "end": 60, "text": "a"})
    with open(store.path(MID) / "captions.jsonl", "a") as f:
        f.write('{"broken\n')
    assert sorted(store.captions(MID)) == [0, 1]

    (store.path(MID) / "okf").mkdir()
    (store.path(MID) / "okf" / "x.json").write_text("{}")
    store.harden(MID)
    assert stat.S_IMODE(os.stat(store.path(MID) / "okf").st_mode) == 0o700
    assert stat.S_IMODE(os.stat(store.path(MID) / "okf" / "x.json").st_mode) == 0o600

    with pytest.raises(ValueError):
        store.path("../etc")


def test_cleanup_rules_skip_pinned_and_building(tmp_path):
    store = MemoryStore(tmp_path / "memory")
    now = time.time()
    for i, age_days in enumerate([0, 1, 2, 3, 40]):
        store.create(_mid(i), {"last_access": now - age_days * 86400})
    store.update(_mid(3), pinned=True)

    deleted = store.cleanup(max_count=2, max_days=30, skip=[_mid(2)], now=now)
    # v4: older than 30 days; then by count among the unpinned, not-building rest (v0, v1 kept)
    assert deleted == [_mid(4)]
    assert {m["memory_id"] for m in store.list()} == {_mid(0), _mid(1), _mid(2), _mid(3)}
    assert store.cleanup(max_count=1, max_days=0, now=now) == [_mid(1), _mid(2)]
    assert store.cleanup(max_count=0, max_days=0, now=now) == []          # both rules off


def _qindex() -> QIndex:
    """6 units of 20 s; Ann appears twice (u0-u1, u4); on-screen text in u2."""
    units = [{"id": f"u{i}", "span": [20.0 * i, 20.0 * (i + 1)], "events": []} for i in range(6)]
    events = [
        {"id": "e1", "span": [0, 40], "who": ["ann"], "with": [], "where": None, "mentions": [], "ocr": [], "text": "Ann talks"},
        {"id": "e2", "span": [40, 60], "who": [], "with": [], "where": "kitchen", "mentions": [], "ocr": ["EXIT 12"], "text": "A sign"},
        {"id": "e3", "span": [80, 100], "who": ["ann"], "with": [], "where": None, "mentions": [], "ocr": [], "text": "Ann leaves"},
    ]
    for u in units:
        u["events"] = [e["id"] for e in events if e["span"][0] < u["span"][1] and e["span"][1] > u["span"][0]]
    return QIndex({
        "video_id": "demo", "duration": 120, "overview": "", "units": units, "events": events, "captions": [],
        "scenes": [{"id": "s1", "span": [0, 120], "title": "all", "present": []}],
        "entities": [{"id": "ann", "name": "Ann", "kind": "person", "events": 2,
                      "occurrences": [{"n": 1, "span": [0, 40]}, {"n": 2, "span": [80, 100]}]},
                     {"id": "kitchen", "name": "Kitchen", "kind": "place", "events": 1, "occurrences": []}],
        "text": [{"text": "EXIT 12", "events": ["e2"]}],
    })


def test_ops_on_the_memory():
    q = _qindex()
    assert evaluate(q, {"op": "entity", "entity_id": "ann"})["units"] == ["u0", "u1", "u4"]
    assert evaluate(q, {"op": "entity", "entity_id": "kitchen", "include_where": False})["units"] == []
    assert evaluate(q, {"op": "ocr", "needles": ["exit 12"]})["units"] == ["u2"]
    assert evaluate(q, {"op": "occurrence", "entity_id": "ann", "k": -1})["units"] == ["u4"]
    assert evaluate(q, {"op": "order", "anchor_unit": "u1", "relation": "after", "window_s": 30})["units"] == ["u1", "u2", "u3"]
    assert evaluate(q, {"op": "time_window", "windows": [[25, 45]]})["units"] == ["u1", "u2"]
    ops = suggested_ops(q, {"anchors": [{"type": "entity", "entity": "ann"}], "target": "text"}, [(0, 10)],
                        "what does the sign say", ["EXIT 12", "EXIT 13"])
    assert [o["op"] for o in ops] == ["time_window", "entity", "ocr"]


@pytest.mark.anyio
async def test_rejected_request_is_not_retried_and_becomes_a_gap():
    """A 4xx answer returns at once (not retried) and its caption counts as a gap; a 429 is retried."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from video_analyzer.memory.construct import is_deterministic_error
    from video_analyzer.model_serving.openai_llm import LLM

    class Status(Exception):
        def __init__(self, code):
            self.status_code = code

    llm = LLM.__new__(LLM)
    llm.model_name, llm.temperature, llm.timeout, llm.max_tokens, llm.enable_thinking, llm.max_retries = "m", 0, 1, 8, False, 3
    llm.async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=Status(400)))))
    out = await llm._async_remote_infer([{"role": "user", "content": "x"}])
    assert llm.async_client.chat.completions.create.await_count == 1 and is_deterministic_error(out)

    llm.async_client.chat.completions.create = AsyncMock(side_effect=Status(429))
    llm.max_retries = 2
    out = await llm._async_remote_infer([{"role": "user", "content": "x"}])
    assert llm.async_client.chat.completions.create.await_count == 2 and not is_deterministic_error(out)
    assert is_deterministic_error("Error occurred during frame extraction.")
