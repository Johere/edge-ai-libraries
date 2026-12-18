# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""On-screen text the events missed, recovered from the captions by code (before Phase 3)."""

from __future__ import annotations

import re
from typing import List

from video_analyzer.memory.okf.captions import Chunk
from video_analyzer.memory.okf.state import VideoState

_QUOTE = re.compile(r"[\"“]([^\"“”]{2,80})[\"”]")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def auto_ocr(state: VideoState, chunks: List[Chunk]) -> int:
    """Quoted caption text that no event of its chunk has is attached to the shortest
    event of that chunk as verbatim on-screen text (logged in provenance as auto-ocr):
    the captions are written from frames only, so their quotes are text seen on screen
    (one reference video: gold OCR recall 0.58 -> 0.81). -> number of strings attached."""
    n = 0
    for c in chunks:
        evs = [ev for ev in state.events if ev.start < c.end and ev.end > c.start]
        if not evs:
            continue
        flat = _norm(" ".join(t for ev in evs for t in ev.on_screen_text + [ev.text])).replace(" ", "")
        target = min(evs, key=lambda e: (e.end - e.start, e.start, e.id))
        for m in _QUOTE.finditer(c.text):
            q = m.group(1).strip().rstrip(",.;")
            if not _norm(q) or _norm(q).replace(" ", "") in flat:
                continue
            target.on_screen_text.append(q)
            flat += _norm(q).replace(" ", "")
            state.provenance.append({"op": "auto-ocr", "args": {"event": target.id, "text": q, "chunk": c.id},
                                     "by": "code", "step": 0, "note": "", "repair": []})
            n += 1
    return n
