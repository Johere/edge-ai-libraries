# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Memories that are not built from frames: imported states and subtitle-only builds."""

import hashlib
import json
from typing import Any, Dict, List, Tuple

from video_analyzer.memory.okf.captions import Chunk
from video_analyzer.memory.okf.render import lint
from video_analyzer.memory.okf.state import VideoState

MAX_PROBLEMS = 20
NO_SPEECH = "(no speech)"
IMPORT_GRID_S = 60.0          # chunk grid of an imported state that has none


def content_hash(value: Any) -> str:
    """16-hex hash of JSON content (the video hash of memories without a video fingerprint)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def parse_state(d: Dict[str, Any], memory_id: str, video: str) -> Tuple[VideoState, List[str]]:
    """The state of an import, and what is wrong with it (empty = importable). Nothing is
    repaired: an import is taken as is or rejected."""
    d = dict(d, video_id=memory_id, media_root=video or "")
    try:
        state = VideoState.from_json(d)
    except (KeyError, TypeError, ValueError) as e:
        return None, [f"not a memory state: {e!r}"]
    problems: List[str] = []
    if not state.duration or state.duration <= 0:
        problems.append("duration must be > 0")

    def span(what: str, a: float, b: float) -> None:
        if not (0 <= a <= b <= state.duration + 1e-6):
            problems.append(f"{what}: span [{a:g}, {b:g}] outside 0-{state.duration:g}")

    for kind, items in (("chapter", state.chapters), ("scene", state.scenes), ("entity", state.entities),
                        ("event", state.events), ("relation", state.relations)):
        ids = [x.id for x in items]
        if len(ids) != len(set(ids)):
            problems.append(f"duplicate {kind} ids")
    ents = {e.id for e in state.entities}
    chapters = {c.id for c in state.chapters}
    scenes = {s.id for s in state.scenes}
    events = {ev.id for ev in state.events}
    for s in state.scenes:
        span(f"scene {s.id}", s.start, s.end)
        if s.chapter and s.chapter not in chapters:
            problems.append(f"scene {s.id}: unknown chapter {s.chapter}")
        for x in s.present + ([s.place] if s.place else []):
            if x not in ents:
                problems.append(f"scene {s.id}: unknown entity {x}")
    for e in state.entities:
        for d_ in e.descriptors + e.wardrobe:
            span(f"entity {e.id} descriptor", d_.start, d_.end)
    for ev in state.events:
        span(f"event {ev.id}", ev.start, ev.end)
        if ev.scene not in scenes:
            problems.append(f"event {ev.id}: unknown scene {ev.scene}")
        for x in ev.who + ev.with_ + ([ev.where] if ev.where else []):
            if x not in ents:
                problems.append(f"event {ev.id}: unknown entity {x}")
        for x in ev.because:
            if x not in events:
                problems.append(f"event {ev.id}: unknown event {x} in because")
    for r in state.relations:
        for x in (r.src, r.dst):
            if x not in ents:
                problems.append(f"relation {r.id}: unknown entity {x}")
        for x in r.evidence:
            if x not in events:
                problems.append(f"relation {r.id}: unknown event {x} in evidence")
    problems += lint(state)
    if not state.grid and state.duration > 0:     # the query units are cut from the chunk grid
        state.grid = [[t, min(t + IMPORT_GRID_S, state.duration)] for t in
                      (i * IMPORT_GRID_S for i in range(-(-int(state.duration) // int(IMPORT_GRID_S))))]
    return state, problems[:MAX_PROBLEMS]


def subtitle_chunks(subtitles: List[Dict[str, Any]], chunk_s: float) -> List[Chunk]:
    """Subtitles cut into chunk_s windows: the text-only stand-in for frame captions. A subtitle
    belongs to the window its start falls in; windows without one say so (the chunk grid stays
    contiguous, which the build expects)."""
    duration = max((float(s["end"]) for s in subtitles), default=0.0)
    n = max(1, -(-int(duration * 1000) // int(chunk_s * 1000)))
    texts: List[List[str]] = [[] for _ in range(n)]
    for s in sorted(subtitles, key=lambda s: float(s["start"])):
        text = " ".join(str(s.get("text", "")).split())
        if text:
            texts[min(n - 1, int(float(s["start"]) // chunk_s))].append(text)
    return [Chunk(i, i * chunk_s, min((i + 1) * chunk_s, duration), " ".join(t) or NO_SPEECH)
            for i, t in enumerate(texts)]
