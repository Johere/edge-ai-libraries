# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""VideoState -> the JSON the answer side reads.

The dev repo also renders the OKF-V/0.3 Markdown bundle (okf_corpus / okf_index); the
service keeps only what questions are answered from: `.okf_state.json` (the memory) and
`.okf_query_index.json` (units, entity keys, events, on-screen text). Event refs use the
same numbering as the Markdown bundle (scene page path + "#e<n>"), so query indexes are
byte-compatible with the dev repo's.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from video_analyzer.memory.okf import schema as S
from video_analyzer.memory.okf.captions import mmss
from video_analyzer.memory.okf.state import VideoState

SLUG_PART = 40


def _slug(text: str) -> str:
    return S.slugify(text)[:SLUG_PART].rstrip("-") or "untitled"


def page_paths(state: VideoState) -> Tuple[Dict[str, str], Dict[str, str]]:
    """chapter id -> path, scene id -> path (deterministic, time-ordered)."""
    ch_order = sorted(state.chapters, key=lambda c: (state.chapter_span(c.id) or (0, 0))[0])
    ch_path, sc_path = {}, {}
    for i, c in enumerate(ch_order, 1):
        ch_path[c.id] = f"{S.DIR_TIMELINE}/c{i:02d}-0-{_slug(c.title)}"
        for j, s in enumerate(sorted(state.scenes_of(c.id), key=lambda s: s.start), 1):
            sc_path[s.id] = f"{S.DIR_TIMELINE}/c{i:02d}-s{j:03d}-{_slug(s.title)}"
    return ch_path, sc_path


def event_refs(state: VideoState) -> Dict[str, str]:
    """event id -> entry ref: events numbered per scene in time order (dev repo build_corpus)."""
    _, sc_path = page_paths(state)
    ev_ref: Dict[str, str] = {}
    by_scene: Dict[str, List] = defaultdict(list)
    for ev in sorted(state.events, key=lambda e: (e.start, e.end, e.id)):
        by_scene[ev.scene].append(ev)
    for sid, evs in by_scene.items():
        for n, ev in enumerate(evs, 1):
            ev_ref[ev.id] = S.entry_ref(sc_path[sid], f"e{n}")
    return ev_ref


ORD = {1: "1st", 2: "2nd", 3: "3rd"}


def _ordinal(n: int) -> str:
    return ORD.get(n if n < 20 else n % 10, f"{n}th") if not 10 < n % 100 < 14 else f"{n}th"


def entity_keys(state: VideoState) -> Dict[str, Dict]:
    """Referring keys per entity, all code-derived except role (look): how the
    captions describe it (mention phrases by frequency), when it is first seen and
    its rank among entities of its kind by first appearance."""
    from collections import Counter
    phrases: Dict[str, Counter] = defaultdict(Counter)
    first: Dict[str, Tuple[float, int]] = {}     # (time, position among the event's participants)
    for ev in sorted(state.events, key=lambda e: (e.start, e.end, e.id)):
        for m in ev.mentions:
            phrases[m["id"]][m["as"].strip().lower()] += 1
        for i, x in enumerate(dict.fromkeys(ev.who + ev.with_ + ([ev.where] if ev.where else []))):
            first[x] = min(first.get(x, (ev.start, i)), (ev.start, i))
    kind = {e.id: e.kind for e in state.entities}
    rank: Dict[str, int] = {}
    for k in set(kind.values()):
        ids = sorted((x for x in first if kind.get(x) == k), key=lambda x: (first[x], x))
        rank.update({x: i for i, x in enumerate(ids, 1)})
    out = {}
    for e in state.entities:
        if e.id not in first:
            continue
        out[e.id] = {"role": e.role, "kind": e.kind, "first_seen": first[e.id][0], "rank": rank[e.id],
                     "phrases": [p for p, _ in phrases[e.id].most_common(8)],
                     "looks": [l for l in e.looks]}
    return out


def keys_text(k: Dict) -> str:
    parts = []
    if k["role"]:
        parts.append(f"Role: {k['role']}.")
    if k["phrases"]:
        parts.append("Captions describe it as: " + "; ".join(f"'{p}'" for p in k["phrases"]) + ".")
    parts.append(f"First seen at {mmss(k['first_seen'])} ({_ordinal(k['rank'])} {k['kind']} to appear).")
    frames = sorted({t for l in k["looks"] for t in l.get("frames", [])})
    if frames:
        parts.append(f"(Checked in frames at {', '.join(mmss(t) for t in frames[:6])}.)")
    return " ".join(parts)


OCC_LIST = 40        # stretches spelled out in the occurrence text
OCC_SUPPORTS = 20    # stretches whose first event is cited (a picked entry pulls its supports)


def occurrences(state: VideoState, eid: str) -> List[Tuple[float, float, str]]:
    """Where an entity is on screen, as separate stretches: the spans of the
    events it takes part in (who / with / where), with touching or overlapping
    spans merged, so one appearance written as events in consecutive chunks
    counts once. -> [(start, end, first event id)] in time order. Code-derived
    (no model call), so counting / "first / last time" questions get an explicit
    list instead of having to add events up."""
    evs = sorted((ev for ev in state.events if eid in ev.who or eid in ev.with_ or ev.where == eid),
                 key=lambda e: (e.start, e.end, e.id))
    out: List[List] = []
    for ev in evs:
        if out and ev.start <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], ev.end)
        else:
            out.append([ev.start, ev.end, ev.id])
    return [tuple(x) for x in out]


def occurrence_text(occ: List[Tuple[float, float, str]]) -> str:
    n = len(occ)
    head = f"Appears in {n} separate stretch{'es' if n != 1 else ''} of the video: "
    body = ", ".join(f"({i}) {mmss(a)}-{mmss(b)}" for i, (a, b, _) in enumerate(occ[:OCC_LIST], 1))
    return head + body + (f", and {n - OCC_LIST} more" if n > OCC_LIST else "") + "."


QUERY_INDEX_VERSION = 1
# retrieval / frame address: 60 s chunks are split into 20 s units (the dev repo's OKF_QUERY_UNIT_S
# override is a parameter here; the memory profile picks it from the chunk duration)
UNIT_S = 20.0


def query_index(state: VideoState, ev_ref: Dict[str, str], captions=None, unit_s: float = UNIT_S) -> Dict:
    """`.okf_query_index.json`: the bundle organised by how questions point at
    things, each part matched by code at answer time (tools/okf_query_exec.py):

      captions   the raw captions the bundle was built from (evidence floor)
      units      unit_s windows (60 s chunks / 3): retrieval and frame addresses, with
                 the events overlapping them
      scenes     timeline (resident map)
      entities   referring keys (name, aliases, role, appearance, caption phrases,
                 wardrobe periods, first seen + rank in kind), occurrences
      events     span, chunks, roles, caption mentions, on-screen text, counts,
                 prev / next in time, k-th event of each participant
      text       on-screen string -> events
    Everything is derived from the state; no model call."""
    _, sc_path = page_paths(state)
    evs = sorted(state.events, key=lambda e: (e.start, e.end, e.id))
    keys = entity_keys(state)
    nth: Dict[str, int] = defaultdict(int)
    events = []
    for i, ev in enumerate(evs):
        parts = list(dict.fromkeys(ev.who + ev.with_ + ([ev.where] if ev.where else [])))
        k = {}
        for x in parts:
            nth[x] += 1
            k[x] = nth[x]
        events.append({"id": ev.id, "ref": ev_ref.get(ev.id), "span": [ev.start, ev.end], "scene": ev.scene,
                       "chunks": ev.chunks, "text": ev.text, "who": ev.who, "with": ev.with_,
                       "where": ev.where, "mentions": ev.mentions, "ocr": ev.on_screen_text,
                       "count": ev.count, "because": ev.because, "verified": ev.verified,
                       "prev": evs[i - 1].id if i else None,
                       "next": evs[i + 1].id if i + 1 < len(evs) else None, "nth": k})
    entities = []
    for e in state.entities:
        occ = occurrences(state, e.id)
        kk = keys.get(e.id, {})
        entities.append({"id": e.id, "name": e.name, "kind": e.kind, "aliases": e.aliases,
                         "name_source": e.name_source, "identity": e.identity, "role": e.role,
                         "appearance": e.appearance, "phrases": kk.get("phrases", []),
                         "wardrobe": [{"span": [o.start, o.end], "text": o.text} for o in e.wardrobe],
                         "first_seen": kk.get("first_seen"), "rank": kk.get("rank"),
                         "occurrences": [{"n": n, "span": [a, b], "first_event": x}
                                         for n, (a, b, x) in enumerate(occ, 1)],
                         "events": nth.get(e.id, 0), "looks": e.looks})
    text: Dict[str, List[str]] = defaultdict(list)
    for ev in evs:
        for t in ev.on_screen_text:
            text[t].append(ev.id)
    grid = state.grid or ([[c.start, c.end] for c in captions] if captions else [])
    units = []
    for a, b in grid:
        if b <= a:                           # a degenerate caption chunk (e.g. last row 3900-3898)
            continue
        n = max(1, round((b - a) / unit_s))
        for j in range(n):
            u0, u1 = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            units.append({"id": f"u{len(units)}", "span": [round(u0, 2), round(u1, 2)],
                          "events": [ev.id for ev in evs if ev.start < u1 and ev.end > u0]})
    return {
        "version": QUERY_INDEX_VERSION, "video_id": state.video_id, "duration": state.duration,
        "overview": state.overview,
        "captions": [{"chunk": c.id, "span": [c.start, c.end], "text": c.text} for c in (captions or [])],
        "units": units,
        "scenes": [{"id": sc.id, "path": sc_path.get(sc.id), "span": [sc.start, sc.end], "title": sc.title,
                    "chapter": sc.chapter, "summary": sc.summary, "place": sc.place or sc.place_text,
                    "present": sc.present} for sc in sorted(state.scenes, key=lambda x: x.start)],
        "chapters": [{"id": c.id, "title": c.title, "span": list(state.chapter_span(c.id) or (0, 0))}
                     for c in state.chapters],
        "entities": entities, "events": events,
        "text": [{"text": t, "events": ids} for t, ids in text.items()],
        "relations": [{"src": r.src, "label": r.label, "dst": r.dst, "evidence": r.evidence}
                      for r in state.relations],
    }


def lint(state: VideoState) -> List[str]:
    """Profile 0.3 rules V1-V3 (on the state; C-rules run on the bundle)."""
    out = []
    sc = sorted(state.scenes, key=lambda s: s.start)
    if sc and (sc[0].start != 0 or (state.duration and abs(sc[-1].end - state.duration) > 1e-6)):
        out.append(f"V1: scenes cover {sc[0].start:g}-{sc[-1].end:g}, video is 0-{state.duration:g}")
    for a, b in zip(sc, sc[1:]):
        if abs(a.end - b.start) > 1e-6:
            out.append(f"V1: {a.id} ends {a.end:g}, {b.id} starts {b.start:g}")
    by_id = {s.id: s for s in state.scenes}
    for ev in state.events:
        s = by_id.get(ev.scene)
        if s is None or ev.start < s.start - 1e-6 or ev.end > s.end + 1e-6:
            out.append(f"V2: event {ev.id} [{ev.start:g},{ev.end:g}] outside scene {ev.scene}")
    for r in state.relations:
        if not r.evidence:
            out.append(f"V3: relation {r.id} ({r.src} {r.label} {r.dst}) has no evidence")
    return out


def write_memory(state: VideoState, out_dir, captions=None, meta: Dict = None, unit_s: float = UNIT_S) -> Dict:
    """Write .okf_state.json, .okf_query_index.json and .okf_meta.json to `out_dir`.
    Returns counts for the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_ref = event_refs(state)
    state.save(out_dir / ".okf_state.json")
    _atomic_text(out_dir / ".okf_query_index.json", json.dumps(query_index(state, ev_ref, captions, unit_s=unit_s), ensure_ascii=False))
    if meta is not None:
        _atomic_text(out_dir / ".okf_meta.json", json.dumps(meta | {"schema_version": 1}, ensure_ascii=False, indent=1))
    return {"scenes": len(state.scenes), "chapters": len(state.chapters), "events": len(state.events),
            "entities": len(state.entities), "relations": len(state.relations),
            "lint": lint(state)}


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
