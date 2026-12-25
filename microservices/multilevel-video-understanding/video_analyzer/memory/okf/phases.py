# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Phases 1-2: whole-video skeleton, then per-scene events (guided JSON).

The model answers in chunk ids; everything here converts to seconds, assigns
global ids, resolves entity references against the roster and runs
`state.repair`, so Phase 3 always starts from a valid state.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import re
from typing import Dict, List, Optional, Tuple

from video_analyzer.memory.okf import schema as S
from video_analyzer.memory.okf.captions import Chunk, fmt_chunk, fmt_chunks, mmss, windows
from video_analyzer.memory.okf.client import LLMError, OkfClient
from video_analyzer.memory.okf.state import (Chapter, Descriptor, Entity, Event, Outfit, Relation, Scene,
                                               VideoState, repair)
from video_analyzer.prompts import prompt_video_memory as P

log = logging.getLogger(__name__)


def slug(text: str) -> str:
    return S.slugify(text or "")[:48].strip("-")


def key(text: str) -> str:
    """Matching key: slug with naive singular tokens ("seedling-trays" ~ "seedling-tray")."""
    return "-".join(t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
                    for t in slug(text).split("-"))


def finalize_people(state: VideoState) -> None:
    """Person appearance keeps stable traits only (clothing moves out);
    clothing descriptors become wardrobe intervals."""
    for e in state.entities:
        if e.kind not in S.KINDS_WITH_WARDROBE:
            continue
        e.appearance = S.split_attire(e.appearance)[0] if e.appearance else ""
        if e.wardrobe:
            continue
        for d in sorted(e.descriptors, key=lambda d: d.start):
            if not S.has_attire(d.text):
                continue
            if e.wardrobe and S.outfit_key(e.wardrobe[-1].text) == S.outfit_key(d.text):
                e.wardrobe[-1].end = max(e.wardrobe[-1].end, d.end)
            else:
                e.wardrobe.append(Outfit(d.start, d.end, d.text))


class Grid:
    """chunk id <-> seconds on the shared caption grid."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.ids = [c.id for c in chunks]

    def clamp(self, cid: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, int(cid)))

    def start(self, cid: int) -> float:
        return self.by_id[cid].start

    def end(self, cid: int) -> float:
        return self.by_id[cid].end

    def at(self, t: float) -> Chunk:
        for c in self.chunks:
            if c.start <= t < c.end:
                return c
        return self.chunks[-1] if t >= self.chunks[-1].end else self.chunks[0]

    def within(self, t0: float, t1: float) -> List[Chunk]:
        return [c for c in self.chunks if t0 <= (c.start + c.end) / 2 < t1]


def roster_text(state: VideoState, grid: Grid, *, identity: bool = True) -> str:
    lines = []
    for e in state.entities:
        ds = "; ".join(f"\"{d.text}\" @c{grid.at(d.start).id}-c{grid.at(max(d.start, d.end - 1)).id}"
                       for d in e.descriptors[:6])
        ident = f" | {e.identity[:100]}" if identity and e.identity else ""
        lines.append(f"{e.id} | {e.kind} | {e.name}{ident}" + (f" | {ds}" if ds else ""))
    return "\n".join(lines) or "(none)"


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------


async def build_skeleton(client: OkfClient, chunks: List[Chunk], *, video_id: str, media_root: str,
                         duration: float, budget: int, overlap: int = 2,
                         max_tokens: int = 16384) -> Tuple[VideoState, Dict]:
    grid = Grid(chunks)
    total = await client.count_tokens(fmt_chunks(chunks))
    wins = windows(chunks, total, budget, overlap)
    state = VideoState(video_id, media_root, duration, [[c.start, c.end] for c in chunks],
                       generated_by="video-memory")
    meta = {"caption_tokens": total, "windows": [[w[0].id, w[-1].id] for w in wins]}
    system = P.SKELETON_SYSTEM + "\n\n" + P.SKELETON_EXAMPLE
    cut = None                                   # first chunk owned by the current window
    for k, win in enumerate(wins, 1):
        cont = ""
        if k > 1:
            last_ch = state.chapters[-1] if state.chapters else Chapter("c1", "")
            cont = P.SKELETON_CONTINUATION.format(
                k=k, n_win=len(wins), last_chapter_id=last_ch.id, last_chapter_title=last_ch.title,
                roster=roster_text(state, grid))
        user = P.SKELETON_USER.format(continuation=cont, n=len(win), first=win[0].id,
                                      last=win[-1].id, duration=mmss(duration),
                                      captions=fmt_chunks(win))
        label = f"Phase 1 skeleton (window {k}/{len(wins)}, c{win[0].id}-c{win[-1].id})"
        try:
            out = await client.json([{"role": "system", "content": system},
                                     {"role": "user", "content": user}], P.SKELETON_SCHEMA,
                                    max_tokens=max_tokens, label=label)
        except LLMError as e:
            # the cast came out first and is usually fine, the model then looped; keep it and
            # ask only for chapters / scenes / overview
            cast = _salvage_cast(e.partial)
            if not cast:
                raise
            log.warning("%s: salvaged %d entities from a truncated output, re-asking for scenes", label, len(cast))
            lo = win[0].id if k == 1 else wins[k - 2][-1].id + 1
            _merge_skeleton(state, {"entities": cast}, grid, lo=lo, hi=win[-1].id, k=k)
            meta.setdefault("salvaged_windows", []).append(k)
            user = P.SKELETON_USER.format(
                continuation=P.SKELETON_RECOVERY.format(roster=roster_text(state, grid)), n=len(win),
                first=win[0].id, last=win[-1].id, duration=mmss(duration), captions=fmt_chunks(win))
            out = await client.json([{"role": "system", "content": system},
                                     {"role": "user", "content": user}], P.SKELETON_SCHEMA,
                                    max_tokens=max_tokens, label=label + " (recovery)")
        # window k owns chunks from the end of window k-1's own range onward
        cut = win[0].id if k == 1 else wins[k - 2][-1].id + 1
        _merge_skeleton(state, out, grid, lo=cut, hi=win[-1].id, k=k)
        if len(wins) == 1:
            state.overview = out.get("overview", "").strip()
    if len(wins) > 1:
        chs = "\n".join(f"- {c.title}: {c.summary}" for c in state.chapters)
        r = await client.chat([{"role": "user", "content": P.OVERVIEW_USER.format(chapters=chs)}],
                              max_tokens=600, label="Phase 1 overview (multi-window)")
        state.overview = r["content"].strip()
    _renumber_scenes(state)
    finalize_people(state)
    meta["repair_skeleton"] = repair(state)
    return state, meta


def _salvage_cast(partial: Optional[Dict], cap: int = 60) -> List[Dict]:
    """Complete, de-duplicated entities of a truncated skeleton: first occurrence of an id wins and
    `-<number>` clones of an earlier id (the repetition loop) are dropped."""
    seen, out = set(), []
    for e in (partial or {}).get("entities", []):
        if not all(k in e for k in ("id", "name", "kind", "identity", "descriptors")):
            continue
        eid = slug(e["id"]) or slug(e["name"])
        base = re.sub(r"-\d+$", "", eid)
        if not eid or eid in seen or base in seen:
            continue
        seen.add(eid)
        out.append(e)
    return out[:cap]


def _merge_skeleton(state: VideoState, out: Dict, grid: Grid, *, lo: int, hi: int, k: int) -> None:
    last_ch = state.chapters[-1].id if state.chapters else None
    ch_map: Dict[str, str] = {}
    for c in out.get("chapters", []):
        cid = c["id"].strip() or f"c{len(state.chapters) + 1}"
        if k > 1 and cid == last_ch:
            ch_map[cid] = cid                    # continues the previous window's chapter
            continue
        new_id = cid if k == 1 else f"w{k}{cid}"
        ch_map[cid] = new_id
        state.chapters.append(Chapter(new_id, c["title"].strip(), c["summary"].strip()))

    ent_by_id = {e.id: e for e in state.entities}
    id_map: Dict[str, str] = {}
    for e in out.get("entities", []):
        eid = slug(e["id"]) or slug(e["name"])
        if not eid:
            continue
        id_map[e["id"]] = eid
        descs = [Descriptor(d["text"].strip(), grid.start(grid.clamp(d["start_chunk"], lo, hi)),
                            grid.end(grid.clamp(d["end_chunk"], lo, hi)))
                 for d in e.get("descriptors", []) if d.get("text", "").strip()]
        descs = [d for d in descs if d.end > d.start]
        if eid in ent_by_id:                     # same individual seen in an earlier window
            old = ent_by_id[eid]
            old.descriptors.extend(descs)
            old.aliases = list(dict.fromkeys(old.aliases + e.get("aliases", [])))
            if len(e.get("identity", "")) > len(old.identity):
                old.identity = e["identity"].strip()
            old.name_source = old.name_source or e.get("name_source", "").strip()
            old.appearance = old.appearance or e.get("appearance", "").strip()
            continue
        ent = Entity(eid, e["name"].strip() or eid, e["kind"], e.get("identity", "").strip(),
                     e.get("name_source", "").strip(), e.get("appearance", "").strip(),
                     [a for a in dict.fromkeys(e.get("aliases", [])) if a.strip()], descs)
        state.entities.append(ent)
        ent_by_id[eid] = ent

    by_key = {key(k): e.id for e in state.entities for k in (e.id, e.name, *e.aliases) if k}

    def ent_id(x: str) -> Optional[str]:
        x = (x or "").strip()
        if not x:
            return None
        y = id_map.get(x) or slug(x)
        return y if y in ent_by_id else by_key.get(key(x))

    # window k keeps only its own chunks [lo, hi]; the previous window's last
    # scene is cut where this window takes over
    for s in state.scenes:
        if s.end > grid.start(lo):
            s.end = grid.start(lo)
    for s in out.get("scenes", []):
        a = grid.clamp(s["start_chunk"], lo, hi)
        b = grid.clamp(s["end_chunk"], lo, hi)
        if b < a:
            continue
        place = ent_id(s.get("place", ""))
        place_text = "" if place else (s.get("place_text") or s.get("place") or "").strip()
        state.scenes.append(Scene(
            id=f"w{k}{s['id']}", chapter=ch_map.get(s["chapter"], s["chapter"]),
            title=s["title"].strip(), start=grid.start(a), end=grid.end(b),
            summary=s.get("summary", "").strip(), place=place, place_text=place_text,
            present=[y for y in (ent_id(x) for x in s.get("present", [])) if y]))
    # scenes pointing at an unknown chapter go to the nearest earlier chapter
    ch_ids = [c.id for c in state.chapters]
    for s in state.scenes:
        if s.chapter not in ch_ids and ch_ids:
            s.chapter = ch_ids[-1]


def _renumber_scenes(state: VideoState) -> None:
    state.scenes.sort(key=lambda s: (s.start, s.end))
    for i, s in enumerate(state.scenes, 1):
        s.id = f"s{i}"
    order = []
    for s in state.scenes:
        if s.chapter not in order:
            order.append(s.chapter)
    ren = {old: f"c{i}" for i, old in enumerate(order, 1)}
    for s in state.scenes:
        s.chapter = ren[s.chapter]
    state.chapters = sorted((c for c in state.chapters if c.id in ren),
                            key=lambda c: int(ren[c.id][1:]))
    for c in state.chapters:
        c.id = ren[c.id]


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------


class Resolver:
    """Model-written entity reference -> entity id (id, slug, name, alias)."""

    def __init__(self, state: VideoState):
        self.state = state
        self.rebuild()

    def rebuild(self) -> None:
        self.keys: Dict[str, str] = {}
        for e in self.state.entities:
            for k in [e.id, e.name, *e.aliases]:
                if k:
                    self.keys.setdefault(key(k), e.id)

    def __call__(self, x: str) -> Optional[str]:
        x = (x or "").strip()
        return self.keys.get(key(x)) if x else None


GAP_EVENT_CHUNKS = 3   # events longer than this do not count as covering a chunk


def scene_windows(state: VideoState, grid: Grid, window_chunks: int) -> List[Tuple[Scene, List[Chunk]]]:
    """Phase-2 call units: one per scene, never across scenes. A scene
    longer than `window_chunks` is cut into near-equal windows of consecutive
    chunks (its events keep the scene id): one call over a 30-chunk scene
    writes far fewer events per chunk."""
    out = []
    for s in sorted(state.scenes, key=lambda s: s.start):
        own = grid.within(s.start, s.end)
        if not own:
            continue
        n = max(1, -(-len(own) // window_chunks)) if window_chunks > 0 else 1
        size = -(-len(own) // n)
        out.extend((s, own[i:i + size]) for i in range(0, len(own), size))
    return out


async def extract_events(client: OkfClient, state: VideoState, chunks: List[Chunk], *,
                         concurrency: int = 8, max_tokens: int = 12288, window_chunks: int = 8,
                         new_entity_min_refs: int = 2, auto_object_min_refs: int = 3,
                         auto_object_min_scenes: int = 2, new_person_min_scenes: int = 0) -> Dict:
    """Phase 2: per-scene (windowed) calls whose chunk fields are an enum of the
    window's chunk ids, so the model cannot write scene-local numbers. A failed /
    truncated call is split in two and retried instead of dropped; chunks no short
    event covers are re-asked one by one (gap fill). Then the whole-video relation pass."""
    grid = Grid(chunks)
    full_roster = roster_text(state, grid)
    system = P.EVENTS_SYSTEM + "\n\n" + P.EVENTS_EXAMPLE
    sem = asyncio.Semaphore(concurrency)
    ch_title = {c.id: c.title for c in state.chapters}
    names = {e.id: e.name for e in state.entities}
    units = scene_windows(state, grid, window_chunks)
    meta_split: List[str] = []

    async def call(s: Scene, own: List[Chunk]):
        i0, i1 = grid.ids.index(own[0].id), grid.ids.index(own[-1].id)
        parts = []
        if i0 > 0:
            parts.append("CONTEXT (before this part): " + fmt_chunk(grid.chunks[i0 - 1]))
        parts.append(fmt_chunks(own))
        if i1 + 1 < len(grid.chunks):
            parts.append("CONTEXT (after this part): " + fmt_chunk(grid.chunks[i1 + 1]))
        sc_chunks = grid.within(s.start, s.end)
        place = names.get(s.place, s.place) if s.place else (s.place_text or "unknown")
        scene_line = (f"- {s.id} [c{sc_chunks[0].id}-c{sc_chunks[-1].id}, {mmss(s.start)}-{mmss(s.end)}] "
                      f"\"{s.title}\" (chapter \"{ch_title.get(s.chapter, '')}\"; place: {place}): {s.summary}")
        user = P.EVENTS_USER.format(
            roster=full_roster, scenes=scene_line, first=own[0].id, last=own[-1].id, captions="\n\n".join(parts))
        label = f"Phase 2 events {s.id} (c{own[0].id}-c{own[-1].id})"
        async with sem:
            try:
                return await client.json([{"role": "system", "content": system},
                                          {"role": "user", "content": user}],
                                         P.events_schema([c.id for c in own], [s.id]),
                                         max_tokens=max_tokens, label=label), None
            except Exception as e:  # noqa: BLE001 - one bad part must not kill the video
                log.warning("%s failed: %s", label, e)
                return None, str(e)

    async def run(s: Scene, own: List[Chunk]) -> List[Tuple[Scene, List[Chunk], Optional[Dict], Optional[str]]]:
        out, err = await call(s, own)
        if err is None or len(own) < 2:
            return [(s, own, out, err)]
        meta_split.append(f"{s.id} c{own[0].id}-c{own[-1].id}")
        h = len(own) // 2
        a, b = await asyncio.gather(run(s, own[:h]), run(s, own[h:]))
        return a + b

    done = [x for d in await asyncio.gather(*(run(s, own) for s, own in units)) for x in d]
    # gap fill: a chunk that no short event (<= GAP_EVENT_CHUNKS chunks) touches was lumped into
    # one long event or skipped (ezPQyB6iXg0 s7: ONE event for c40-c47 although c41-c44 show
    # food preparation, not coffee); re-ask it alone, once
    gaps = []
    for s, own, out, err in done:
        if err is not None:
            continue
        hit = set()
        for ev in (out or {}).get("events", []):
            a, b = int(ev["start_chunk"]), int(ev["end_chunk"])
            if b - a + 1 <= GAP_EVENT_CHUNKS:
                hit.update(range(a, b + 1))
        gaps += [(s, [c]) for c in own if c.id not in hit]
    filled = await asyncio.gather(*(call(s, own) for s, own in gaps))
    done += [(s, own, out, err) for (s, own), (out, err) in zip(gaps, filled)]
    results = [(gi, [s], out, err) for gi, (s, own, out, err) in enumerate(done)]
    meta = _assemble_events(state, grid, results, new_entity_min_refs=new_entity_min_refs,
                            auto_object_min_refs=auto_object_min_refs,
                            auto_object_min_scenes=auto_object_min_scenes,
                            new_person_min_scenes=new_person_min_scenes)
    meta["groups"] = [[s.id, own[0].id, own[-1].id] for s, own in units]
    meta["parts_split"] = meta_split
    meta["gap_fill"] = [f"{s.id} c{own[0].id}" for s, own in gaps]
    finalize_people(state)                     # clothing of new people -> wardrobe (as for the skeleton cast)
    meta["relations_llm"] = await extract_relations(client, state, max_tokens=min(max_tokens, 8192))
    meta["relations_cooccur"] = cooccur_relations(state)
    meta["relations_deduped"] = dedupe_relations(state)
    meta["repair_relations"] = repair(state)
    return meta


# ---------------------------------------------------------------------------
# Relations (graph edges between entities, each backed by events)
# ---------------------------------------------------------------------------

REL_MAX_PAIRS = 30             # candidate pairs shown to the relation pass
REL_EVENTS_PER_PAIR = 4        # shared events shown per pair
COOCCUR_MIN_EVENTS = 3         # "appears with" fallback: people sharing >= N events ...
COOCCUR_MAX_EVIDENCE = 5
COOCCUR_PER_ENTITY = 8         # ... at most this many such edges per entity
COOCCUR_LABEL = "appears with"


def _next_rel_id(state: VideoState) -> str:
    """r<max+1>: repair may have dropped relations, so len()+1 can collide."""
    return f"r{max([int(r.id[1:]) for r in state.relations if r.id[1:].isdigit()] or [0]) + 1}"


def _participants(ev: Event) -> List[str]:
    return list(dict.fromkeys(ev.who + ev.with_ + ([ev.where] if ev.where else [])))


def _related(state: VideoState, *, semantic_only: bool = False) -> set:
    return {frozenset((r.src, r.dst)) for r in state.relations
            if not (semantic_only and r.label == COOCCUR_LABEL)}


_GROUP = re.compile(r"\b(group|people|crowd|audience|friends|family|team|guests|staff|everyone|couple)\b", re.I)


def _individual(e: Entity) -> bool:
    return e.kind in ("person", "animal") and not _GROUP.search(f"{e.id} {e.name}")


def relation_candidates(state: VideoState) -> List[Tuple[str, str, List[Event]]]:
    """Unrelated pairs of individual people/animals that share events, most
    shared first, plus pairs (any kind) whose identity text names the other one
    (with the events of either that mention it). Places and objects only enter
    through such a mention: in a first trial (jtoq3S48Pgk) co-presence alone
    gave "works at Central Perk" / "lives in Apartment 42" for every friend.
    Groups ("group of friends") are not individuals. -> [(a, b, events)]."""
    by_id = {e.id: e for e in state.entities}
    ind = {i for i, e in by_id.items() if _individual(e)}
    shared: Dict[frozenset, List[Event]] = {}
    for ev in sorted(state.events, key=lambda e: (e.start, e.id)):
        for x, y in itertools.combinations(sorted(p for p in _participants(ev) if p in ind), 2):
            shared.setdefault(frozenset((x, y)), []).append(ev)
    related = _related(state)
    for a in state.entities:
        for b in state.entities:
            if a.id == b.id or len(b.name) < 3 or frozenset((a.id, b.id)) in shared \
                    or _GROUP.search(f"{a.id} {b.id}"):
                continue
            if re.search(rf"\b{re.escape(b.name)}\b", a.identity or "", re.I):
                evs = [ev for ev in state.events if a.id in _participants(ev)
                       and re.search(rf"\b{re.escape(b.name)}\b", ev.text, re.I)]
                if evs:
                    shared[frozenset((a.id, b.id))] = evs
    pairs = [(sorted(k), v) for k, v in shared.items()
             if k not in related and all(x in by_id for x in k)]
    pairs.sort(key=lambda kv: (-len(kv[1]), kv[0]))
    return [(k[0], k[1], v) for k, v in pairs[:REL_MAX_PAIRS]]


async def extract_relations(client: OkfClient, state: VideoState, *, max_tokens: int = 8192) -> Dict:
    """One guided-JSON call over the whole video: candidate pairs + their shared
    events -> relations whose ends are cast ids and whose evidence is listed
    event ids (both enums), validated and merged into `state.relations`."""
    cands = relation_candidates(state)
    if not cands:
        return {"pairs": 0, "added": 0}
    ids = list(dict.fromkeys(x for a, b, _ in cands for x in (a, b)))
    names = {e.id: e for e in state.entities}
    roster = "\n".join(f"{i} | {names[i].kind} | {names[i].name}"
                       + (f" | {names[i].identity[:120]}" if names[i].identity else "") for i in ids)
    shown: List[str] = []
    lines = []
    for a, b, evs in cands:
        lines.append(f"- {a} + {b} ({len(evs)} shared events):")
        for ev in evs[:REL_EVENTS_PER_PAIR]:
            lines.append(f"  [{ev.id} {mmss(ev.start)}] {ev.text}")
            shown.append(ev.id)
    shown = list(dict.fromkeys(shown))
    user = P.RELATIONS_USER.format(roster=roster, pairs="\n".join(lines))
    try:
        out = await client.json([{"role": "system", "content": P.RELATIONS_SYSTEM},
                                 {"role": "user", "content": user}],
                                P.relations_schema(ids, shown), max_tokens=max_tokens,
                                label=f"Phase 2 relations ({len(cands)} pairs)")
    except Exception as e:  # noqa: BLE001 - relations are an add-on: keep the events
        log.warning("relation pass failed: %s", e)
        return {"pairs": len(cands), "added": 0, "error": str(e)}
    have = {(r.src, r.label.lower(), r.dst) for r in state.relations}
    listed = {frozenset((a, b)) for a, b, _ in cands}
    pair_events = {frozenset((a, b)): {ev.id for ev in evs[:REL_EVENTS_PER_PAIR]} for a, b, evs in cands}
    added = 0
    for r in out.get("relations", []):
        src, dst, label = r.get("src"), r.get("dst"), (r.get("label") or "").strip()
        # only the listed pairs, with that pair's own events as evidence (the enum alone lets the
        # model pair anyone with anyone: "Rachel is mother of <someone she sits next to>")
        pair = frozenset((src, dst))
        ev = [x for x in dict.fromkeys(r.get("evidence", [])) if x in pair_events.get(pair, ())]
        # family / marriage only when an evidence sentence (or an identity) says so: in a trial a
        # proposal scene among friends gave six "is married to" edges
        if _FAMILY.search(label) and not any(
                _FAMILY_WORDS.search(e.text) for e in map(state.event, ev) if e) and not any(
                _FAMILY_WORDS.search(names[x].identity or "") for x in (src, dst) if x in names):
            continue
        if (pair not in listed or src not in names or dst not in names or src == dst or not label or not ev
                or label.lower() == COOCCUR_LABEL or (src, label.lower(), dst) in have):
            continue
        have.add((src, label.lower(), dst))
        state.relations.append(Relation(_next_rel_id(state), src, label, dst, ev))
        added += 1
    return {"pairs": len(cands), "added": added}


_SYMMETRIC = re.compile(r"friend|married|spouse|sibling|colleague|co-?worker|partner|dating|\bdates\b|"
                        r"neighbou?r|competes|rival|roommate|teammate|appears with", re.I)
_KINSHIP = re.compile(r"\b(mother|father|parent|son|daughter|child|grand\w+|aunt|uncle|niece|nephew)\b", re.I)


_FAMILY = re.compile(r"marri|spouse|husband|wife|\b(mother|father|parent|son|daughter|sibling|brother|sister|"
                     r"child|grand\w+|aunt|uncle|niece|nephew|cousin)\b", re.I)
_FAMILY_WORDS = re.compile(r"marri|wedding|spouse|husband|wife|fianc|\b(mother|mom|mum|father|dad|parents?|sons?|"
                           r"daughters?|siblings?|brothers?|sisters?|grand\w+|aunt|uncle|niece|nephew|cousin|family)\b",
                           re.I)


def _label_key(label: str) -> str:
    return re.sub(r"^(is|are)\s+", "", re.sub(r"\s+", " ", label.strip().lower()))


def dedupe_relations(state: VideoState) -> int:
    """One edge per meaning: symmetric relations (friend of, married to, sibling,
    colleague, appears with ...) are undirected, so A-B and B-A merge; directed
    ones merge on (src, label, dst); evidence is unioned. A kinship label that
    points both ways (A mother of B and B mother of A) is a contradiction: both
    dropped. Self relations dropped (a merge can make them). Runs after the
    relation pass and again after the agent (merges re-point relations).
    -> number of relations removed."""
    before = len(state.relations)
    kept: Dict[Tuple, Relation] = {}
    for r in state.relations:
        if r.src == r.dst:
            continue
        lk = _label_key(r.label)
        k = (frozenset((r.src, r.dst)), lk) if _SYMMETRIC.search(lk) else (r.src, lk, r.dst)
        if k in kept:
            kept[k].evidence.extend(x for x in r.evidence if x not in kept[k].evidence)
        else:
            kept[k] = r
    bad = {k for k in kept if len(k) == 3 and _KINSHIP.search(k[1]) and (k[2], k[1], k[0]) in kept}
    state.relations = [r for k, r in kept.items() if k not in bad]
    return before - len(state.relations)


def cooccur_relations(state: VideoState) -> int:
    """Code fallback edge so a seed person reaches the people it is on screen
    with in one hop: people/animals sharing >= COOCCUR_MIN_EVENTS events and no
    relation get `appears with` (evidence = shared events), at most
    COOCCUR_PER_ENTITY per entity."""
    kinds = {e.id: e.kind for e in state.entities}
    shared: Dict[Tuple[str, str], List[str]] = {}
    for ev in sorted(state.events, key=lambda e: (e.start, e.id)):
        ps = sorted(x for x in set(ev.who + ev.with_) if kinds.get(x) in ("person", "animal"))
        for pair in itertools.combinations(ps, 2):
            shared.setdefault(pair, []).append(ev.id)
    related = _related(state)
    deg: Dict[str, int] = {}
    added = 0
    for (a, b), evs in sorted(shared.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(evs) < COOCCUR_MIN_EVENTS or frozenset((a, b)) in related:
            continue
        if deg.get(a, 0) >= COOCCUR_PER_ENTITY or deg.get(b, 0) >= COOCCUR_PER_ENTITY:
            continue
        state.relations.append(Relation(_next_rel_id(state), a, COOCCUR_LABEL, b,
                                        evs[:COOCCUR_MAX_EVIDENCE]))
        deg[a], deg[b] = deg.get(a, 0) + 1, deg.get(b, 0) + 1
        added += 1
    return added


def _event_scene(ev: Dict, group: List[Scene], grid: Grid) -> Scene:
    """The scene an event belongs to: its `scene` field if it names a scene of
    this group, else the scene containing its start chunk."""
    by_id = {s.id: s for s in group}
    if ev.get("scene") in by_id:
        return by_id[ev["scene"]]
    try:
        t = grid.start(int(ev["start_chunk"]))
    except (KeyError, ValueError):
        return group[0]
    return next((s for s in group if s.start <= t < s.end), group[0] if t < group[0].start else group[-1])


def _assemble_events(state: VideoState, grid: Grid, results, *, new_entity_min_refs: int = 2,
                     auto_object_min_refs: int = 3, auto_object_min_scenes: int = 2,
                     new_person_min_scenes: int = 0) -> Dict:
    """Scene-local chunk numbers are shifted, not clamped, and exact duplicate
    events of one scene are merged (both counted in meta).
    new_person_min_scenes > 0: a proposed person/animal must be referenced in
    that many different scenes (per-scene calls each invent "man-in-white-robe"
    for someone they cannot place; one-scene people stay in the event text)."""
    resolve = Resolver(state)
    meta = {"parts_failed": [], "unresolved_refs": {}, "new_entities_kept": [],
            "new_entities_dropped": [], "chunk_offset_fixed": 0, "chunk_clamped": 0, "events_deduped": 0}
    # 1) new entities proposed by any part, counted by references
    proposed: Dict[str, Entity] = {}
    for gi, group, out, err in results:
        if err:
            meta["parts_failed"].append([f"{group[0].id}..{group[-1].id}", err])
        for ne in (out or {}).get("new_entities", []):
            nid = key(ne["id"]) or key(ne["name"])
            if nid and not resolve(nid) and not resolve(ne["name"]) and nid not in proposed:
                proposed[nid] = Entity(nid, ne["name"].strip() or nid, ne["kind"],
                                       ne.get("identity", "").strip(),
                                       appearance=ne.get("appearance", "").strip())
    # objects the model referenced by a made-up id without proposing them:
    # recurring ones (>= auto_object_min_refs events in >= auto_object_min_scenes
    # scenes) become object entities, the rest stay in the event text
    seen: Dict[str, List[str]] = {}
    seen_sc: Dict[str, set] = {}
    for gi, group, out, _ in results:
        for ev in (out or {}).get("events", []):
            sc = _event_scene(ev, group, grid)
            for x in ev.get("with", []) + ev.get("who", []):
                if x.strip() and not resolve(x):
                    seen.setdefault(key(x), []).append(x)
                    seen_sc.setdefault(key(x), set()).add(sc.id)
    for k, xs in seen.items():
        if (k and k not in {key(p) for p in proposed} and len(xs) >= auto_object_min_refs
                and len(seen_sc[k]) >= auto_object_min_scenes):
            proposed[k] = Entity(k, xs[0].replace("-", " ").strip().capitalize(), "object",
                                 "Recurring object referenced by events.")
    prop_keys = {key(k): pid for pid, e in proposed.items() for k in (pid, e.name)}

    def ref(x: str) -> Optional[str]:
        y = resolve(x)
        if y:
            return y
        y = prop_keys.get(key(x))
        if y is None and (x or "").strip():
            meta["unresolved_refs"][x] = meta["unresolved_refs"].get(x, 0) + 1
        return y

    raw = []
    prop_refs: Dict[str, int] = {k: 0 for k in proposed}
    prop_scenes: Dict[str, set] = {k: set() for k in proposed}
    for gi, group, out, _ in results:
        for li, ev in enumerate((out or {}).get("events", []), 1):
            who = [y for y in (ref(x) for x in ev.get("who", [])) if y]
            wth = [y for y in (ref(x) for x in ev.get("with", [])) if y]
            where = ref(ev.get("where", ""))
            for y in who + wth + ([where] if where else []):
                if y in prop_refs:
                    prop_refs[y] += 1
                    prop_scenes[y].add(_event_scene(ev, group, grid).id)
            # caption phrase per person; ids resolved like who/with
            ev = dict(ev, _mentions=[{"id": y, "as": " ".join(str(m.get("as", "")).split())}
                                     for m in ev.get("mentions", [])
                                     for y in [resolve(m.get("id", "")) or prop_keys.get(key(m.get("id", "")))]
                                     if y and str(m.get("as", "")).strip()])
            raw.append((gi, li, _event_scene(ev, group, grid), ev, who, wth, where))
    keep_new = {k for k, n in prop_refs.items() if n >= new_entity_min_refs}
    if new_person_min_scenes > 0:
        single = {k for k in keep_new if proposed[k].kind in ("person", "animal")
                  and len(prop_scenes[k]) < new_person_min_scenes}
        keep_new -= single
        meta["new_entities_single_scene"] = sorted(single)
    for k in proposed:
        (meta["new_entities_kept"] if k in keep_new else meta["new_entities_dropped"]).append(k)
    state.entities.extend(proposed[k] for k in proposed if k in keep_new)
    ok_ids = {e.id for e in state.entities}

    # 2) events with global ids; part-local index -> global id for because/evidence
    local: Dict[Tuple[int, int], str] = {}
    _add_events(state, grid, raw, local, ok_ids, meta)

    # 3) relations (deduped by endpoints + label; evidence unioned)
    rel_by_key: Dict[Tuple[str, str, str], Relation] = {}
    for gi, group, out, _ in results:
        for r in (out or {}).get("relations", []):
            src, dst = ref(r["src"]), ref(r["dst"])
            label = r["label"].strip()
            if not (src and dst and label) or src == dst or src not in ok_ids or dst not in ok_ids:
                continue
            ev_ids = [local.get((gi, int(i))) for i in r.get("evidence", [])]
            rk = (src, label.lower(), dst)
            if rk not in rel_by_key:
                rel_by_key[rk] = Relation(f"r{len(rel_by_key) + 1}", src, label, dst, [])
            rel_by_key[rk].evidence.extend(x for x in ev_ids if x and x not in rel_by_key[rk].evidence)
    state.relations.extend(rel_by_key.values())
    meta["repair_events"] = repair(state)
    return meta


def _scene_chunk(v, lo: int, hi: int, meta: Dict) -> int:
    """A chunk number inside [lo, hi] as is; a scene-local number (0.., < lo)
    shifted by lo when that lands inside; anything else clamped."""
    v = int(v)
    if lo <= v <= hi:
        return v
    if 0 <= v < lo and lo + v <= hi:
        meta["chunk_offset_fixed"] += 1
        return lo + v
    meta["chunk_clamped"] += 1
    return max(lo, min(hi, v))


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower()).rstrip(".")


def _add_events(state: VideoState, grid: Grid, raw, local: Dict, ok_ids: set, meta: Dict) -> None:
    seen: Dict[Tuple[str, str], Event] = {}
    n = 0
    for gi, li, sc, ev, who, wth, where in raw:
        sc_chunks = grid.within(sc.start, sc.end) or [grid.at(sc.start)]
        lo, hi = sc_chunks[0].id, sc_chunks[-1].id
        a = _scene_chunk(ev["start_chunk"], lo, hi, meta)
        b = max(a, _scene_chunk(ev["end_chunk"], lo, hi, meta))
        start, end = max(sc.start, grid.start(a)), min(sc.end, grid.end(b))
        who = [x for x in dict.fromkeys(who) if x in ok_ids]
        wth = [x for x in dict.fromkeys(wth) if x in ok_ids and x not in who]
        osts = [t.strip() for t in dict.fromkeys(ev.get("on_screen_text", [])) if t.strip()]
        cnt = [c.strip() for c in ev.get("count", []) if c.strip()]
        because = [local.get((gi, int(i))) for i in ev.get("because", []) if 0 < int(i) < li]
        ments = [m for m in ev.get("_mentions", []) if m["id"] in ok_ids]
        chunk_ids = [c for c in grid.ids if a <= c <= b]
        k = (sc.id, _norm_text(ev["text"]))
        e = seen.get(k)
        # the same sentence on touching / overlapping spans (a window's CONTEXT chunk, a
        # model repeat) is one event; far apart it may be a real repetition: keep both
        if e is not None and start <= e.end + 1e-6 and end >= e.start - 1e-6:
            e.start, e.end = min(e.start, start), max(e.end, end)
            e.who += [x for x in who if x not in e.who]
            e.with_ += [x for x in wth if x not in e.with_ and x not in e.who]
            e.on_screen_text += [t for t in osts if t not in e.on_screen_text]
            e.count += [c for c in cnt if c not in e.count]
            e.because += [x for x in because if x and x not in e.because and x != e.id]
            e.mentions += [m for m in ments if m not in e.mentions]
            e.chunks = sorted(set(e.chunks) | set(chunk_ids))
            local[(gi, li)] = e.id
            meta["events_deduped"] += 1
            continue
        n += 1
        e = Event(f"ev{n:04d}", sc.id, start, end, ev["text"].strip(), who=who, with_=wth,
                  where=where if where in ok_ids else None, on_screen_text=osts, count=cnt,
                  because=[x for x in because if x], mentions=ments, chunks=chunk_ids)
        local[(gi, li)] = e.id
        seen[k] = e
        state.events.append(e)
