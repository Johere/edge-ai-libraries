# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""VideoState: the authoritative video memory, JSON-serializable.

Everything the memory says is derived from this one structure, so every phase
edits state and `render.py` is the only writer. Times are seconds on the video
timeline; scenes tile [0, duration] (see `repair`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from video_analyzer.memory.okf import schema as S


@dataclass
class Descriptor:
    """How captions refer to an entity without its name ("man in orange jacket")."""
    text: str
    start: float
    end: float


@dataclass
class Outfit:
    start: float
    end: float
    text: str


@dataclass
class Entity:
    id: str                                  # slug; page = entities/<id>
    name: str
    kind: str                                # S.ENTITY_KINDS
    identity: str = ""                       # who/what + role
    name_source: str = ""                    # "on-screen text 'KEVIN' at 0:00"
    appearance: str = ""                     # stable traits only
    aliases: List[str] = field(default_factory=list)          # name variants only
    descriptors: List[Descriptor] = field(default_factory=list)
    wardrobe: List[Outfit] = field(default_factory=list)      # person only
    # omitted from JSON when empty: role seen in frames ("judge", "customer")
    # and the looks that verified identity / keys ({"op", "frames", "note"})
    role: str = ""
    looks: List[Dict] = field(default_factory=list)


@dataclass
class Chapter:
    id: str                                  # "c01"
    title: str
    summary: str = ""


@dataclass
class Scene:
    id: str                                  # "s001"
    chapter: str
    title: str
    start: float
    end: float
    summary: str = ""
    place: Optional[str] = None              # entity id (kind=place)
    place_text: str = ""                     # one-off place, no page
    present: List[str] = field(default_factory=list)          # entity ids


@dataclass
class Event:
    id: str                                  # "ev0001"
    scene: str
    start: float
    end: float
    text: str
    who: List[str] = field(default_factory=list)              # entity ids
    with_: List[str] = field(default_factory=list)            # entity ids (objects)
    where: Optional[str] = None              # entity id (kind=place)
    on_screen_text: List[str] = field(default_factory=list)   # verbatim
    count: List[str] = field(default_factory=list)            # "seedling trays: 3"
    because: List[str] = field(default_factory=list)          # event ids
    verified: str = ""                       # "process:frame-check" after a look
    # omitted from JSON when empty: how the captions describe each person here
    # ({"id", "as": "woman in blue holding a baby"}) and the caption chunks behind the event
    mentions: List[Dict] = field(default_factory=list)
    chunks: List[int] = field(default_factory=list)


@dataclass
class Relation:
    id: str
    src: str                                 # entity id
    label: str                               # "dates", "is married to", "owns"
    dst: str                                 # entity id
    evidence: List[str] = field(default_factory=list)         # event ids


@dataclass
class VideoState:
    video_id: str
    media_root: str
    duration: float
    grid: List[List[float]] = field(default_factory=list)     # chunk spans by chunk id
    overview: str = ""
    chapters: List[Chapter] = field(default_factory=list)
    scenes: List[Scene] = field(default_factory=list)
    entities: List[Entity] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)
    # audit trail: {"op", "args", "by", "note"} per edit; looks record frames
    provenance: List[Dict] = field(default_factory=list)
    generated_by: str = ""

    # -- lookup ------------------------------------------------------------

    def entity(self, eid: str) -> Optional[Entity]:
        return next((e for e in self.entities if e.id == eid), None)

    def scene(self, sid: str) -> Optional[Scene]:
        return next((s for s in self.scenes if s.id == sid), None)

    def event(self, evid: str) -> Optional[Event]:
        return next((e for e in self.events if e.id == evid), None)

    def scenes_of(self, chapter_id: str) -> List[Scene]:
        return [s for s in self.scenes if s.chapter == chapter_id]

    def chapter_span(self, chapter_id: str):
        sc = self.scenes_of(chapter_id)
        return (min(s.start for s in sc), max(s.end for s in sc)) if sc else None

    def references(self, eid: str) -> int:
        """How many events/scenes/relations point at entity `eid`."""
        n = sum(eid in ev.who or eid in ev.with_ or ev.where == eid for ev in self.events)
        n += sum(eid in s.present or s.place == eid for s in self.scenes)
        n += sum(eid in (r.src, r.dst) for r in self.relations)
        return n

    # -- (de)serialization ---------------------------------------------------

    def to_json(self) -> Dict:
        d = asdict(self)
        for ev in d["events"]:
            ev["with"] = ev.pop("with_")
            _drop_empty(ev, OPTIONAL_EVENT_FIELDS)
        for e in d["entities"]:
            _drop_empty(e, OPTIONAL_ENTITY_FIELDS)
        return d

    @classmethod
    def from_json(cls, d: Dict) -> "VideoState":
        d = dict(d)
        ents = []
        for e in d.get("entities", []):
            e = dict(e)
            e["descriptors"] = [Descriptor(**x) for x in e.get("descriptors", [])]
            e["wardrobe"] = [Outfit(**x) for x in e.get("wardrobe", [])]
            ents.append(Entity(**e))
        events = []
        for ev in d.get("events", []):
            ev = dict(ev)
            ev["with_"] = ev.pop("with", ev.pop("with_", []))
            events.append(Event(**ev))
        return cls(
            video_id=d["video_id"], media_root=d["media_root"], duration=float(d["duration"]),
            grid=d.get("grid", []), overview=d.get("overview", ""),
            chapters=[Chapter(**x) for x in d.get("chapters", [])],
            scenes=[Scene(**x) for x in d.get("scenes", [])],
            entities=ents, events=events,
            relations=[Relation(**x) for x in d.get("relations", [])],
            provenance=d.get("provenance", []), generated_by=d.get("generated_by", ""),
        )

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1),
                              encoding="utf-8")

    @classmethod
    def load(cls, path) -> "VideoState":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


OPTIONAL_EVENT_FIELDS = ("mentions", "chunks")
OPTIONAL_ENTITY_FIELDS = ("role", "looks")


def _drop_empty(d: Dict, keys) -> None:
    """Optional fields are left out while empty."""
    for k in keys:
        if not d.get(k):
            d.pop(k, None)


# ---------------------------------------------------------------------------
# Validation + deterministic repair (model output is never trusted as-is)
# ---------------------------------------------------------------------------


def repair(state: VideoState) -> List[str]:
    """Make `state` structurally valid in place; return what was changed.

    * scenes sorted and tiled: each scene starts where the previous ended, the
      first at 0 and the last at `duration` (gaps go to the earlier scene,
      overlaps cut the earlier scene at the later one's start); empty scenes
      dropped;
    * events clipped to their scene (V2) and dropped if they fall outside it;
    * dangling entity/event ids removed from roles, present, relations;
    * entity kinds normalized; wardrobe kept only on people.
    """
    notes: List[str] = []
    ent_ids = {e.id for e in state.entities}
    for e in state.entities:
        k = (e.kind or "").strip().lower()
        if k not in S.ENTITY_KINDS:
            notes.append(f"entity {e.id}: kind {e.kind!r} -> other")
            k = "other"
        e.kind = k
        if e.kind not in S.KINDS_WITH_WARDROBE and e.wardrobe:
            notes.append(f"entity {e.id}: dropped wardrobe on kind={e.kind}")
            e.wardrobe = []

    # -- tile scenes ---------------------------------------------------------
    scenes = sorted((s for s in state.scenes if s.end > s.start), key=lambda s: (s.start, s.end))
    if len(scenes) != len(state.scenes):
        notes.append(f"dropped {len(state.scenes) - len(scenes)} empty scenes")
    for i, s in enumerate(scenes):
        want_start = 0.0 if i == 0 else scenes[i - 1].end
        if abs(s.start - want_start) > 1e-6:
            prev = scenes[i - 1] if i > 0 else None
            if prev is not None and (s.start > want_start or s.start > prev.start):
                # gap: earlier scene absorbs it; overlap: earlier scene is cut
                # (models often give inclusive/exclusive end chunks inconsistently)
                notes.append(f"scene {prev.id}: end {prev.end:g} -> {s.start:g}")
                prev.end = s.start
            else:
                notes.append(f"scene {s.id}: start {s.start:g} -> {want_start:g}")
                s.start = want_start
    tiled = [s for s in scenes if s.end > s.start]
    if tiled and state.duration and abs(tiled[-1].end - state.duration) > 1e-6:
        notes.append(f"scene {tiled[-1].id}: end {tiled[-1].end:g} -> {state.duration:g}")
        tiled[-1].end = state.duration
    state.scenes = tiled
    scene_by_id = {s.id: s for s in state.scenes}
    chapter_ids = {c.id for c in state.chapters}
    for s in state.scenes:
        if s.chapter not in chapter_ids:
            notes.append(f"scene {s.id}: unknown chapter {s.chapter!r}")
        s.present = [x for x in dict.fromkeys(s.present) if x in ent_ids]
        if s.place and s.place not in ent_ids:
            s.place_text = s.place_text or s.place
            s.place = None
    state.chapters = [c for c in state.chapters if state.scenes_of(c.id)]

    # -- events ----------------------------------------------------------------
    kept = []
    for ev in state.events:
        sc = scene_by_id.get(ev.scene) or _scene_at(state, (ev.start + ev.end) / 2)
        if sc is None:
            notes.append(f"event {ev.id}: no scene, dropped")
            continue
        ev.scene = sc.id
        st, en = max(ev.start, sc.start), min(ev.end, sc.end)
        if en <= st:
            notes.append(f"event {ev.id}: outside scene {sc.id}, dropped")
            continue
        ev.start, ev.end = st, en
        ev.who = [x for x in dict.fromkeys(ev.who) if x in ent_ids]
        ev.with_ = [x for x in dict.fromkeys(ev.with_) if x in ent_ids]
        if ev.mentions:
            ev.mentions = [m for m in ev.mentions if m.get("id") in ent_ids]
        if ev.where and ev.where not in ent_ids:
            ev.where = None
        kept.append(ev)
    state.events = sorted(kept, key=lambda e: (e.start, e.end, e.id))
    ev_ids = {e.id for e in state.events}
    for ev in state.events:
        ev.because = [x for x in ev.because if x in ev_ids and x != ev.id]
    rels = []
    for r in state.relations:
        if r.src in ent_ids and r.dst in ent_ids:
            r.evidence = [x for x in r.evidence if x in ev_ids]
            rels.append(r)
        else:
            notes.append(f"relation {r.id}: dangling endpoint, dropped")
    state.relations = rels
    return notes


def _scene_at(state: VideoState, t: float) -> Optional[Scene]:
    for s in state.scenes:
        if s.start <= t < s.end:
            return s
    return state.scenes[-1] if state.scenes and t >= state.scenes[-1].end else None
