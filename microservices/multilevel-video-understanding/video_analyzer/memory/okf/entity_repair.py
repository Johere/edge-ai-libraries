# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Phase 3: repair entities from frames.

Judging "same person?" from caption words alone leaves people split into clothing-named
entities. Here code decides what to look at and every model call is one guided-JSON look:

  1. wardrobe fold (code, wardrobe.py): one outfit per real change
  2. candidate clusters (code): people/animals that may be one individual --
     descriptive / unnamed entities, similar caption mentions, never in the
     same event (sharing an event = two individuals, never merged)
  3. identity look per cluster: frames of each entity at moments where the
     caption describes it (the `as` mention locates it in the frame); the model
     returns same-individual pairs, stable traits, role and a name only if it
     is written on screen. Code merges high-confidence pairs.
     Main entities outside any cluster get the same look in small batches
     (referring keys: traits / role / on-screen name).
  4. outfit looks at wardrobe boundaries the code could not decide
Every look is recorded in `state.provenance` (op look-identity / look-outfit,
frame times, answer, applied edits) and on the entity (`looks`).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from video_analyzer.memory.okf import schema as S
from video_analyzer.memory.okf import wardrobe as W
from video_analyzer.memory.okf.captions import mmss
from video_analyzer.memory.okf.state import Entity, Event, Outfit, VideoState, repair
from video_analyzer.memory.okf.frames import decode_at, image_part, merge_into
from video_analyzer.prompts import prompt_video_memory as P

log = logging.getLogger(__name__)

PEOPLE = ("person", "animal")
LABELS = "ABCDEFGH"
_WORD = re.compile(r"[a-z]{4,}")
_STOP = {"with", "wearing", "dressed", "shirt", "jacket", "pants", "their", "while", "from", "into",
         "that", "this", "they", "them", "there", "person", "people", "video", "camera", "frame"}


@dataclass
class RepairConfig:
    max_identity_calls: int = 20      # identity looks per video (clusters + key batches)
    max_cluster: int = 5              # entities per identity look
    moments_per_entity: int = 4       # moments sampled per entity, 2 frames each
    key_batch: int = 4                # main entities per key look
    key_min_events: int = 3           # entities with >= N events get referring keys
    max_outfit_looks: int = 8
    pair_min_score: float = 0.25      # candidate pair threshold (see _pair_score)
    width: int = 448
    rename: bool = True               # rename clothing-named people to stable traits


# ---------------------------------------------------------------------------
# indexes over the state
# ---------------------------------------------------------------------------

class People:
    """Per person/animal: its events, caption mentions, scenes; and co-presence."""

    def __init__(self, state: VideoState):
        self.state = state
        self.ents = {e.id: e for e in state.entities if e.kind in PEOPLE}
        self.events: Dict[str, List[Event]] = defaultdict(list)
        self.mentions: Dict[str, List[Tuple[Event, str]]] = defaultdict(list)
        self.together: set = set()
        for ev in state.events:
            ids = [x for x in dict.fromkeys(ev.who + ev.with_) if x in self.ents]
            for x in ids:
                self.events[x].append(ev)
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    self.together.add(frozenset((a, b)))
            for m in ev.mentions:
                if m.get("id") in self.ents and m.get("as"):
                    self.mentions[m["id"]].append((ev, m["as"]))

    def words(self, eid: str) -> set:
        e = self.ents[eid]
        text = " ".join([e.appearance, e.identity] + [d.text for d in e.descriptors]
                        + [a for _, a in self.mentions[eid]])
        return {w for w in _WORD.findall(text.lower()) if w not in _STOP}

    def span(self, eid: str) -> Tuple[float, float]:
        evs = self.events[eid]
        return (min(e.start for e in evs), max(e.end for e in evs)) if evs else (0.0, 0.0)


_MALE = re.compile(r"\b(man|men|male|boy|guy|gentleman|he|his|him|father|husband|son|brother)\b", re.I)
_FEMALE = re.compile(r"\b(woman|women|female|girl|lady|she|her|mother|wife|daughter|sister)\b", re.I)


def _sex(e: Entity) -> str:
    text = " ".join((e.name, e.id.replace("-", " "), e.appearance))
    m, f = bool(_MALE.search(text)), bool(_FEMALE.search(text))
    return "m" if m and not f else "f" if f and not m else ""


def _generic(e: Entity) -> bool:
    return not e.name_source or S.is_descriptive_slug(e.id, e.kind)


def _pair_score(pp: People, a: str, b: str) -> float:
    """0..1: how likely two entities are one individual worth a look. 0 when they share
    an event or both carry a shown name."""
    ea, eb = pp.ents[a], pp.ents[b]
    if frozenset((a, b)) in pp.together or ea.kind != eb.kind:
        return 0.0
    if ea.name_source and eb.name_source and ea.name.lower() != eb.name.lower():
        return 0.0
    if {_sex(ea), _sex(eb)} == {"m", "f"}:
        return 0.0
    wa, wb = pp.words(a), pp.words(b)
    jac = len(wa & wb) / max(1, len(wa | wb))
    (sa, ta), (sb, tb) = pp.span(a), pp.span(b)
    overlap = max(0.0, min(ta, tb) - max(sa, sb)) / max(1.0, min(ta - sa, tb - sb))
    generic = (_generic(ea) + _generic(eb)) / 2
    # split identities rarely overlap in time (one outfit per stretch) and are descriptive
    return 0.5 * jac + 0.3 * generic + 0.2 * (1 - min(1.0, overlap))


def candidate_clusters(pp: People, cfg: RepairConfig) -> List[List[str]]:
    """Disjoint clusters (<= max_cluster) around hubs, hubs taken by event count."""
    ids = [x for x in pp.ents if pp.events[x]]
    ids.sort(key=lambda x: -len(pp.events[x]))
    pairs = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            s = _pair_score(pp, a, b)
            if s >= cfg.pair_min_score:
                pairs[frozenset((a, b))] = s
    used, clusters = set(), []
    for hub in ids:
        if hub in used:
            continue
        cand = sorted(((s, next(iter(p - {hub}))) for p, s in pairs.items() if hub in p),
                      reverse=True)
        members = [hub]
        for s, x in cand:
            if x in used or x in members:
                continue
            if any(frozenset((x, m)) in pp.together for m in members):
                continue
            members.append(x)
            if len(members) >= cfg.max_cluster:
                break
        if len(members) > 1 and any(_generic(pp.ents[m]) for m in members):
            clusters.append(members)
            used.update(members)
    return clusters


def key_batches(pp: People, clusters: List[List[str]], cfg: RepairConfig) -> List[List[str]]:
    """Main entities outside clusters, in small batches for traits / role / shown name."""
    done = {x for c in clusters for x in c}
    main = [x for x in sorted(pp.ents, key=lambda x: -len(pp.events[x]))
            if x not in done and len(pp.events[x]) >= cfg.key_min_events]
    return [main[i:i + cfg.key_batch] for i in range(0, len(main), cfg.key_batch)]


def moments(pp: People, eid: str, k: int) -> List[Tuple[float, str]]:
    """k (time, description) pairs spread over the entity's events, preferring events
    where the caption describes it and few other people are involved."""
    evs = pp.events[eid]
    if not evs:
        return []
    desc = {id(ev): a for ev, a in pp.mentions[eid]}
    others = lambda ev: len([x for x in ev.who + ev.with_ if x in pp.ents and x != eid])  # noqa: E731
    evs = sorted(evs, key=lambda ev: ev.start)
    n = len(evs)
    bins = [evs[i * n // k:(i + 1) * n // k] for i in range(min(k, n))]
    out = []
    for b in bins:
        if not b:
            continue
        ev = min(b, key=lambda ev: (id(ev) not in desc, others(ev), ev.end - ev.start))
        text = desc.get(id(ev)) or pp.ents[eid].appearance or pp.ents[eid].name
        out.append(((ev.start + ev.end) / 2, f"{text} ({ev.text[:90]})"))
    return out


# ---------------------------------------------------------------------------
# looks
# ---------------------------------------------------------------------------

async def _identity_look(client, video_path: str, pp: People, ids: List[str], cfg: RepairConfig,
                         duration: float, label: str) -> Optional[Dict]:
    labels = {LABELS[i]: x for i, x in enumerate(ids)}
    plan = []                               # (label, t, desc)
    for lab, eid in labels.items():
        for t, d in moments(pp, eid, cfg.moments_per_entity):
            for dt in (-4.0, 4.0):          # two frames per moment: the person may be off screen in one
                plan.append((lab, min(max(0.0, t + dt), max(0.0, duration - 0.5)), d))
    frames = await asyncio.to_thread(decode_at, video_path, [t for _, t, _ in plan])
    got = dict(frames)
    if not got:
        return None
    ent_lines = []
    for lab, eid in labels.items():
        e = pp.ents[eid]
        ent_lines.append(f"{lab}: \"{e.name}\" ({e.kind}; {e.identity[:120]}; appearance: {e.appearance[:120]}; "
                         f"{len(pp.events[eid])} events {mmss(pp.span(eid)[0])}-{mmss(pp.span(eid)[1])})")
    content: List[Dict] = [{"type": "text", "text": P.IDENTITY_USER.format(entities="\n".join(ent_lines))}]
    used = []
    for lab, t, d in plan:
        if t in got:
            content.append({"type": "text", "text": f"{lab} @ {mmss(t)}: {d}"})
            content.append(image_part(got[t], cfg.width))
            used.append((lab, round(t, 1)))
    out = await client.json([{"role": "system", "content": P.IDENTITY_SYSTEM},
                             {"role": "user", "content": content}],
                            P.identity_schema(list(labels)), max_tokens=2048, label=label)
    return {"labels": labels, "frames": used, "answer": out}


def _keep_of(pp: People, ids: List[str]) -> str:
    """Survivor of a merge: a shown name first, then a non-descriptive id, then most events."""
    return max(ids, key=lambda x: (bool(pp.ents[x].name_source), not S.is_descriptive_slug(x, pp.ents[x].kind),
                                   len(pp.events[x])))


def apply_identity(state: VideoState, pp: People, res: Dict, step: int, rename: bool = True) -> Dict:
    """Keys on every entity of the look; merges for high-confidence pairs that never
    share an event. Returns {"merged": [[keep, drop]], "keys": n}."""
    labels, ans = res["labels"], res["answer"] or {}
    stats = {"merged": [], "keys": 0, "inconsistent": []}
    by_lab = {x.get("label"): x for x in ans.get("entities", [])}
    for lab, eid in labels.items():
        e, x = state.entity(eid), by_lab.get(lab)
        if e is None or not x:
            continue
        traits = S.split_attire(x.get("traits", ""))[0].strip()
        if traits and len(_WORD.findall(e.appearance.lower())) < 4:
            e.appearance = traits
        if x.get("role") and not e.role:
            e.role = x["role"].strip()
        name, ev = x.get("visible_name", "").strip(), x.get("name_evidence", "").strip()
        if name and not e.name_source and "on-screen" in ev.lower() and len(name) <= 60:
            if e.name and e.name != name:
                e.aliases = list(dict.fromkeys(e.aliases + [e.name]))
            e.name, e.name_source = name, ev
        if rename and traits and not e.name_source and (S.has_attire(e.name) or S.is_descriptive_slug(e.id, e.kind)):
            # "Woman in black" stops being true at her first change of clothes: name her by what stays
            new = traits.rstrip(".")
            new = new[0].upper() + new[1:] if new else new
            new = (new[:60].rsplit(",", 1)[0] if len(new) > 60 else new) + (f" ({e.role})" if e.role else "")
            if new and new != e.name:
                e.aliases = list(dict.fromkeys(e.aliases + [e.name]))
                e.name = new
        if x.get("consistent") is False:
            stats["inconsistent"].append(eid)
        e.looks.append({"op": "look-identity", "step": step,
                        "frames": [t for l, t in res["frames"] if l == lab],
                        "note": "; ".join(v for v in (traits, e.role, name and f"name {name}") if v)})
        stats["keys"] += 1
    # union-find over high-confidence pairs; never across a shared event
    parent = {x: x for x in labels.values()}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for p in ans.get("same", []):
        a, b = labels.get(p.get("a")), labels.get(p.get("b"))
        if not a or not b or a == b or p.get("confidence") != "high":
            continue
        ra, rb = find(a), find(b)
        group = [x for x in labels.values() if find(x) in (ra, rb)]
        if any(frozenset((u, v)) in pp.together for u in group for v in group if u != v):
            continue
        parent[rb] = ra
    groups = defaultdict(list)
    for x in labels.values():
        groups[find(x)].append(x)
    for g in groups.values():
        if len(g) < 2:
            continue
        keep = _keep_of(pp, g)
        for d in g:
            if d == keep or state.entity(d) is None:
                continue
            merge_into(state, state.entity(keep), state.entity(d))
            stats["merged"].append([keep, d])
    state.provenance.append({"op": "look-identity", "by": "code", "step": step,
                             "args": {"entities": labels, "frames": res["frames"],
                                      "answer": ans, "merged": stats["merged"]}})
    return stats


async def _outfit_look(client, video_path: str, e: Entity, a: Outfit, b: Outfit, cfg: RepairConfig,
                       label: str) -> Optional[Dict]:
    times = [max(a.start, a.end - 50), max(a.start, a.end - 10), b.start + 10, min(b.end, b.start + 50)]
    frames = await asyncio.to_thread(decode_at, video_path, times)
    if len(frames) < 2:
        return None
    content: List[Dict] = [{"type": "text", "text":
                            f"Person: \"{e.name}\" ({e.appearance}). Time point: {mmss(b.start)}.\n"
                            f"Caption outfit before: {a.text}\nCaption outfit after: {b.text}"}]
    for t, im in frames:
        content.append({"type": "text", "text": f"{'BEFORE' if t < b.start else 'AFTER'} @ {mmss(t)}"})
        content.append(image_part(im, cfg.width))
    out = await client.json([{"role": "system", "content": P.OUTFIT_SYSTEM},
                             {"role": "user", "content": content}], P.OUTFIT_SCHEMA,
                            max_tokens=512, label=label)
    return {"frames": [round(t, 1) for t, _ in frames], "answer": out}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

async def run_repair(client, state: VideoState, video_path: Optional[str], cfg: RepairConfig = None,
                     multimodal: bool = True) -> Dict:
    cfg = cfg or RepairConfig()
    stats: Dict = {"wardrobe_before": sum(len(e.wardrobe) for e in state.entities)}
    folded = W.fold_state(state)
    for eid, st in folded.items():
        state.provenance.append({"op": "wardrobe-fold", "by": "code", "step": 0,
                                 "args": {"entity": eid, "before": st["before"], "after": st["after"]}})
    stats["wardrobe_folded"] = sum(len(e.wardrobe) for e in state.entities)
    stats.update({"merged": [], "keys": 0, "inconsistent": [], "looks": 0, "look_errors": 0})
    pp = People(state)
    clusters = candidate_clusters(pp, cfg)
    batches = key_batches(pp, clusters, cfg)
    stats.update({"clusters": [list(c) for c in clusters], "key_batches": len(batches)})
    if not multimodal or not video_path:
        stats["skipped"] = "no video / multimodal off"
        return stats

    jobs = ([("cluster", c) for c in clusters] + [("keys", b) for b in batches])[:cfg.max_identity_calls]

    async def one(i, kind, ids):
        try:
            return await _identity_look(client, video_path, pp, ids, cfg, state.duration,
                                        f"Phase 3 identity {kind} {i + 1}/{len(jobs)} ({', '.join(ids)})")
        except Exception as e:  # noqa: BLE001 - one look must not kill the video
            log.warning("identity look %s failed: %s", ids, e)
            return None
    results = await asyncio.gather(*(one(i, k, ids) for i, (k, ids) in enumerate(jobs)))
    for step, res in enumerate(results, 1):     # clusters are disjoint: apply in order
        if res is None:
            stats["look_errors"] += 1
            continue
        stats["looks"] += 1
        st = apply_identity(state, pp, res, step, rename=cfg.rename)
        stats["merged"] += st["merged"]
        stats["keys"] += st["keys"]
        stats["inconsistent"] += st["inconsistent"]
    repair(state)

    # merges concatenate wardrobes: fold again, then look at the boundaries code cannot decide
    unc = []
    for e in state.entities:
        if e.kind in S.KINDS_WITH_WARDROBE and e.wardrobe:
            for u in W.fold_entity(e)["uncertain"]:
                unc.append((e, u["t"]))
    unc.sort(key=lambda x: -len(pp.events.get(x[0].id, [])))
    stats["outfit_uncertain"] = len(unc)
    checks = []
    for e, t in unc[:cfg.max_outfit_looks]:
        i = next((k for k, o in enumerate(e.wardrobe) if abs(o.start - t) < 1e-6), None)
        if i:
            checks.append((e, e.wardrobe[i - 1], e.wardrobe[i]))
    outs = await asyncio.gather(*(_outfit_look(client, video_path, e, a, b, cfg,
                                               f"Phase 3 outfit {e.id} @{mmss(b.start)}")
                                  for e, a, b in checks), return_exceptions=True)
    stats["outfit_merged"] = 0
    for (e, a, b), res in zip(checks, outs):
        if isinstance(res, Exception) or res is None:
            stats["look_errors"] += 1
            continue
        stats["looks"] += 1
        ans = res["answer"] or {}
        if ans.get("same_outfit"):
            a.end = max(a.end, b.end)
            e.wardrobe = [o for o in e.wardrobe if o is not b]
            stats["outfit_merged"] += 1
        else:
            a.text = ans.get("outfit_before") or a.text
            b.text = ans.get("outfit_after") or b.text
        e.looks.append({"op": "look-outfit", "frames": res["frames"],
                        "note": f"{'same' if ans.get('same_outfit') else 'changed'} outfit at {mmss(b.start)}"})
        state.provenance.append({"op": "look-outfit", "by": "code", "step": 0,
                                 "args": {"entity": e.id, "t": b.start, "frames": res["frames"], "answer": ans}})
    stats["wardrobe_after"] = sum(len(e.wardrobe) for e in state.entities)
    stats["people_after"] = sum(e.kind in PEOPLE for e in state.entities)
    stats["descriptive_people_after"] = sum(e.kind in PEOPLE and S.is_descriptive_slug(e.id, e.kind)
                                            for e in state.entities)
    return stats
