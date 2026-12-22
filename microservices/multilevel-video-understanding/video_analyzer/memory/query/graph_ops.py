# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# The symbolic parts of the dev repo's okf_query_exec.execute, as typed operators; see dev-docs/porting-map.md.
"""Typed graph operators evaluated on the memory only (no embeddings, no model calls).

Each operator returns the units it selects. Clients combine them with their own
similarity scores (the reference fusion is in examples/memory_mcqa_client.py)::

    time_window  {windows: [[start, end], ...]}          units overlapping the windows
    entity       {entity_id, include_where}              units whose events involve the entity
    ocr          {needles: [...]}                        units of events whose on-screen text matches
    occurrence   {entity_id, k}                          the k-th appearance stretch of an entity
                                                         (k: 0 first, -1 last, n-1 the n-th)
    stretch      {anchor_units: [...], k, gap_s}          the k-th stretch of the anchor units (time-ordered,
                                                         merged when <= gap_s apart)
    order        {anchor_unit, relation, window_s}        units within window_s before / after the anchor unit
                                                         (the anchor included)
    intersect    {ops: [<op>, ...]}                       units selected by every listed operator
"""

import re
from typing import Any, Dict, List, Optional, Sequence

from video_analyzer.memory.query.qindex import QIndex

OP_TYPES = ("time_window", "entity", "ocr", "occurrence", "stretch", "order", "intersect")
# default weight per operator kind when units are scored: the graph part of the validated fusion
# (examples/memory_mcqa_client.py adds embedding similarity on top)
OP_WEIGHTS = {"time_window": 10.0, "entity": 0.3, "ocr": 1.0, "occurrence": 2.0, "stretch": 2.0, "order": 0.5,
              "intersect": 0.3}
RESIDENT_MEMORY_CHARS = 6000      # the memory map every answer prompt carries (overview, timeline, cast)


class OpError(ValueError):
    pass


def _uids(q: QIndex, idx: Sequence[int]) -> List[str]:
    return [q.units[i]["id"] for i in sorted(set(idx))]


def _unit_index(q: QIndex, uid: str) -> int:
    if uid not in q.uidx:
        raise OpError(f"unknown unit {uid!r}")
    return q.uidx[uid]


def ocr_match(q: QIndex, needles: List[str]) -> List[str]:
    """Event ids whose on-screen text contains a needle (or is contained in one)."""
    hits = []
    needles = [n.lower().strip() for n in needles if len(n.strip()) >= 3]
    for t in q.d.get("text", []):
        s = t["text"].lower()
        if any(n in s or (len(s) >= 3 and s in n) for n in needles):
            hits += t["events"]
    return list(dict.fromkeys(hits))


def stretches(idx: Sequence[int], q: QIndex, gap: float = 60.0) -> List[List[int]]:
    out: List[List[int]] = []
    for i in sorted(idx, key=lambda i: q.units[i]["span"][0]):
        if out and q.units[i]["span"][0] - q.units[out[-1][-1]]["span"][1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def evaluate(q: QIndex, op: Dict[str, Any]) -> Dict[str, Any]:
    """-> {"units": [unit ids], ...details}."""
    kind = op.get("op")
    if kind == "time_window":
        idx = [i for a, b in op.get("windows", []) for i in q.units_in(float(a), float(b))]
        return {"units": _uids(q, idx)}
    if kind == "entity":
        eid = op.get("entity_id")
        sets = q.unit_ents_with_where if op.get("include_where", True) else q.unit_ents
        return {"units": _uids(q, [i for i, s in enumerate(sets) if eid in s]), "known": eid in q.ents}
    if kind == "ocr":
        events = ocr_match(q, list(op.get("needles", [])))
        idx = [i for ev in events for i in q.units_in(*q.events[ev]["span"])]
        return {"units": _uids(q, idx), "events": events}
    if kind == "occurrence":
        occ = (q.ents.get(op.get("entity_id")) or {}).get("occurrences", [])
        parts = [q.units_in(*o["span"]) for o in occ]
        return _pick(q, parts, int(op.get("k", 0)))
    if kind == "stretch":
        idx = [_unit_index(q, u) for u in op.get("anchor_units", [])]
        return _pick(q, stretches(idx, q, float(op.get("gap_s", 60.0))), int(op.get("k", 0)))
    if kind == "order":
        a = _unit_index(q, op["anchor_unit"])
        sp = q.units[a]["span"]
        w = float(op.get("window_s", 180.0))
        if op.get("relation") not in ("before", "after"):
            raise OpError("order.relation must be before | after")
        lo, hi = (sp[1], sp[1] + w) if op["relation"] == "after" else (sp[0] - w, sp[0])
        return {"units": _uids(q, q.units_in(lo, hi) + [a]), "window": [lo, hi]}
    if kind == "intersect":
        parts = [set(evaluate(q, sub)["units"]) for sub in op.get("ops", [])]
        common = set.intersection(*parts) if parts else set()
        return {"units": [u["id"] for u in q.units if u["id"] in common]}
    raise OpError(f"unknown op {kind!r}; one of {OP_TYPES}")


def score_units(ops: List[Dict[str, Any]], results: Dict[str, Dict[str, Any]],
                weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Unit -> sum of the weights of the operators that select it (units no operator selects are
    left out: score 0). An operator's own ``weight`` wins over the per-kind weight."""
    w = {**OP_WEIGHTS, **(weights or {})}
    scores: Dict[str, float] = {}
    for i, op in enumerate(ops):
        weight = float(op.get("weight", w.get(op.get("op"), 0.0)))
        for u in results[str(op.get("id", i))]["units"]:
            scores[u] = scores.get(u, 0.0) + weight
    return {u: round(s, 4) for u, s in scores.items() if s}


def _pick(q: QIndex, parts: List[List[int]], k: int) -> Dict[str, Any]:
    if parts and -len(parts) <= k < len(parts):
        return {"units": _uids(q, parts[k]), "count": len(parts)}
    return {"units": [], "count": len(parts)}


def suggested_ops(q: QIndex, contract: Optional[Dict], times, stem: str, options: List[str],
                  include_where: bool = True) -> List[Dict[str, Any]]:
    """The operators that follow from the contract alone (no similarity scores needed): explicit
    time windows, one entity operator per anchored entity, and the on-screen text match (quoted
    words of the stem, text anchors, and the options when the question asks for text)."""
    c = contract or {}
    ops: List[Dict[str, Any]] = []
    if times:
        ops.append({"id": "time", "op": "time_window", "windows": [list(t) for t in times]})
    for a in c.get("anchors", []):
        eid = a.get("entity")
        if eid in q.ents and not any(o.get("entity_id") == eid for o in ops):
            ops.append({"id": f"entity:{eid}", "op": "entity", "entity_id": eid, "include_where": include_where})
    quoted = re.findall(r"[\"“']([^\"”']{3,})[\"”']", stem)
    needles = quoted + [a["desc"] for a in c.get("anchors", []) if a.get("type") == "text"]
    if c.get("target") == "text":
        needles += options
    if needles:
        ops.append({"id": "ocr", "op": "ocr", "needles": needles})
    return ops
