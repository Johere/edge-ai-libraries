# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""The query index of one memory (``okf/.okf_query_index.json``), with the lookups the
question-answering steps share."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

PEOPLE = ("person", "animal")
UNIT_FRAMES = 8           # frames per unit for a client's video embedding (dev repo okf_cosmos.NUM_FRAMES)


def mmss(t: float) -> str:
    t = int(round(t))
    h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class QIndex:
    """`.okf_query_index.json` of one bundle, with lookups."""

    def __init__(self, d: Dict):
        self.d = d
        self.vid = d["video_id"]
        self.duration = float(d["duration"])
        self.units = d["units"]
        self.uidx = {u["id"]: i for i, u in enumerate(self.units)}
        self.events = {e["id"]: e for e in d["events"]}
        self.ents = {e["id"]: e for e in d["entities"]}
        self.captions = d["captions"]
        self.ent_events: Dict[str, List[str]] = {}
        for e in d["events"]:
            ids = set(e["who"]) | set(e["with"]) | ({e["where"]} if e["where"] else set()) \
                | {m["id"] for m in e.get("mentions", [])}
            for x in ids:
                self.ent_events.setdefault(x, []).append(e["id"])
        self.unit_ents: List[set] = []
        self.unit_ents_with_where: List[set] = []
        for u in self.units:
            s = set()
            for ev in u["events"]:
                e = self.events.get(ev)
                if e:
                    s |= set(e["who"]) | set(e["with"]) | {m["id"] for m in e.get("mentions", [])}
            self.unit_ents.append(s)
            self.unit_ents_with_where.append(s | {self.events[ev]["where"] for ev in u["events"]
                                                  if ev in self.events and self.events[ev]["where"]})

    @classmethod
    def load(cls, path) -> "QIndex":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def name(self, eid: str) -> str:
        return (self.ents.get(eid) or {}).get("name", eid)

    def units_in(self, a: float, b: float) -> List[int]:
        return [i for i, u in enumerate(self.units) if u["span"][0] < b and u["span"][1] > a]

    def captions_in(self, a: float, b: float) -> List[Dict]:
        return [c for c in self.captions if c["span"][0] < b and c["span"][1] > a]

    def events_in(self, a: float, b: float) -> List[Dict]:
        return sorted((e for e in self.events.values() if e["span"][0] < b and e["span"][1] > a),
                      key=lambda e: (e["span"][0], e["span"][1]))

    # ----------------------------------------------------------------- text views
    def roster(self, max_entities: int = 80) -> Tuple[str, List[str]]:
        es = [e for e in self.ents.values() if e.get("events")]
        es.sort(key=lambda e: (e["kind"] not in PEOPLE, -e["events"]))
        es = sorted(es[:max_entities], key=lambda e: (e.get("first_seen") or 0))
        return "\n".join(self.roster_line(e["id"]) for e in es), [e["id"] for e in es]

    def roster_line(self, eid: str) -> str:
        """What the contract parser is shown about one entity."""
        e = self.ents[eid]
        app = (e.get("appearance") or "")[:90]
        ph = "; ".join(e.get("phrases", [])[:3])[:120]
        return (f"{e['id']} | {e['name']} | {e['kind']}{', ' + e['role'] if e.get('role') else ''} | "
                f"{app} | {ph} | {mmss(e.get('first_seen') or 0)} | {len(e.get('occurrences', []))}")

    def map_text(self, max_chars: int = 6000) -> str:
        """Overview + scene timeline + cast: the resident, cacheable part of every prompt."""
        out = [f"Overview: {self.d.get('overview', '').strip()}", "", "Timeline (scenes):"]
        for s in self.d["scenes"]:
            pres = ", ".join(self.name(x) for x in s.get("present", [])[:6])
            out.append(f"- {mmss(s['span'][0])}-{mmss(s['span'][1])} {s['title']}"
                       + (f" @ {self.name(s['place'])}" if s.get("place") else "")
                       + (f" [{pres}]" if pres else ""))
        cast = ["", "Cast:"]
        es = sorted((e for e in self.ents.values() if e.get("events") and e["kind"] in PEOPLE),
                    key=lambda e: -e["events"])[:30]
        for e in sorted(es, key=lambda e: e.get("first_seen") or 0):
            keys = "; ".join(x for x in (e.get("role"), (e.get("appearance") or "")[:80],
                                         "'" + "', '".join(e.get("phrases", [])[:2]) + "'" if e.get("phrases") else "")
                             if x)
            cast.append(f"- {e['name']} ({keys}); first seen {mmss(e.get('first_seen') or 0)}, "
                        f"{len(e.get('occurrences', []))} appearances")
        text = "\n".join(out)
        budget = max_chars - len("\n".join(cast))
        if len(text) > budget:
            text = text[:max(0, budget - 20)].rsplit("\n", 1)[0] + "\n- ..."
        return text + "\n".join(cast)


_CLOCK = re.compile(r"\b\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)(?![a-z])", re.I)       # in-game / wall clock
_TS = r"(\d{1,3}:\d{2}(?::\d{2})?)"
_RANGE = re.compile(_TS + r"\s*(?:-|–|—|to|and|~|until)\s*" + _TS, re.I)
_POINT = re.compile(r"(?<![\d:])" + _TS + r"(?![\d:])")


def _sec(ts: str) -> float:
    return float(sum(int(x) * m for x, m in zip(ts.split(":")[::-1], (1, 60, 3600))))


def parse_times(stem: str, duration: float, pad: float = 5.0, point_pad: float = 15.0) -> List[Tuple[float, float]]:
    text = _CLOCK.sub(" ", stem or "")
    out, used = [], []
    for m in _RANGE.finditer(text):
        a, b = sorted((_sec(m.group(1)), _sec(m.group(2))))
        out.append((a - pad, b + pad))
        used.append(m.span())
    for m in _POINT.finditer(text):
        if any(s <= m.start() < e for s, e in used):
            continue
        t = _sec(m.group(1))
        out.append((t - point_pad, t + point_pad))
    return [(max(0.0, a), min(duration, b)) for a, b in out if a < duration]


def split_stem(question_text: str) -> str:
    return question_text.split("\nOptions:", 1)[0] if "\nOptions:" in question_text else question_text



def unit_text(q: QIndex, i: int, max_chars: int = 480, source: str = "events") -> str:
    """Text of a 20 s unit: its memory events (source=events, falling back to the caption), or the raw
    60 s caption it lies in (source=captions: the no-memory control, nothing from the OKF bundle)."""
    u = q.units[i]
    evs = [q.events[x] for x in u["events"] if x in q.events] if source == "events" else []
    if evs:
        evs.sort(key=lambda e: e["span"][1] - e["span"][0])        # the most local events first
        t = " ".join(e["text"] for e in evs)
    else:
        caps = q.captions_in(*u["span"])
        t = caps[0]["text"] if caps else ""
    return t[:max_chars]


def span_times(spans: Sequence[Sequence[float]], n: int = UNIT_FRAMES) -> List[float]:
    """Midpoints of n equal slices of the spans laid end to end (same rule as
    run_mcqa's --okf-span-frames)."""
    segs = [(float(a), float(b)) for a, b in spans if b >= a]
    if not segs:
        return []
    total = sum(b - a for a, b in segs)
    if total <= 0:
        return [segs[0][0]] * n
    out = []
    for j in range(n):
        u = (j + 0.5) / n * total
        for a, b in segs:
            if u <= b - a:
                out.append(a + u)
                break
            u -= b - a
    return out
