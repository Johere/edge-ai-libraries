# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Wardrobe folding: one outfit per real change, not one per caption.

Captions re-describe the same clothes every minute in new words ("black leather
jacket over a dark shirt" / "... and dark pants" / "... and glasses"); keeping each
wording as its own wardrobe interval gave (videos_8Pfa8kPjUio: 14 intervals
for one unchanged outfit). Here every interval is parsed into garments by body
slot (outer / top / bottom / ...) with colour families, and adjacent intervals
are merged when no slot conflicts. A slot described by only one side is a
partial description, not a change.

Verdict per adjacent pair:
  same       merge
  uncertain  same slot and colour, different garment ("brown jacket" vs "brown
             sweater"): kept apart, listed for a Phase 3 look at the boundary
  change     a shared slot with a different garment and colour
Stable traits mixed into the descriptions ("man with gray hair and glasses,
wearing ...") are split off and returned for `appearance`.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Tuple

from video_analyzer.memory.okf import schema as S
from video_analyzer.memory.okf.state import Entity, Outfit

# garment word -> (slot, family); families merge paraphrases ("t-shirt" == "shirt")
_GARMENTS = {}
for _slot, _fams in {
    "outer": {"jacket": "jacket coat blazer overcoat raincoat parka windbreaker",
              "sweater": "sweater sweatshirt hoodie cardigan jumper pullover",
              "suit": "suit tuxedo", "vest": "vest waistcoat", "robe": "robe gown kimono",
              "apron": "apron", "uniform": "uniform jumpsuit overalls costume"},
    "top": {"shirt": "shirt t-shirt tshirt tee top blouse polo tank"},
    "dress": {"dress": "dress sari"},
    "bottom": {"pants": "pants trousers jeans slacks leggings", "shorts": "shorts", "skirt": "skirt"},
    "head": {"hat": "hat cap beanie helmet bonnet turban headscarf", "scarf": "scarf"},
    "neck": {"tie": "tie necktie bowtie"},
    "feet": {"shoes": "shoes sneakers boots sandals heels"},
    "hands": {"gloves": "gloves"},
}.items():
    for _fam, _words in _fams.items():
        for _w in _words.split():
            _GARMENTS[_w] = (_slot, _fam)

_COLOR_FAMILY = {}
for _fam, _words in {
    "dark": "black dark navy charcoal ebony", "light": "white cream ivory light off-white",
    "gray": "gray grey silver", "red": "red maroon burgundy crimson scarlet",
    "blue": "blue denim teal turquoise", "green": "green olive khaki", "yellow": "yellow gold golden mustard",
    "orange": "orange", "purple": "purple violet lavender lilac", "pink": "pink magenta",
    "brown": "brown tan beige camel", "patterned": "striped plaid checkered floral patterned polka",
}.items():
    for _w in _words.split():
        _COLOR_FAMILY[_w] = _fam
# "dark gray" is both; "navy" reads as dark and blue
_COLOR_FAMILY_EXTRA = {"navy": {"blue"}, "charcoal": {"gray"}, "khaki": {"brown"}, "beige": {"light"}}

_TOKEN = re.compile(r"[a-z]+(?:-[a-z]+)?")
_STOP_SPAN = {"and", "with", "over", "under", "plus", "while", "holding", "carrying"}


def parse_outfit(text: str) -> Dict[str, List[Tuple[str, frozenset]]]:
    """slot -> [(garment family, colour families)]; colours are the words just before
    a garment noun, back to the previous garment / 'and' / punctuation."""
    out: Dict[str, List[Tuple[str, frozenset]]] = {}
    for clause in re.split(r"[,;.()]", (text or "").lower()):
        toks = _TOKEN.findall(clause)
        start = 0
        for i, t in enumerate(toks):
            g = _GARMENTS.get(t) or _GARMENTS.get(t.rstrip("s"))
            if t in _STOP_SPAN:
                start = i + 1
                continue
            if not g:
                continue
            if t == "top" and i + 1 < len(toks) and toks[i + 1] in ("hat",):
                continue
            colors = set()
            for w in toks[max(start, i - 4):i]:
                for part in w.split("-"):
                    if part in _COLOR_FAMILY:
                        colors.add(_COLOR_FAMILY[part])
                        colors |= _COLOR_FAMILY_EXTRA.get(part, set())
            out.setdefault(g[0], []).append((g[1], frozenset(colors)))
            start = i + 1
    return out


def _color_ok(a: frozenset, b: frozenset) -> bool:
    return not a or not b or bool(a & b)


def compare(a: Dict, b: Dict) -> str:
    """same | uncertain | change for two parsed outfits (see module doc)."""
    verdict = "same"
    for slot in set(a) & set(b):
        fa, fb = {f for f, _ in a[slot]}, {f for f, _ in b[slot]}
        shared = fa & fb
        if shared:
            ca = frozenset().union(*[c for f, c in a[slot] if f in shared])
            cb = frozenset().union(*[c for f, c in b[slot] if f in shared])
            if not _color_ok(ca, cb):
                return "change"
            continue
        ca = frozenset().union(*[c for _, c in a[slot]])
        cb = frozenset().union(*[c for _, c in b[slot]])
        if ca and cb and not (ca & cb):
            return "change"
        verdict = "uncertain"
    return verdict


def _attire_text(text: str) -> str:
    """'man with gray hair, wearing a black jacket' -> 'black jacket'."""
    stable, attire = S.split_attire(text)
    s = (attire or text).strip(" .")
    s = re.sub(r"^(?:and\s+)?(?:is\s+)?(?:dressed\s+(?:casually\s+)?in|wearing|wears|in|clad\s+in|dressed)\s+", "", s, flags=re.I)
    s = re.sub(r"^(?:an?|the)\s+", "", s, flags=re.I)
    return s.strip(" .")


def _stable_text(text: str) -> str:
    stable, attire = S.split_attire(text)
    return stable.strip(" .") if attire else ""


def fold(outfits: List[Outfit]) -> Tuple[List[Outfit], List[Dict], List[str]]:
    """Merge adjacent compatible intervals.

    Returns (folded outfits, uncertain boundaries [{t, before, after}], stable-trait
    phrases found in the wardrobe text). Folded text is the most detailed wording
    in the group (most garments), attire only."""
    items = sorted(outfits, key=lambda o: (o.start, o.end))
    if not items:
        return [], [], []
    stable = [s for s in (_stable_text(o.text) for o in items) if s]
    groups: List[List[Outfit]] = [[items[0]]]
    parsed = [parse_outfit(items[0].text)]
    uncertain: List[Dict] = []
    for o in items[1:]:
        p = parse_outfit(o.text)
        v = compare(parsed[-1], p)
        if v == "same":
            groups[-1].append(o)
            for slot, xs in p.items():          # group signature = union of its descriptions
                parsed[-1].setdefault(slot, [])
                parsed[-1][slot] = parsed[-1][slot] + [x for x in xs if x not in parsed[-1][slot]]
        else:
            if v == "uncertain":
                uncertain.append({"t": o.start, "before": _attire_text(groups[-1][-1].text),
                                  "after": _attire_text(o.text)})
            groups.append([o])
            parsed.append(p)
    folded = []
    for g in groups:
        best = max(g, key=lambda o: (sum(len(v) for v in parse_outfit(o.text).values()), len(o.text)))
        folded.append(Outfit(start=min(o.start for o in g), end=max(o.end for o in g),
                             text=_attire_text(best.text) or best.text))
    return folded, uncertain, stable


def fold_entity(e: Entity) -> Dict:
    """Fold one person's wardrobe in place; fill a missing / stub appearance from the
    stable traits found in the wardrobe text. Returns stats for meta / provenance."""
    before = len(e.wardrobe)
    if before == 0:
        return {"before": 0, "after": 0, "uncertain": []}
    e.wardrobe, uncertain, stable = fold(e.wardrobe)
    words = lambda s: len(re.findall(r"[a-z]+", (s or "").lower()))  # noqa: E731
    if stable and words(e.appearance) < 3:
        best = Counter(stable).most_common(1)[0][0].rstrip(".")
        if words(best) > words(e.appearance):
            e.appearance = best + "."
    return {"before": before, "after": len(e.wardrobe), "uncertain": uncertain}


def fold_state(state) -> Dict:
    """Fold every person's wardrobe. Returns {entity id: stats} for changed entities."""
    out = {}
    for e in state.entities:
        if e.kind in S.KINDS_WITH_WARDROBE and e.wardrobe:
            st = fold_entity(e)
            if st["before"] != st["after"] or st["uncertain"]:
                out[e.id] = st
    return out
