# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Naming conventions of the video memory: entity kinds, event references, slugs, and the
clothing rules that keep entity identity to stable traits. Ported from the dev repo; see dev-docs/porting-map.md."""

import hashlib
import re

ENTITY_KINDS = ("person", "animal", "object", "vehicle", "group", "other", "place", "text")
KINDS_WITH_WARDROBE = ("person",)

DIR_TIMELINE = "timeline"       # scene pages: timeline/<chapter>/<scene>; events are <page>#e<n>


def entry_ref(page_path: str, entry_id: str) -> str:
    """`/timeline/c1/s2.md#e4` -- the reference of an event."""
    return f"/{page_path}.md#{entry_id}"


SLUG_MAX = 80  # ext4's 255-byte limit, minus headroom; hash-suffixed on truncate


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "untitled"
    if len(s) > SLUG_MAX:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        s = s[:SLUG_MAX].rstrip("-") + "-" + digest
    return s


# A clothing word in an entity's identity (slug or appearance) breaks it the moment the person
# changes clothes: same person + new shirt = new entity (over-split), different people + same
# shirt = one entity (over-merge).
CLOTHING_WORDS = re.compile(
    r"\b(shirt|t-?shirt|sweater|jacket|coat|jeans|pants|trousers|dress|skirt|"
    r"suit|tie|hoodie|blouse|shorts|sneakers|boots|shoes|hat|cap|scarf|"
    r"uniform|vest|apron|gloves|bonnet|headscarf|overalls|jumpsuit|helmet)\b",
    re.I)


def has_clothing(text: str) -> bool:
    return bool(CLOTHING_WORDS.search(text or ""))


ATTIRE_WORDS = re.compile(
    CLOTHING_WORDS.pattern[:-3] + r"|clothing|clothes|outfit|attire|garment|costume|"
    r"robe|gown|blazer|cardigan|sweatshirt|tank top|leggings|sandals|heels|"
    r"necktie|bow tie|beanie|turban|sari|kimono|tuxedo|overcoat|raincoat|"
    r"dressed|wearing|wears|worn|clad)\b", re.I)


def has_attire(text: str) -> bool:
    return bool(ATTIRE_WORDS.search(text or ""))


_ATTIRE_LEAD = re.compile(r"\s(?:in|wearing|dressed|clad|with\s+an?\s+\w+\s+(?=hat|cap|scarf|tie|jacket|coat))\b", re.I)
_CLAUSE_SPLIT = re.compile(r"\s*(?:[,;]|\band\b(?=\s+(?:wearing|dressed|in\s+an?\b)))\s*", re.I)


def split_attire(text: str):
    """Split Appearance prose into (stable traits, attire) by clause.

    "Man with long black hair, wearing black clothing." ->
    ("Man with long black hair.", "wearing black clothing.")
    """
    parts = [p.strip(" .") for p in _CLAUSE_SPLIT.split(text or "") if p and p.strip(" .")]
    stable, attire = [], []
    for p in parts:
        if not has_attire(p):
            stable.append(p)
            continue
        # "Tall man in a red shirt" -> keep "Tall man", move "in a red shirt"
        m = _ATTIRE_LEAD.search(p)
        head = p[:m.start()].strip(" ,.") if m else ""
        if head and not has_attire(head):
            stable.append(head)
            attire.append(p[m.start():].strip(" ,."))
        else:
            attire.append(p)
    fmt = lambda xs: (", ".join(xs) + ".") if xs else ""  # noqa: E731
    return fmt(stable), fmt(attire)


_OUTFIT_FILLER = {"a", "an", "the", "in", "and", "with", "of", "is", "are", "dressed",
                  "wearing", "wears", "worn", "outfit", "clothes", "clothing", "attire",
                  "all", "entirely", "mostly", "his", "her", "their", "on"}


def outfit_key(text: str) -> str:
    """Order/wording-insensitive outfit key: "Dressed in black" == "Wearing a
    black outfit" -> "black". Used to drop a person's repeated identical outfit."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    return " ".join(sorted({w for w in words if w not in _OUTFIT_FILLER}))


# A "descriptive" slug names a transient description instead of an identity: `man-in-dark-suit`,
# `woman-with-red-bag`, `brown-dog-on-left`; such entities are merge / rename candidates.
_PERSON_DESCRIPTOR_RE = re.compile(
    r"^(unknown-|unnamed-)?(young-|old-|older-|elderly-|tall-|short-|middle-aged-)?"
    r"(man|woman|men|women|boy|girl|guy|lady|person|people|child|kid|teen|teenager|"
    r"male|female|performer|contestant|host|player|worker|customer)"
    r"-(in|with|wearing|holding|on|at|near|from|behind|in-the)-")
_COLOR_WORDS = (r"black|white|red|blue|green|yellow|orange|purple|pink|brown|grey|"
                r"gray|dark|light|golden|silver|beige")
_NONPERSON_DESCRIPTOR_RE = re.compile(
    rf"^(({_COLOR_WORDS})-|(small|large|big|little|left|right|first|second|"
    rf"another|other|unknown)-)")


def is_descriptive_slug(slug: str, kind: str = "person") -> bool:
    slug = (slug or "").rsplit("/", 1)[-1]
    if kind == "person":
        return bool(_PERSON_DESCRIPTOR_RE.match(slug)) or has_clothing(slug.replace("-", " "))
    return bool(_NONPERSON_DESCRIPTOR_RE.match(slug))
