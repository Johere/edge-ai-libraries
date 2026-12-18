# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Indexing a question against the video memory: question -> evidence contract (the answer is the client's).

The contract says what evidence the question needs, in terms the bundle's query
index can execute (tools/okf_query_exec.py): what is asked (target), what locates
it (anchors: an entity of the roster, an event, on-screen text), how the answer
moment relates to the anchor (constraint), and how much of the video it spans
(scope). Explicit timestamps are parsed by code, not here. The model sees the
question and ALL options but never the answer or dataset task labels.
"""

TARGETS = ["object", "attribute", "action", "person", "count", "text", "time_of_day", "place",
           "order", "cause", "claim", "summary", "other"]
CONSTRAINTS = ["none", "during", "before", "after", "first", "last", "nth"]
SCOPES = ["moment", "segment", "whole_video"]
ANCHOR_TYPES = ["entity", "event", "text"]

CONTRACT_SYSTEM = """You plan the evidence needed to answer a multiple-choice question about a long video.
The video has a memory with a cast (ids below: people, animals, objects with how captions describe them).
You do NOT answer the question. Fill the fields:
- target: what the question asks for (object, attribute = colour/appearance/state, action, person, count,
  text = words/numbers shown on screen, time_of_day, place, order = sequence of things, cause = why,
  claim = which statement is true/false, summary = overall content, other).
- discriminators: in a few words, what actually differs between the options (e.g. "colour of the coat",
  "who opens the door", "order of 3 topics").
- anchors: what LOCATES the moment, which is often not the answer itself. type entity = a cast member
  (entity = its id); type event = an action or situation ("woman holds a baby in a hospital bed");
  type text = on-screen words the question quotes. desc = a short visual description. 1-3 anchors.
- constraint: how the asked moment relates to the anchors: during, before, after, first, last, nth
  (nth = the n-th time, set n), or none.
- scope: moment (seconds), segment (a scene or a few minutes), whole_video (counting or summarising
  across the video).
- sub_queries: 2-4 short visual descriptions of what the frames that answer the question would show,
  using the question AND the option contents (e.g. "a man in an orange jacket holds up a ring while a TV
  plays in the background").
Output JSON only."""

CONTRACT_USER = """Cast (id | name | role | appearance | how captions describe it | first seen | appearances):
{roster}

Question:
{question}"""


# hop arm (okf_query.hop): one more constraint, the identity bridge executed by Bind:bridge
_NTH_LINE = "(nth = the n-th time, set n), or none."
assert _NTH_LINE in CONTRACT_SYSTEM
CONTRACT_SYSTEM_HOP = CONTRACT_SYSTEM.replace(_NTH_LINE, """(nth = the n-th time, set n),
  elsewhere (the SAME cast member as the anchor event, seen at another time or place, e.g. "the woman who
  held the baby, later at the eye clinic": anchors = that entity + the event that identifies her), or none.""")


def contract_schema(entity_ids, hop: bool = False):
    ids = list(dict.fromkeys(list(entity_ids) + [""]))
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "target": {"type": "string", "enum": TARGETS},
            "discriminators": {"type": "string"},
            "anchors": {"type": "array", "maxItems": 3, "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"type": {"type": "string", "enum": ANCHOR_TYPES},
                               "entity": {"type": "string", "enum": ids},
                               "desc": {"type": "string"}},
                "required": ["type", "entity", "desc"]}},
            "constraint": {"type": "string", "enum": CONSTRAINTS + (["elsewhere"] if hop else [])},
            "n": {"type": "integer"},
            "scope": {"type": "string", "enum": SCOPES},
            "sub_queries": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
        },
        "required": ["target", "discriminators", "anchors", "constraint", "n", "scope", "sub_queries"],
    }
