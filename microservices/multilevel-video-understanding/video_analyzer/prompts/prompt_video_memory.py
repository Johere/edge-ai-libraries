# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prompts of the video memory build: skeleton (Phase 1), scene events and relations (Phase 2),
entity repair from frames (Phase 3). Ported from the dev repo; see dev-docs/porting-map.md.

The model writes JSON only, never Markdown; ids, spans in seconds and links are produced by code.
Times shown to the model are chunk ids `c<N>` (one per caption chunk) and `m:ss`.

The few-shot fragments are cut from a hand-written reference memory of one video
(videos_2SwLs5SlXPc), so that video is prompt-exposed: report it separately in any evaluation.
"""

from video_analyzer.memory.okf.schema import ENTITY_KINDS

KINDS = list(ENTITY_KINDS)

# ---------------------------------------------------------------------------
# Phase 1: skeleton from ALL captions (or one window of them)
# ---------------------------------------------------------------------------

SKELETON_SYSTEM = """You build the long-term memory of ONE video from its timestamped captions.
Captions come in 60-second chunks written independently by a captioner: the same person is described
differently in different chunks ("man in a black shirt", "the host"), and nobody is named unless
the video shows or says the name. Your job is to see the WHOLE video at once and produce its skeleton:

Write the JSON in this order: entities first (so scenes can reference their ids), then chapters, scenes, overview.

1. scenes: consecutive chunk ranges that tile the given chunks with NO gaps and NO overlaps.
   A new scene starts when the place, the activity or the set of people changes. A scene is 1-8 chunks
   (never more than 10): split a long activity into consecutive scenes by sub-activity or topic.
   Typical: 10-20 scenes per hour for a tutorial, 30-60 for a TV compilation.
2. chapters: 3-10 higher-level parts; every scene belongs to exactly one chapter.
3. entities: every recurring person, animal, important object, recurring place, and recurring on-screen
   text source (a show logo, a sign) that appears in >= 2 chunks.
   - ONE entity per real-world individual. Merge all the descriptions of the same person across chunks
     (same role, same build/hair, same companions) into one entity, and list each descriptive phrase the
     captions use for it as a descriptor with the chunk range where it is used. A descriptor covers a
     RANGE of consecutive chunks (start_chunk..end_chunk): never write one descriptor per chunk, and
     list at most ~8 descriptors per entity.
   - At most ~60 entities in total; never create several entities for one individual or number ids.
   - name: a proper name ONLY if the captions show or say it (on-screen text, introduction); otherwise a
     short stable label based on role or permanent traits ("Host", "Tall man with glasses"), never clothing.
   - name_source: where the name comes from ("on-screen text 'KEVIN' at c0"), or "" for labels.
   - appearance: stable physical traits only (sex, age, build, hair, glasses). NEVER clothing.
   - place entities: kind "place"; scenes reference them in `place` BY ID. One-off places go in place_text.
   - objects that matter to the story or to several scenes (a product, a tool, a vehicle) are entities too.
4. overview: <=120 words, what the whole video is about, main people and the arc.

Rules: ids are lowercase-hyphen slugs (entities) or "c1".."cN" (chapters) or "s1".."sN" (scenes).
`present` lists entity ids of people/animals visible in the scene. Be faithful to the captions;
never invent names. Output JSON only."""

SKELETON_EXAMPLE = """Example (fragment, from a gardening tutorial):
{"entities":[{"id":"kevin","name":"Kevin","kind":"person","identity":"Host of the gardening channel.",
   "name_source":"on-screen text 'KEVIN' at c0","appearance":"Man with a beard.","aliases":[],
   "descriptors":[{"text":"man in a brown jacket and green cap","start_chunk":0,"end_chunk":12},
                  {"text":"man in a black shirt and cap","start_chunk":13,"end_chunk":28}]},
  {"id":"backyard-garden","name":"Backyard garden","kind":"place","identity":"Kevin's backyard with corrugated-metal raised beds.",
   "name_source":"","appearance":"","aliases":[],"descriptors":[]}],
 "chapters":[{"id":"c1","title":"Starting setup","summary":"Kevin introduces the backyard garden and his 'Epic Brother' Bryan."},
  {"id":"c2","title":"Selecting soil and starts","summary":"At a garden center they choose potting soil and vegetable starts."}],
 "scenes":[{"id":"s1","chapter":"c1","title":"Intro in the backyard garden","start_chunk":0,"end_chunk":0,
   "summary":"Kevin is introduced by on-screen text and presents Bryan.","place":"backyard-garden","place_text":"","present":["kevin","bryan"]},
  {"id":"s2","chapter":"c1","title":"Garden progress review","start_chunk":1,"end_chunk":2,
   "summary":"They review the beds with BEFORE/PRESENT comparisons.","place":"backyard-garden","place_text":"","present":["kevin","bryan"]}],
 "overview":"..."}"""

SKELETON_USER = """{continuation}Captions ({n} chunks, c{first}..c{last}, video length {duration}):

{captions}

Produce the skeleton JSON for chunks c{first}..c{last}. Scenes must start at c{first} and end at c{last}."""

SKELETON_CONTINUATION = """This is window {k} of {n_win}. Earlier windows already produced the entities below; REUSE their ids
for the same individuals (add new descriptors if needed) and create new ids only for new individuals.
The previous window ended inside chapter "{last_chapter_id}" ("{last_chapter_title}"); reuse that chapter id
if the first scenes continue it.

Known entities:
{roster}

"""

SKELETON_RECOVERY = """The cast of this video is already fixed (below). Do NOT repeat or extend it: output "entities":[] unless
an important individual is truly missing, and write the chapters, scenes and overview, referencing the ids below
in `present` and `place`.

Known entities:
{roster}

"""

OVERVIEW_USER = """Write a <=120-word overview of the whole video from its chapter list. Plain text, no lists.

{chapters}"""

_DESC = {"type": "object", "additionalProperties": False,
         "properties": {"text": {"type": "string"}, "start_chunk": {"type": "integer"},
                        "end_chunk": {"type": "integer"}},
         "required": ["text", "start_chunk", "end_chunk"]}

SKELETON_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "entities": {"type": "array", "maxItems": 80, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"id": {"type": "string"}, "name": {"type": "string"},
                           "kind": {"type": "string", "enum": KINDS},
                           "identity": {"type": "string"}, "name_source": {"type": "string"},
                           "appearance": {"type": "string"},
                           "aliases": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                           "descriptors": {"type": "array", "items": _DESC, "maxItems": 12}},
            "required": ["id", "name", "kind", "identity", "name_source", "appearance",
                         "aliases", "descriptors"]}},
        "chapters": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"id": {"type": "string"}, "title": {"type": "string"},
                           "summary": {"type": "string"}},
            "required": ["id", "title", "summary"]}},
        "scenes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"id": {"type": "string"}, "chapter": {"type": "string"},
                           "title": {"type": "string"}, "start_chunk": {"type": "integer"},
                           "end_chunk": {"type": "integer"}, "summary": {"type": "string"},
                           "place": {"type": "string"}, "place_text": {"type": "string"},
                           "present": {"type": "array", "items": {"type": "string"}}},
            "required": ["id", "chapter", "title", "start_chunk", "end_chunk", "summary",
                         "place", "place_text", "present"]}},
        "overview": {"type": "string"},
    },
    "required": ["entities", "chapters", "scenes", "overview"],
}

# ---------------------------------------------------------------------------
# Phase 2: events of one scene
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Phase 2: events of one scene (or one window of a long scene) per call
# ---------------------------------------------------------------------------

EVENTS_SYSTEM = """You write the EVENTS of one part of a video (one or more consecutive scenes), from its captions,
using a fixed cast list.
An event is one thing that happens (an action, an exchange, a reveal, an on-screen tip), written as ONE
factual sentence with the actors' names from the cast list. Cover everything that matters in the scene's
chunks: aim for 1-3 events per chunk, merging chunks only when the same action continues.

For each event:
- scene: the id of the scene it happens in (from the scene list).
- start_chunk/end_chunk: the chunk NUMBERS exactly as printed in the captions ([c63 ...] -> 63),
  i.e. the video's own chunk numbers, never counted from the start of the scene or the part.
- who: cast ids of the people/animals doing it; with: cast ids of objects/other participants involved;
  where: a place id or "".
- mentions: for each person/animal in who/with, the words the captions use for them HERE, copied from
  the caption ("woman in blue holding a baby", "the bald judge"); one entry per cast id, [] if none.
- on_screen_text: every on-screen text the captions quote in those chunks, copied VERBATIM (signs, labels,
  titles, subtitles, overlays). This is critical: questions ask about exact text.
- count: only when the captions state a number ("seedling trays: 3"); otherwise [].
- because: 1-based indexes of EARLIER events in this list that cause this one; usually [].

Map caption descriptions to cast ids using names AND descriptors (e.g. "man in a brown jacket" in c3 ->
the entity whose descriptor covers c3). If a recurring person/object is clearly not in the cast list, add it
to new_entities (id, name, kind, identity, appearance) and use its id. Do not create entities for one-off
background things; just mention them in the event text.
relations: stable relations between cast members that THIS part shows or states (married to, friend of,
dates, owns, works for), with evidence = event indexes.
Captions marked CONTEXT belong to neighbouring parts: use them only to understand, never write events for them.
Output JSON only."""

EVENTS_EXAMPLE = """Example (fragment):
{"events":[{"scene":"s3","text":"Kevin shows Bryan Fox Farm potting-soil bags and explains the ingredients.","start_chunk":4,"end_chunk":4,
  "who":["kevin","bryan"],"with":["fox-farm-soil"],"where":"armstrong-garden-centers",
  "on_screen_text":["Fox Farm","aged forest products, sphagnum peat moss, perlite, sandy loam"],"count":[],"because":[],
  "mentions":[{"id":"kevin","as":"man in an orange jacket"},{"id":"bryan","as":"man in a gray cap"}]},
 {"scene":"s5","text":"Kim, Bryan's wife, joins them in the aisle.","start_chunk":10,"end_chunk":10,"who":["kim","kevin","bryan"],
  "with":[],"where":"armstrong-garden-centers","on_screen_text":[],"count":[],"because":[],
  "mentions":[{"id":"kim","as":"woman with long dark hair"}]}],
 "new_entities":[],
 "relations":[{"src":"kim","label":"is wife of","dst":"bryan","evidence":[2]}]}"""

EVENTS_USER = """Cast (id | kind | name | identity | descriptors with chunk ranges):
{roster}

Scene of this part:
{scenes}

{captions}

Write the events of chunks c{first}..c{last} (start_chunk/end_chunk between {first} and {last})."""


def events_schema(chunk_ids, scene_ids):
    """Events of one part, with start/end chunk restricted to its chunk ids and scene to its
    scene ids (guided decoding then cannot emit scene-local numbers). `mentions`: how the
    captions describe each person in the event, the raw material of Phase 3 and query linking."""
    chunk = {"type": "integer", "enum": [int(c) for c in chunk_ids]}
    strings = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            # no minItems: forcing >= 1 event per chunk made the model loop until max_tokens when it
            # wanted to stop; chunks left uncovered are re-asked one by one instead
            "events": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"scene": {"type": "string", "enum": list(scene_ids)}, "text": {"type": "string"},
                               "start_chunk": chunk, "end_chunk": dict(chunk),
                               "who": strings, "with": dict(strings), "where": {"type": "string"},
                               "on_screen_text": dict(strings), "count": dict(strings),
                               "because": {"type": "array", "items": {"type": "integer"}},
                               "mentions": {"type": "array", "items": {
                                   "type": "object", "additionalProperties": False,
                                   "properties": {"id": {"type": "string"}, "as": {"type": "string"}},
                                   "required": ["id", "as"]}}},
                "required": ["scene", "text", "start_chunk", "end_chunk", "who", "with", "where",
                             "on_screen_text", "count", "because", "mentions"]}},
            "new_entities": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"id": {"type": "string"}, "name": {"type": "string"},
                               "kind": {"type": "string", "enum": KINDS},
                               "identity": {"type": "string"}, "appearance": {"type": "string"}},
                "required": ["id", "name", "kind", "identity", "appearance"]}},
            "relations": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"src": {"type": "string"}, "label": {"type": "string"},
                               "dst": {"type": "string"},
                               "evidence": {"type": "array", "items": {"type": "integer"}}},
                "required": ["src", "label", "dst", "evidence"]}},
        },
        "required": ["events", "new_entities", "relations"],
    }


# ---------------------------------------------------------------------------
# Phase 2b: whole-video relations. Per-scene calls cannot see a relation that only shows
# across scenes; this call sees the cast and, for the pairs that share events, those events.
# Ids and evidence are enums: every relation is backed by events.
# ---------------------------------------------------------------------------

RELATIONS_SYSTEM = """You add the RELATIONS of a video memory: stable relations between entities of its cast.
You get the cast and, for candidate pairs, the events they share (event id, time, sentence).
Write a relation when the events (or the cast identities) show or state it, e.g.:
family (is mother of, is married to), partner / dates, friend of, colleague of, host of / guest of,
interviews, teaches / student of, competes with, plays for / member of, works at, lives in, owns, uses.
- src / dst: cast ids; label: a short verb phrase read as "src label dst" ("is wife of", "hosts", "works at").
- evidence: ids of the listed events that show it (at least one).
- Only relations that hold beyond one moment; not actions ("talks to", "hands a cup to") and not "appears with".
- Only what the events or identities SHOW or STATE. Being together, in the same place or in the same
  activity is not a relation by itself: no "works at" / "lives in" / "married to" / "mother of" unless an
  event or identity says so or clearly shows it (a uniform behind the counter, a wedding, "her son").
- One relation per pair and meaning; no duplicates in reverse direction.
If the events show no stable relation for a pair, skip it. Output JSON only."""

RELATIONS_USER = """Cast (id | kind | name | identity):
{roster}

Candidate pairs and their shared events:
{pairs}

Write the relations."""


def relations_schema(entity_ids, event_ids):
    ent = {"type": "string", "enum": list(entity_ids)}
    return {
        "type": "object", "additionalProperties": False,
        "properties": {"relations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"src": ent, "label": {"type": "string"}, "dst": ent,
                           "evidence": {"type": "array", "minItems": 1,
                                        "items": {"type": "string", "enum": list(event_ids)}}},
            "required": ["src", "label", "dst", "evidence"]}}},
        "required": ["relations"],
    }


# ---------------------------------------------------------------------------
# Phase 3: entity repair from frames (code-driven looks, guided JSON)
# ---------------------------------------------------------------------------

IDENTITY_SYSTEM = """You check the identity of people in a video memory by looking at frames.
The memory lists several entities (labels A, B, C, ...) that may be the same individual described
differently, e.g. by changing clothes. For each entity you get frames from moments where it appears,
each frame preceded by "<label> @ <time>: <how the caption described the person then>".
Use that description to find the person in each frame.

Decide from what is VISIBLE (face, hair, age, build, glasses, voice is not available):
- same: pairs of labels that are the SAME individual. confidence "high" only when face/hair/build clearly
  match in several frames; clothing alone is never enough (it changes, and different people dress alike).
- for each label: consistent = whether all its frames show one individual; traits = stable visible traits
  (sex, approximate age, build, hair, facial hair, glasses; NO clothing); role = what they are in the video
  (host, judge, contestant, customer, chef, ...) if visible, else ""; visible_name = a name only if it is
  WRITTEN on screen next to them (caption bar, name tag, title card), with name_evidence "on-screen text
  '<text>' at <time>"; otherwise "".
Output JSON only."""

IDENTITY_USER = """Entities to compare:
{entities}

Frames follow, grouped by entity."""


def identity_schema(labels):
    lab = {"type": "string", "enum": list(labels)}
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "entities": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"label": lab, "consistent": {"type": "boolean"},
                               "traits": {"type": "string"}, "role": {"type": "string"},
                               "visible_name": {"type": "string"}, "name_evidence": {"type": "string"}},
                "required": ["label", "consistent", "traits", "role", "visible_name", "name_evidence"]}},
            "same": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"a": lab, "b": lab,
                               "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                               "reason": {"type": "string"}},
                "required": ["a", "b", "confidence", "reason"]}},
        },
        "required": ["entities", "same"],
    }


OUTFIT_SYSTEM = """You check whether a person changed clothes. You get frames of the same person shortly
BEFORE and AFTER a time point, each preceded by its time and how the caption described the person.
Find that person in each frame and compare their clothing (garments and colours).
Answer same_outfit = true when it is the same clothing (different wording or camera angle does not matter).
outfit_before / outfit_after: short garment lists ("black leather jacket, dark shirt"). Output JSON only."""

OUTFIT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"same_outfit": {"type": "boolean"}, "outfit_before": {"type": "string"},
                   "outfit_after": {"type": "string"}},
    "required": ["same_outfit", "outfit_before", "outfit_after"],
}
