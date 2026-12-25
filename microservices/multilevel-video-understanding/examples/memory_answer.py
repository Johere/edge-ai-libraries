# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Client side of memory question answering: clip selection and the answer.

The service builds and indexes memories (GET /v1/memory/{id}/index, /units, /query/contract,
/query/graph-ops); choosing the clips under a frame budget and asking the vision model happen here,
with the client's own OpenAI-compatible VLM endpoint. Same rules and prompts as the dev repo's
tools/okf_query_exec.py (budget / clip choice of execute, build_content, Answerer.answer).

Needs numpy, requests, opencv-python and Pillow.
"""

import base64
import io
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests

MAP_CHARS = 6000
CAPTION_CHARS = 600
FRAME_W, FRAME_H = 480, 270

COMPACT = "Output compact minified JSON on a single line: no indentation, no newlines."
RETRY_TEMPERATURE = 0.5
RETRY_REPETITION_PENALTY = 1.05
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


# =============================================================================== query index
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


# =============================================================================== clip selection
FrameBudget = Union[int, str]           # total frames, or "auto"


def budget(contract: Optional[Dict], has_time: bool, frame_budget: FrameBudget,
           frames_per_clip: int) -> Tuple[str, int, int, int]:
    """(mode, clips, frames per clip, max frames). An integer budget is ceil(N / frames_per_clip)
    clips (256 / 8 = 32 x 8); "auto" follows the contract (dev repo auto budget)."""
    if frame_budget != "auto":
        n = int(frame_budget)
        return ("full", -(-n // frames_per_clip), frames_per_clip, n)
    max_frames = 256
    if not contract:
        return ("full", 32, 8, max_frames)
    tgt, scope = contract.get("target"), contract.get("scope")
    if has_time:
        return ("time", 4, 16, max_frames)
    if tgt == "count" and scope == "whole_video":
        return ("instances", 32, 2, max_frames)
    if scope == "whole_video" or tgt == "summary":
        return ("spread", 16, 4, max_frames)
    if scope == "moment" and tgt in ("text", "attribute", "object", "person", "count"):
        return ("detail", 4, 12, max_frames)
    if scope == "moment":
        return ("moment", 6, 8, max_frames)
    return ("segment", 10, 8, max_frames)


def _scene_of(q: QIndex, t: float) -> Optional[str]:
    return next((s["id"] for s in q.d["scenes"] if s["span"][0] <= t < s["span"][1]), None)


def _merge_adjacent(clips: List[Dict], q: QIndex) -> List[Dict]:
    """Units that touch become one clip (one video part, frames spread over it)."""
    out: List[Dict] = []
    for cl in sorted(clips, key=lambda c: q.units[c["units"][0]]["span"][0]):
        if out and abs(q.units[cl["units"][0]]["span"][0] - q.units[out[-1]["units"][-1]]["span"][1]) < 1e-6:
            out[-1]["units"] += cl["units"]
            out[-1]["why"] += cl["why"]
        else:
            out.append(dict(cl))
    return out


def select(q: QIndex, scores: Dict[str, float], contract: Optional[Dict], times: List[Tuple[float, float]],
           frame_budget: FrameBudget = 256, frames_per_clip: int = 8) -> Dict[str, Any]:
    """Clips E1..En with their frame times, from the client's unit scores (missing units score 0)."""
    n = len(q.units)
    score = np.zeros(n)
    for uid, s in scores.items():
        if uid in q.uidx:
            score[q.uidx[uid]] = float(s)
    tmask = np.zeros(n)
    for a, b in times or []:
        tmask[q.units_in(a, b)] = 1
    ent_ids = [a.get("entity") for a in (contract or {}).get("anchors", []) if a.get("entity") in q.ents]

    mode, n_clips, fpc, max_frames = budget(contract, bool(times), frame_budget, frames_per_clip)
    clips: List[Dict] = []
    if mode == "instances" and ent_ids:
        occ = q.ents[ent_ids[0]].get("occurrences", [])[:n_clips]
        for o in occ:
            us = q.units_in(*o["span"]) or [int(np.argmin([abs(u["span"][0] - o["span"][0]) for u in q.units]))]
            best = max(us, key=lambda i: score[i])
            clips.append({"units": [best], "why": [f"instance {o['n']} of {ent_ids[0]}"]})
    else:
        if mode == "instances":
            mode, n_clips, fpc = "spread", 16, 4
        order = list(np.argsort(-score))
        taken: set = set()
        if mode == "time":                  # every unit of the windows, merged into clips below
            win = [i for i in order if tmask[i]]
            taken.update(win)
            order = win + [i for i in order if i not in taken][:2]
        for i in order:
            if len(clips) >= n_clips and mode != "time":
                break
            if mode == "spread":           # one clip per scene first
                sc = _scene_of(q, q.units[i]["span"][0])
                if any(cl.get("scene") == sc for cl in clips) and len(clips) < len(q.d["scenes"]):
                    continue
            clips.append({"units": [int(i)], "scene": _scene_of(q, q.units[i]["span"][0]),
                          "why": [f"rank {order.index(i) + 1} score {score[i]:.2f}"]})
        clips = _merge_adjacent(clips, q)
        if mode == "time":
            clips = clips[:n_clips + 2]
    clips.sort(key=lambda cl: q.units[cl["units"][0]]["span"][0])
    total = 0
    out = []
    for k, cl in enumerate(clips, 1):
        a = q.units[cl["units"][0]]["span"][0]
        b = q.units[cl["units"][-1]]["span"][1]
        # a clip of k merged units keeps the per-unit density (k x fpc), time windows get 2x when long
        if mode == "time":
            nf = fpc * (2 if b - a > 40 else 1)
        else:
            nf = fpc * (1 if mode == "instances" else len(cl["units"]))
        nf = max(1, min(nf, max_frames - total))
        total += nf
        out.append({"eid": f"E{k}", "span": [a, b], "unit_ids": [q.units[i]["id"] for i in cl["units"]],
                    "frame_times": [a + (b - a) * (j + 0.5) / nf for j in range(nf)],
                    "events": [e["id"] for e in q.events_in(a, b)][:8], "why": cl["why"]})
        if total >= max_frames:
            break
    return {"mode": mode, "clips": out, "frames": sum(len(c["frame_times"]) for c in out)}


# =============================================================================== prompts
MAP_HEADER = """You answer questions about ONE long video. Below is its memory map (overview, timeline, cast),
then, per question, the evidence retrieved for it: clips E1, E2, ... with their time range, the memory
events and the raw caption of that time, and the clip's frames."""

FREE_INSTRUCTIONS = """Answer the question from the evidence above. Captions and memory events summarise a whole
minute and can miss details; the frames are the most direct evidence for what is visible.
Reply with the option letter only, in the form "Answer: X"."""

FORCE_ANSWER = """Stop here. Based on what you have seen so far, reply with the single best option letter only,
in the form "Answer: X"."""

REASON_INSTRUCTIONS = """Answer the question from the evidence above. Captions and memory events summarise a whole
minute and can miss details; the frames are the most direct evidence for what is visible.
Reason briefly: check each option against the clips (cite E1, E2, ... or the map M), then end with the
line "Answer: X"."""

EXTRACT_INSTRUCTIONS = """Now record your reasoning above as an evidence ledger. Do not re-decide; copy your conclusions.
- observations: the observations your answer rests on, citing clips (E1, E2, ...) or the map (M); at most
  120 words.
- options: for EVERY option, status support / refute / unknown and the evidence ids behind it. refute only
  when your reasoning names a specific observation that contradicts the option; otherwise unknown.
- missing: evidence you needed but did not have ("" if none).
- answer: the option letter you concluded (if your reasoning stopped before one, the most plausible).
Output JSON only."""

def answer_schema(letters):
    lab = {"type": "string", "enum": list(letters)}
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "observations": {"type": "string"},
            "options": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"letter": lab,
                               "status": {"type": "string", "enum": ["support", "refute", "unknown"]},
                               "evidence": {"type": "array", "items": {"type": "string"}}},
                "required": ["letter", "status", "evidence"]}},
            "missing": {"type": "string"},
            "answer": lab,
        },
        "required": ["observations", "options", "missing", "answer"],
    }

OPEN_INSTRUCTIONS = """Answer the question from the evidence above. Captions and memory events summarise a whole
minute and can miss details; the frames are the most direct evidence for what is visible.
Answer directly and concisely; cite the clips (E1, E2, ...) or the map (M) you rely on."""


# =============================================================================== vision model
def salvage_json(text: str) -> Optional[Dict]:
    """Parse a truncated JSON object: cut after the last closed container that leaves a
    parseable prefix and close the containers still open. None if nothing parses."""
    stack: List[str] = []
    cuts: List[tuple] = []                   # (end index, open containers after the close)
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
            cuts.append((i + 1, "".join(reversed(stack))))
    for end, closers in reversed(cuts[-200:]):
        try:
            out = json.loads(text[:end] + closers)
        except json.JSONDecodeError:
            continue
        return out if isinstance(out, dict) else None
    return None


class VLM:
    """OpenAI-compatible chat endpoint (vLLM, OVMS, ...): plain chat and guided JSON, thinking off,
    temperature 0; a guided-JSON output that does not parse is asked again once, with sampling."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: float = 1800, max_retries: int = 3):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.max_retries = model, timeout, max_retries
        self.headers = {"Authorization": f"Bearer {api_key or 'EMPTY'}", "Content-Type": "application/json"}

    def chat(self, messages: List[Dict], *, schema: Optional[Dict] = None, max_tokens: int = 4096,
             temperature: Optional[float] = None, repetition_penalty: Optional[float] = None, label: str = "") -> Dict:
        body: Dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": 0.0 if temperature is None else temperature,
                                "chat_template_kwargs": {"enable_thinking": False}}
        if repetition_penalty:
            body["repetition_penalty"] = repetition_penalty
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
        last = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
                r.raise_for_status()
                d = r.json()
                break
            except (requests.RequestException, ValueError) as e:
                last = e
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"{label or 'chat'}: {last}")
        ch, u = d["choices"][0], d.get("usage") or {}
        return {"content": _THINK.sub("", ch["message"].get("content") or "").strip(),
                "finish_reason": ch.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0)}

    def json(self, messages: List[Dict], schema: Dict, *, max_tokens: int = 1024, label: str = "") -> Dict:
        messages = list(messages)
        last = dict(messages[-1])
        if isinstance(last["content"], list):
            last["content"] = last["content"] + [{"type": "text", "text": COMPACT}]
        else:
            last["content"] = str(last["content"]) + "\n\n" + COMPACT
        messages[-1] = last
        texts = []
        for attempt in range(2):
            r = self.chat(messages, schema=schema, max_tokens=max_tokens, label=label,
                          temperature=RETRY_TEMPERATURE if attempt else None,
                          repetition_penalty=RETRY_REPETITION_PENALTY if attempt else None)
            try:
                return json.loads(r["content"])
            except json.JSONDecodeError:
                texts.append(r["content"])
                if attempt == 0:
                    messages = messages + [{"role": "user", "content":
                        "Your previous output was not valid JSON or was cut off. Answer again, more compactly."}]
        salvaged = [d for d in map(salvage_json, texts) if d]
        err = RuntimeError(f"{label}: unparseable JSON")
        err.partial = max(salvaged, key=lambda d: len(json.dumps(d))) if salvaged else None
        raise err


class _Counting:
    """Usage of one question's calls."""

    def __init__(self, base: VLM):
        self.base = base
        self.usage = {"tok_in": 0, "tok_out": 0, "llm_calls": 0}

    def chat(self, messages, **kw):
        r = self.base.chat(messages, **kw)
        self.usage["tok_in"] += r["prompt_tokens"]
        self.usage["tok_out"] += r["completion_tokens"]
        self.usage["llm_calls"] += 1
        return r

    def json(self, messages, schema, **kw):
        return self.base.json(messages, schema, **kw)


# =============================================================================== answer
def format_question(question: str, options: Optional[List[str]]) -> str:
    """The question as the contract and the answer pose it (same as the service)."""
    if not options:
        return question
    opts = "\n".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options))
    return f"{question}\n\nOptions:\n{opts}"


def decode_clips(video_path: str, clips: List[Dict]) -> Dict[str, List]:
    """All clips' frames from one open of the video (frame index round(t * fps), as the service did);
    each frame keeps its own time, an undecodable one is skipped."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: Dict[str, List] = {}
    for cl in clips:
        frames = []
        for t in cl.get("frame_times", []):
            idx = int(round(t * fps))
            if total:
                idx = max(0, min(idx, total - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if ok:
                frames.append((t, Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))))
        out[cl["eid"]] = frames
    cap.release()
    return out


def clip_text(q: QIndex, cl: Dict) -> str:
    a, b = cl["span"]
    lines = [f"{cl['eid']} [{mmss(a)}-{mmss(b)}] ({'; '.join(cl.get('why', [])[:2])})"]
    for ev in cl.get("events", [])[:6]:
        e = q.events.get(ev)
        if not e:
            continue
        who = ", ".join(q.name(x) for x in e["who"])
        extra = f" | on-screen: {'; '.join(e['ocr'][:3])}" if e.get("ocr") else ""
        lines.append(f"  - event [{mmss(e['span'][0])}-{mmss(e['span'][1])}] {e['text']}"
                     + (f" (who: {who})" if who else "") + extra)
    caps = q.captions_in(a, b)
    if caps:
        t = " ".join(c["text"] for c in caps)
        lines.append(f"  caption [{mmss(caps[0]['span'][0])}-{mmss(caps[-1]['span'][1])}]: "
                     + (t[:CAPTION_CHARS] + (" ..." if len(t) > CAPTION_CHARS else "")))
    return "\n".join(lines)


def _jpeg_b64(im) -> str:
    im = im.convert("RGB").resize((FRAME_W, FRAME_H))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def instance_table(mode: str, clips: List[Dict]) -> str:
    if mode != "instances":
        return ""
    rows = [f"{cl['eid']} = {cl['why'][0]} [{mmss(cl['span'][0])}-{mmss(cl['span'][1])}]" for cl in clips]
    return "Instances (one clip each; check them one by one before counting):\n" + "\n".join(rows)


def build_content(q: QIndex, clips: List[Dict], frames: Dict[str, List], question: str, instructions: str,
                  table: str = "") -> List[Dict]:
    content: List[Dict] = [{"type": "text", "text": MAP_HEADER + "\n\n# VIDEO MAP\n" + q.map_text(MAP_CHARS)}]
    content.append({"type": "text", "text": f"\n# EVIDENCE for this question ({len(clips)} clips)"
                                            + (f"\n{table}" if table else "")})
    for cl in clips:
        content.append({"type": "text", "text": clip_text(q, cl)})
        fr = frames.get(cl["eid"]) or []
        if fr:
            content.append({"type": "video_url", "video_url": {
                "url": "data:video/jpeg;base64," + ",".join(_jpeg_b64(im) for _, im in fr)}})
    content.append({"type": "text", "text": f"\n# QUESTION\n{question}\n\n{instructions}"})
    return content


def stated_answer(text: str, letters: str) -> Optional[str]:
    """The option letter a reply commits to: the last "Answer: X", or a bare reply that is only the
    letter or the echoed option ("D", "**B**", "A. 23"). None for a reply without one (cut off)."""
    found = re.findall(r"Answer:\s*\**\s*([A-F])\b", text or "", re.I)
    if found:
        x = found[-1].upper()
        return x if x in letters else None
    m = re.fullmatch(r"\W*([A-F])(?:[.):]\s+.{0,200}|\W*)", (text or "").strip(), re.S)
    return m.group(1) if m and m.group(1) in letters else None


def answer(client: "VLM", q: QIndex, video_path: Optional[str], question: str,
                 options: Optional[List[str]], clips: Optional[List[Dict]], mode: str = "full",
                 answer_mode: str = "reasoning", answer_max_tokens: int = 4096,
                 ledger_max_tokens: int = 1024) -> Dict[str, Any]:
    """-> {answer, reasoning, ledger, frames, stop_reason, usage}.

    With options (multiple choice): ``reasoning`` = free reasoning ending in "Answer: X", then the
    per-option ledger extracted in a second turn; ``direct`` = "Answer: X" only.
    Without options: a free-text answer. Without clips: from the memory map alone."""
    clips = clips or []
    frames = decode_clips(video_path, clips) if clips and video_path else {}
    n_frames = sum(len(v) for v in frames.values())
    posed = format_question(question, options)
    letters = "".join(chr(65 + i) for i in range(len(options or [])))
    client = _Counting(client)
    chat = client.chat

    if not options:
        msgs = [{"role": "user", "content": build_content(q, clips, frames, posed, OPEN_INSTRUCTIONS)}]
        r = chat(msgs, max_tokens=answer_max_tokens, label="answer")
        return {"answer": r["content"], "reasoning": None, "ledger": None, "frames": n_frames,
                "stop_reason": "answered", "usage": client.usage}

    table = instance_table(mode, clips)
    stop, ledger, reasoning = "answered", None, None
    if answer_mode == "reasoning":
        content = build_content(q, clips, frames, posed, REASON_INSTRUCTIONS, table)
        msgs = [{"role": "user", "content": content}]
        r = chat(msgs, max_tokens=answer_max_tokens, label="answer")
        text = r["content"]
        said = stated_answer(text, letters)
        ext = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": EXTRACT_INSTRUCTIONS}]
        try:
            ledger = client.json(ext, answer_schema(letters), max_tokens=ledger_max_tokens, label="ledger")
        except Exception as e:  # noqa: BLE001 - the reasoning's answer stands without a ledger
            ledger = getattr(e, "partial", None) or None
            stop = f"ledger-json-failed: {e}"
        final = said or (ledger or {}).get("answer")
        if not said:
            stop = f"reason-no-answer (finish={r.get('finish_reason')}): " + ("answer from ledger" if final else "none")
        reasoning = text
    elif answer_mode == "direct":
        content = build_content(q, clips, frames, posed, FREE_INSTRUCTIONS, table)
        msgs = [{"role": "user", "content": content}]
        r = chat(msgs, max_tokens=answer_max_tokens, label="answer")
        raw = r["content"]
        final = stated_answer(raw, letters)
        if not final:
            # no answer: the reply looped until max_tokens; ask for the letter in one more turn
            f = chat(msgs + [{"role": "assistant", "content": raw}, {"role": "user", "content": FORCE_ANSWER}],
                           max_tokens=16, label="force")
            final = stated_answer(f["content"], letters)
            stop = f"forced-answer (finish={r.get('finish_reason')})" + ("" if final else ": none")
        reasoning = raw
    else:
        raise ValueError("answer_mode must be reasoning | direct")
    return {"answer": final, "reasoning": reasoning, "ledger": ledger, "frames": n_frames,
            "stop_reason": stop, "usage": client.usage}
