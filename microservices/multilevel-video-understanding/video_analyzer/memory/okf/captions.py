# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Phase 0: caption CSV -> chunk list, timestamps, context windows.

Chunks are the shared 60 s caption grid (`chunk_id, level, start time, end
time, model raw answer`). "Error: ..." rows (failed captioning, out-of-range
tail rows) keep their slot with empty text so chunk ids stay aligned.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from typing import List, Sequence

csv.field_size_limit(10 ** 9)


@dataclass
class Chunk:
    id: int
    start: float
    end: float
    text: str


def load_captions(path) -> List[Chunk]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        text = (r.get("model raw answer") or "").strip()
        if text.startswith("Error:"):
            text = ""
        out.append(Chunk(int(r["chunk_id"]), float(r["start time"]), float(r["end time"]), text))
    out.sort(key=lambda c: c.id)
    return out


def mmss(t: float) -> str:
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_time(x) -> float:
    """Seconds from a number or "m:ss" / "h:mm:ss" string."""
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return float(s)
    parts = [float(p) for p in s.split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def fmt_chunk(c: Chunk) -> str:
    body = re.sub(r"\s*\n\s*", " ", c.text) or "(no caption)"
    return f"[c{c.id} {mmss(c.start)}-{mmss(c.end)}] {body}"


def fmt_chunks(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(fmt_chunk(c) for c in chunks)


def windows(chunks: List[Chunk], total_tokens: int, budget: int, overlap: int = 2) -> List[List[Chunk]]:
    """One window if `total_tokens` fits `budget`, else contiguous windows of
    roughly equal size (token share estimated from characters) whose
    neighbours share `overlap` chunks."""
    if total_tokens <= budget or len(chunks) <= 2 * overlap + 1:
        return [list(chunks)]
    chars = [max(1, len(fmt_chunk(c))) for c in chunks]
    per_char = total_tokens / sum(chars)
    n_win = -(-total_tokens // budget)                 # ceil
    target = total_tokens / n_win
    out, cur, cur_tok = [], [], 0.0
    i = 0
    while i < len(chunks):
        cur.append(chunks[i])
        cur_tok += chars[i] * per_char
        if cur_tok >= target and len(out) < n_win - 1 and i < len(chunks) - 1:
            out.append(cur)
            back = max(0, i + 1 - overlap)
            cur = list(chunks[back:i + 1])
            cur_tok = sum(chars[j] for j in range(back, i + 1)) * per_char
        i += 1
    out.append(cur)
    return out


def chunks_from_records(records) -> List[Chunk]:
    """Service counterpart of `load_captions`: [{chunk_id, start, end, text}] -> chunks,
    with the same "Error: ..." rule (the slot stays, the text is dropped)."""
    out = []
    for r in records:
        text = (r.get("text") or "").strip()
        if text.startswith("Error:"):
            text = ""
        out.append(Chunk(int(r["chunk_id"]), float(r["start"]), float(r["end"]), text))
    out.sort(key=lambda c: c.id)
    return out
