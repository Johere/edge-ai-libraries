# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Frames and entity merge for Phase 3 (entity repair). The dev repo's agent Toolbox is not ported."""

from __future__ import annotations

import base64
import io
from typing import Dict, List

from video_analyzer.memory.okf.state import Entity, VideoState


def decode_at(video_path: str, times: List[float]) -> List[tuple]:
    """[(t, PIL image)] for the timestamps that decode. Each frame keeps its own time:
    sampling n frames and labelling them by position mislabels every frame after a
    failed decode. (decord here; the dev repo seeks with cv2 - same frame index rule.)"""
    from decord import VideoReader, cpu
    from PIL import Image
    vr = VideoReader(video_path, ctx=cpu(0))
    fps = vr.get_avg_fps() or 1.0
    total = len(vr)
    out = []
    for t in times:
        idx = int(round(t * fps))
        if total:
            idx = max(0, min(idx, total - 1))
        try:
            out.append((t, Image.fromarray(vr[idx].asnumpy())))
        except Exception:                 # undecodable frame: skip it, keep the others' times
            continue
    return out


def image_part(im, width: int) -> Dict:
    im = im.convert("RGB")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def merge_into(st: VideoState, k: Entity, d: Entity, name: str = "") -> None:
    """Fold entity `d` into `k`: roles, mentions, presence, places, relation ends,
    descriptors, wardrobe; `d` is removed."""
    sw = lambda xs: list(dict.fromkeys(k.id if x == d.id else x for x in xs))  # noqa: E731
    for ev in st.events:
        ev.who, ev.with_ = sw(ev.who), sw(ev.with_)
        ev.with_ = [x for x in ev.with_ if x not in ev.who]
        if ev.where == d.id:
            ev.where = k.id
        for m in ev.mentions:
            if m.get("id") == d.id:
                m["id"] = k.id
    for s in st.scenes:
        s.present = sw(s.present)
        if s.place == d.id:
            s.place = k.id
    for r in st.relations:
        r.src = k.id if r.src == d.id else r.src
        r.dst = k.id if r.dst == d.id else r.dst
    st.relations = [r for r in st.relations if r.src != r.dst]
    if d.name_source and d.name != k.name:
        k.aliases.append(d.name)
    k.aliases = list(dict.fromkeys(a for a in k.aliases if a != k.name))
    k.descriptors.extend(d.descriptors)
    k.wardrobe = sorted(k.wardrobe + d.wardrobe, key=lambda o: o.start)
    k.name_source = k.name_source or d.name_source
    k.identity = k.identity or d.identity
    k.appearance = k.appearance or d.appearance
    k.role = k.role or d.role
    k.looks = k.looks + d.looks
    if name:
        k.name = name
    st.entities = [e for e in st.entities if e.id != d.id]
