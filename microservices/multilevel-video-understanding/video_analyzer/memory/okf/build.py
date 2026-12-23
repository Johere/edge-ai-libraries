# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Captions -> skeleton (Phase 1) -> events (Phase 2) -> entity repair from frames (Phase 3) -> memory.

Each phase checkpoints ``<work>/state.<phase>.json``; a rerun resumes from the last
checkpoint. Same phases, checkpoints and knobs as the dev repo's ``build_video`` with the
validated settings; earlier pipeline variants and the Markdown bundle are not ported.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional

from video_analyzer.memory.okf.captions import Chunk
from video_analyzer.memory.okf.client import OkfClient, VideoClient, usage_since
from video_analyzer.memory.okf.entity_repair import RepairConfig, run_repair
from video_analyzer.memory.okf.phases import build_skeleton, dedupe_relations, extract_events
from video_analyzer.memory.okf.render import UNIT_S, write_memory
from video_analyzer.memory.okf.state import VideoState, repair
from video_analyzer.memory.okf.ocr import auto_ocr

# (stage, "started" | "finished", details) -> awaitable; used for job progress
StageCallback = Callable[[str, str, Dict], Awaitable[None]]


@dataclass
class BuildConfig:
    """Build settings, flattened from the dev repo's build config (serving.*, phase1.*,
    phase2.* -> phase2_*, phase3.* -> phase3_*). Defaults are the validated values."""
    # serving
    context_len: int = 65536          # fallback when the served max_model_len is unknown
    context_frac: float = 0.8
    output_reserve: int = 16384
    max_concurrency: int = 64
    timeout: float = 3600.0
    thinking: bool = False
    # phase 1: skeleton from all captions
    window_overlap: int = 2
    phase1_max_tokens: int = 16384
    # phase 2: events, one call per scene (long scenes in windows)
    phase2_enabled: bool = True
    phase2_concurrency: int = 8
    phase2_max_tokens: int = 12288
    phase2_new_entity_min_refs: int = 2
    phase2_auto_object_min_refs: int = 3
    phase2_auto_object_min_scenes: int = 2
    phase2_scene_window_chunks: int = 8
    phase2_new_person_min_scenes: int = 2
    # phase 3: entity repair from frames
    phase3_enabled: bool = True
    phase3_max_identity_calls: int = 20
    phase3_max_cluster: int = 5
    phase3_moments_per_entity: int = 4
    phase3_key_batch: int = 4
    phase3_key_min_events: int = 3
    phase3_max_outfit_looks: int = 8
    phase3_rename: bool = True
    multimodal: bool = True
    look_width: int = 448

    @property
    def window_budget(self) -> int:
        return int(self.context_frac * self.context_len) - self.output_reserve


async def build_memory(client: OkfClient, *, video_id: str, chunks: List[Chunk], video_path: Optional[str],
                       work_dir, cfg: BuildConfig, unit_s: float = UNIT_S, log_path: Optional[str] = None,
                       on_stage: Optional[StageCallback] = None, vision_client: Optional[OkfClient] = None) -> Dict:
    """Build the memory of one video from its captions. Writes checkpoints and
    ``<work_dir>/okf/.okf_{state,query_index,meta}.json``; returns the build meta.

    ``client`` serves the text phases (1, 2); ``vision_client`` the frame looks of Phase 3
    (defaults to ``client``; the dev repo serves both from one model)."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    meta_path = work / "meta.json"
    meta: Dict = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"video_id": video_id, "config": cfg.__dict__ | {"window_budget": cfg.window_budget}})
    t0 = time.time()
    duration = chunks[-1].end
    sep = "=" * 60
    vision_base = vision_client or client
    client = VideoClient(client, log_path or os.devnull, header=(
        f"{sep}\n[Build] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\nVideo file: {video_path or '-'}\n"
        f"Video ID: {video_id}\nCaptions: {len(chunks)} chunks, {duration:.0f}s\n"
        f"Endpoint: {client.base_url}  model: {client.model}\n"
        f"Config: {json.dumps(cfg.__dict__)} window_budget={cfg.window_budget}\n{sep}"))
    p_sk, p_ev, p_ag = work / "state.skeleton.json", work / "state.events.json", work / "state.agent.json"
    initial_usage = meta.get("usage", {})
    initial_seconds = meta.get("seconds", 0)
    invocation_start = client.usage_snapshot()

    async def stage(name: str, event: str, details: Optional[Dict] = None) -> None:
        if on_stage is not None:
            await on_stage(name, event, details or {})

    def checkpoint_meta() -> None:
        meta["usage"] = _add_usage(initial_usage, usage_since(client, invocation_start))
        meta["seconds"] = round(initial_seconds + time.time() - t0, 1)
        _atomic_json(meta_path, meta)

    def record_phase(key: str, stats: Dict, started: float, before: Dict) -> None:
        previous = meta.get(key, {})
        meta[key] = stats | {
            "seconds": round(previous.get("seconds", 0) + time.time() - started, 1),
            "usage": _add_usage(previous.get("usage", {}), usage_since(client, before))}
        checkpoint_meta()

    # Phase 1 ---------------------------------------------------------------------------------
    if p_sk.exists():
        state = VideoState.load(p_sk)
        client.note(f"\n[Phase 1] resumed from {p_sk}")
        await stage("phase1", "finished", {"resumed": True})
    else:
        await stage("phase1", "started")
        client.note(f"\n{sep}\n[Phase 1] skeleton from all captions\n{sep}")
        t = time.time()
        before = client.usage_snapshot()
        state, m = await build_skeleton(client, chunks, video_id=video_id, media_root=video_path or "",
                                        duration=duration, budget=cfg.window_budget,
                                        overlap=cfg.window_overlap, max_tokens=cfg.phase1_max_tokens)
        state.save(p_sk)
        record_phase("skeleton", m, t, before)
        await stage("phase1", "finished", {"chapters": len(state.chapters), "scenes": len(state.scenes),
                                           "entities": len(state.entities)})

    # Phase 2 ---------------------------------------------------------------------------------
    if not cfg.phase2_enabled:
        meta.setdefault("events", {"seconds": 0, "usage": _add_usage({}, {}), "disabled": True})
    elif p_ev.exists():
        state = VideoState.load(p_ev)
        client.note(f"\n[Phase 2] resumed from {p_ev}")
        await stage("phase2", "finished", {"resumed": True})
    else:
        await stage("phase2", "started", {"scenes": len(state.scenes)})
        client.note(f"\n{sep}\n[Phase 2] events for {len(state.scenes)} scenes\n{sep}")
        t = time.time()
        before = client.usage_snapshot()
        m = await extract_events(client, state, chunks, concurrency=cfg.phase2_concurrency,
                                 window_chunks=cfg.phase2_scene_window_chunks,
                                 new_person_min_scenes=cfg.phase2_new_person_min_scenes,
                                 max_tokens=cfg.phase2_max_tokens,
                                 new_entity_min_refs=cfg.phase2_new_entity_min_refs,
                                 auto_object_min_refs=cfg.phase2_auto_object_min_refs,
                                 auto_object_min_scenes=cfg.phase2_auto_object_min_scenes)
        state.save(p_ev)
        record_phase("events", m, t, before)
        await stage("phase2", "finished", {"events": len(state.events), "entities": len(state.entities),
                                           "relations": len(state.relations), "parts_failed": m.get("parts_failed")})

    # Phase 3 ---------------------------------------------------------------------------------
    if cfg.phase3_enabled:
        if p_ag.exists():
            state = VideoState.load(p_ag)
            client.note(f"\n[Phase 3] resumed from {p_ag}")
            await stage("phase3", "finished", {"resumed": True})
        else:
            await stage("phase3", "started", {"multimodal": cfg.multimodal and bool(video_path)})
            t = time.time()
            before = client.usage_snapshot()
            auto = auto_ocr(state, chunks)        # mechanical OCR fixes first
            if auto:
                repair(state)
            client.note(f"\n{sep}\n[Phase 3] entity repair from frames (multimodal={cfg.multimodal})\n{sep}")
            rcfg = RepairConfig(max_identity_calls=cfg.phase3_max_identity_calls,
                                max_cluster=cfg.phase3_max_cluster,
                                moments_per_entity=cfg.phase3_moments_per_entity,
                                key_batch=cfg.phase3_key_batch, key_min_events=cfg.phase3_key_min_events,
                                max_outfit_looks=cfg.phase3_max_outfit_looks, width=cfg.look_width,
                                rename=cfg.phase3_rename)
            look_client = client if vision_base is client.base else VideoClient(vision_base, log_path or os.devnull)
            stats = await run_repair(look_client, state, video_path, rcfg,
                                     multimodal=cfg.multimodal and bool(video_path))
            if look_client is not client:          # count the looks in this video's usage
                client.tok_in += look_client.tok_in
                client.tok_out += look_client.tok_out
                client.calls += look_client.calls
                client.tok_cached += look_client.tok_cached
                client.cache_unknown_calls += look_client.cache_unknown_calls
            stats["edits"] = len(stats["merged"]) + stats.get("outfit_merged", 0)
            stats["auto_ocr"] = auto
            state.save(p_ag)
            record_phase("agent", stats, t, before)
            await stage("phase3", "finished", {"merged": len(stats["merged"]), "edits": stats["edits"]})
    else:
        meta.setdefault("agent", {"seconds": 0, "steps": 0, "usage": _add_usage({}, {}), "disabled": True})

    # Render ----------------------------------------------------------------------------------
    meta["final_relations_deduped"] = dedupe_relations(state)
    meta["final_repair"] = repair(state)
    checkpoint_meta()
    meta["bundle"] = write_memory(state, work / "okf", captions=chunks, unit_s=unit_s)
    checkpoint_meta()
    _atomic_json(work / "okf" / ".okf_meta.json", meta | {"schema_version": 1})
    return meta


def _add_usage(old: Dict, new: Dict) -> Dict:
    """Accumulate measured usage without turning historic cache gaps into 0."""
    result = {k: old.get(k, 0) + new.get(k, 0) for k in ("tok_in", "tok_out", "llm_calls")}
    unknown = any(u.get("tok_cached") is None and (u.get("llm_calls", 0) or u.get("tok_in", 0))
                  for u in (old, new))
    result["tok_cached"] = None if unknown else sum(u.get("tok_cached") or 0 for u in (old, new))
    result["cached_percent"] = (100 * result["tok_cached"] / result["tok_in"]
                                if result["tok_cached"] is not None and result["tok_in"] else None)
    return result


def _atomic_json(path: Path, value: Dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)
