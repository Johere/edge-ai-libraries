# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The memory_construct job: fingerprint -> Phase 0 captions -> Phase 1-3 (okf/build.py) -> memory.

A text-only memory (video "none") takes subtitle windows instead of frame captions; with no
frames, Phase 3 keeps only its code steps.

Every step resumes: captions already in ``captions.jsonl`` are not requested again, and
Phase 1-3 restart from their checkpoints. One job at a time builds a given memory (Redis lock).
"""

import asyncio
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from video_analyzer.core.settings import settings
from video_analyzer.core.summarizer import ModelConfig, VideoSummarizer
from video_analyzer.jobs.runner import JobHandle
from video_analyzer.jobs.schemas import JobEventType
from video_analyzer.memory import fingerprint as F
from video_analyzer.memory.importer import subtitle_chunks
from video_analyzer.memory.okf.build import build_memory
from video_analyzer.memory.okf.captions import chunks_from_records
from video_analyzer.memory.okf.client import OkfClient
from video_analyzer.memory.profile import MemoryProfile, get_profile
from video_analyzer.memory.store import MemoryStore
from video_analyzer.utils.file_utils import download_to_temp
from video_analyzer.utils.logger import logger

LOCK_TTL_S = 120
STAGES = ("caption", "phase1", "phase2", "phase3")
CAPTION_RETRY_DELAYS_S = (10, 60)
# caption errors that come back on every try (the chunk itself cannot be captioned)
DETERMINISTIC_CAPTION_ERRORS = ("Error occurred during frame extraction", "Error: Empty frame input",
                                "Error: request rejected")
GAP_TEXT = "(no caption: this part of the video could not be captioned)"
SUBTITLES_FILE = "subtitles.json"       # parsed subtitles of a text-only memory (written by the API)


def memory_store() -> MemoryStore:
    return MemoryStore(Path(settings.VIDEO_SUMMARY_CACHE) / "memory")


def lock_key(memory_id: str) -> str:
    return f"mvu:memory:lock:{memory_id}"


def building_job_key(memory_id: str) -> str:
    """memory_id -> id of the job building it (lets a second request join that job)."""
    return f"mvu:memory:job:{memory_id}"


async def _hold_lock(redis, key: str, job_id: str) -> None:
    while True:
        await asyncio.sleep(LOCK_TTL_S / 3)
        if await redis.get(key) == job_id:
            await redis.expire(key, LOCK_TTL_S)


def _stage_base(stage: str) -> float:
    """Share of the whole job finished before ``stage`` starts (MEMORY_STAGE_WEIGHTS)."""
    w = settings.MEMORY_STAGE_WEIGHTS
    total = sum(w.get(s, 0) for s in STAGES) or 1.0
    done = 0.0
    for s in STAGES:
        if s == stage:
            break
        done += w.get(s, 0)
    return done / total, w.get(stage, 0) / total


async def construct_body(handle: JobHandle) -> Dict[str, Any]:
    req = handle.request
    store = memory_store()
    profile = get_profile(req["profile"])
    model_cfg = ModelConfig()
    redis = handle.store.redis
    video = req["video"]
    temp_path: Optional[str] = None
    lock_task: Optional[asyncio.Task] = None
    memory_id: Optional[str] = None
    try:
        await handle.set_stage("fingerprint")
        local_path = None if video == "none" else video
        if urlparse(video).scheme in ("http", "https"):
            temp_path = await asyncio.to_thread(download_to_temp, video)
            local_path = temp_path
        fp = req.get("fingerprint") or await asyncio.to_thread(F.video_fingerprint, local_path)
        memory_id = req.get("memory_id") or store.lookup(fp["video_hash"], req["cfg_fp"]) \
            or F.make_memory_id(req.get("name") or video, fp["video_hash"], req["cfg_fp"])
        memory_id = store.register(fp["video_hash"], req["cfg_fp"], memory_id)
        await handle.store.update(handle.job_id, memory_id=memory_id)
        await handle.finish_stage("fingerprint", memory_id=memory_id, video_hash=fp["video_hash"])

        if store.is_complete(memory_id) and not req.get("force_rebuild"):
            store.touch(memory_id)
            return {"memory_id": memory_id, "reused": True, "overview": (store.manifest(memory_id) or {}).get("overview")}

        key = lock_key(memory_id)
        if not await redis.set(key, handle.job_id, nx=True, ex=LOCK_TTL_S) and await redis.get(key) != handle.job_id:
            raise RuntimeError(f"Memory {memory_id} is being built by job {await redis.get(key)}")
        lock_task = asyncio.create_task(_hold_lock(redis, key, handle.job_id))
        await redis.set(building_job_key(memory_id), handle.job_id, ex=settings.JOB_EVENT_TTL_S)

        manifest = store.manifest(memory_id) or {}
        subtitles = json.loads((store.path(memory_id) / SUBTITLES_FILE).read_text()) if video == "none" else None
        if req.get("force_rebuild") and manifest.get("reset_by") != handle.job_id:
            store.reset(memory_id)                  # once per job: a resumed job keeps its progress
            manifest = {}
            if subtitles is not None:
                (store.path(memory_id) / SUBTITLES_FILE).write_text(json.dumps(subtitles, ensure_ascii=False))
        store.create(memory_id, {
            "video": video, "video_name": F.video_name(req.get("name") or video), "video_hash": fp["video_hash"],
            "fingerprint": fp,
            "profile": profile.version, "chunking": req["chunking"], "cfg_fp": req["cfg_fp"],
            "models": {"vlm": model_cfg.VLM_MODEL_NAME, "llm": model_cfg.LLM_MODEL_NAME},
            "source": "subtitles" if subtitles is not None else "construct", "job_id": handle.job_id, "complete": False,
            "reset_by": handle.job_id if req.get("force_rebuild") else manifest.get("reset_by")})

        if subtitles is not None:
            records = await _subtitle_captions(handle, store, memory_id, subtitles, req["chunking"]["chunk_duration"])
        else:
            records = await _captions(handle, store, memory_id, profile, req["chunking"], local_path, model_cfg)
        meta = await _build(handle, store, memory_id, profile, records, local_path, model_cfg)

        store.harden(memory_id)
        overview = (store.read_json(memory_id, "okf/.okf_state.json") or {}).get("overview", "")
        store.update(memory_id, complete=True, completed_at=time.time(), last_access=time.time(), overview=overview,
                     bundle={k: v for k, v in meta["bundle"].items() if k != "lint"},
                     usage=meta.get("usage"), build_seconds=round((await handle.store.get(handle.job_id)).run_seconds, 1),
                     size_bytes=store.size_bytes(memory_id))
        if settings.MEMORY_AUTO_CLEANUP:
            await asyncio.to_thread(store.cleanup, max_count=settings.MEMORY_RETAIN_MAX_COUNT,
                                    max_days=settings.MEMORY_RETAIN_MAX_DAYS, skip=[memory_id])
        gaps = (store.manifest(memory_id) or {}).get("caption_gaps") or []
        return {"memory_id": memory_id, "reused": False, "overview": overview, "captions": len(records),
                "caption_gaps": len(gaps), **meta["bundle"]}
    finally:
        if lock_task is not None:
            lock_task.cancel()
            if await redis.get(lock_key(memory_id)) == handle.job_id:
                await redis.delete(lock_key(memory_id))
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


async def _captions(handle: JobHandle, store: MemoryStore, memory_id: str, profile: MemoryProfile,
                    chunking: Dict[str, Any], video_path: str, model_cfg: ModelConfig) -> List[Dict[str, Any]]:
    """Phase 0: one VLM caption per chunk, appended to captions.jsonl as each finishes."""
    base, weight = _stage_base("caption")
    counts = {"done": 0, "total": 0, "reused": 0}
    started = {"t": None}

    async def report() -> None:
        handle.progress.captions_done, handle.progress.captions_total = counts["done"], counts["total"]
        eta = None
        fresh = counts["done"] - counts["reused"]
        if started["t"] and fresh > 0:
            eta = (time.time() - started["t"]) / fresh * (counts["total"] - counts["done"])
        frac = counts["done"] / counts["total"] if counts["total"] else 0.0
        await handle.report(phase_done=counts["done"], phase_total=counts["total"],
                            overall_pct=100 * (base + weight * frac), eta_s=eta)

    async def on_event(event_type: str, data: Dict[str, Any]) -> None:
        if event_type == "stage_started" and data["stage"] == "caption":
            counts["total"] = data["total"]
            started["t"] = time.time()
            await handle.set_stage("caption", total=data["total"], prefilled=data.get("prefilled", 0))
            await report()
        elif event_type == "chunk_caption":
            if data["text"] and not str(data["text"]).startswith("Error"):
                store.append_caption(memory_id, data)
                counts["done"] += 1
            await handle.emit(JobEventType.CHUNK_CAPTION, data)
            await report()

    summarizer = await asyncio.to_thread(
        VideoSummarizer,
        task=profile.caption_task,
        video_path=video_path,
        method=profile.caption_method,
        levels=2,
        level_sizes=[1, -1],                    # level 0 only matters; the root is never summarized
        vlm_model_name=model_cfg.VLM_MODEL_NAME,
        llm_model_name=model_cfg.LLM_MODEL_NAME,
        vlm_base_url=model_cfg.VLM_BASE_URL,
        llm_base_url=model_cfg.LLM_BASE_URL,
        vlm_api_key=model_cfg.VLM_API_KEY,
        llm_api_key=model_cfg.LLM_API_KEY,
        on_event=on_event,
        **chunking,
    )
    summarizer.vlm.max_tokens = profile.caption_max_tokens
    counts["reused"] = counts["done"] = summarizer.apply_prefilled_captions(store.captions(memory_id))
    if counts["reused"]:
        await handle.emit(JobEventType.LOG, {"level": "INFO",
                                             "msg": f"Reusing {counts['reused']} chunk captions from earlier attempts"})
    await summarizer.caption_micro_chunks()

    def failed() -> List[Any]:
        return [c for c in summarizer.chunklist_dict[0] if not c.desc or str(c.desc).startswith("Error")]

    # transient failures (endpoint down, timeouts) get more tries, then the job fails and a resume
    # requests only the missing captions (the others are in captions.jsonl). A chunk that cannot be
    # captioned at all (no decodable frames, request rejected) is left as a gap: retrying cannot help.
    for delay in CAPTION_RETRY_DELAYS_S:
        transient = [c for c in failed() if not is_deterministic_error(c.desc)]
        if not transient:
            break
        logger.warning("Retrying %d failed chunk captions in %ds", len(transient), delay)
        await asyncio.sleep(delay)
        await asyncio.gather(*(summarizer._caption_micro_chunk(c) for c in transient))
    chunks = summarizer.chunklist_dict[0]
    transient = [c for c in failed() if not is_deterministic_error(c.desc)]
    if transient:
        raise RuntimeError(f"{len(transient)} of {len(chunks)} chunk captions failed; "
                           "check the VLM endpoint and resume the job")
    gaps = [{"chunk_id": c.id, "start": c.time_st, "end": c.time_end, "reason": str(c.desc or "empty caption")}
            for c in failed()]
    if len(gaps) == len(chunks):
        raise RuntimeError(f"No chunk could be captioned ({gaps[0]['reason']})")
    if gaps:
        msg = (f"{len(gaps)} of {len(chunks)} chunks could not be captioned and are left as gaps: "
               + ", ".join(f"{g['start']:.0f}-{g['end']:.0f}s" for g in gaps[:10]))
        logger.warning(msg)
        await handle.emit(JobEventType.LOG, {"level": "WARNING", "msg": msg})
    await handle.finish_stage("caption", gaps=len(gaps))

    gap_ids = {g["chunk_id"] for g in gaps}
    records = [{"chunk_id": c.id, "start": c.time_st, "end": c.time_end,
                "text": GAP_TEXT if c.id in gap_ids else c.desc} for c in chunks]
    stages = (store.manifest(memory_id) or {}).get("stages", {})
    store.update(memory_id, video_duration=summarizer.length, caption_gaps=gaps,
                 stages=stages | {"caption": {"chunks": len(records), "reused": counts["reused"], "gaps": len(gaps)}})
    return records


def is_deterministic_error(caption: Optional[str]) -> bool:
    return bool(caption) and str(caption).startswith(DETERMINISTIC_CAPTION_ERRORS)


async def _subtitle_captions(handle: JobHandle, store: MemoryStore, memory_id: str, subtitles: List[Dict[str, Any]],
                             chunk_s: float) -> List[Dict[str, Any]]:
    """Phase 0 of a text-only memory: subtitle windows instead of frame captions (no model calls)."""
    chunks = subtitle_chunks(subtitles, chunk_s)
    await handle.set_stage("caption", total=len(chunks), prefilled=0)
    records = [{"chunk_id": c.id, "start": c.start, "end": c.end, "text": c.text} for c in chunks]
    have = store.captions(memory_id)
    for r in records:
        if r["chunk_id"] not in have:
            store.append_caption(memory_id, r)
        await handle.emit(JobEventType.CHUNK_CAPTION, r)
    handle.progress.captions_done = handle.progress.captions_total = len(records)
    await handle.finish_stage("caption")
    base, weight = _stage_base("caption")
    await handle.report(phase_done=len(records), phase_total=len(records), overall_pct=100 * (base + weight))
    stages = (store.manifest(memory_id) or {}).get("stages", {})
    store.update(memory_id, video_duration=chunks[-1].end,
                 stages=stages | {"caption": {"chunks": len(records), "source": "subtitles"}})
    return records


async def _build(handle: JobHandle, store: MemoryStore, memory_id: str, profile: MemoryProfile,
                 records: List[Dict[str, Any]], video_path: str, model_cfg: ModelConfig) -> Dict[str, Any]:
    """Phase 1-3 on the captions (dev repo build_video), checkpointed in the memory directory."""
    chunks = chunks_from_records(records)
    durations = [c.end - c.start for c in chunks if c.end > c.start]
    avg_chunk_s = sum(durations) / len(durations) if durations else 60.0
    cfg = profile.build_config(avg_chunk_s)

    def client(base_url: str, model: str, api_key: str) -> OkfClient:
        return OkfClient(base_url, model, api_key=api_key, timeout=cfg.timeout, max_retries=settings.MODEL_MAX_RETRIES,
                         thinking=cfg.thinking, max_concurrency=cfg.max_concurrency)

    text_client = client(model_cfg.LLM_BASE_URL, model_cfg.LLM_MODEL_NAME, model_cfg.LLM_API_KEY)
    same_model = (model_cfg.VLM_BASE_URL, model_cfg.VLM_MODEL_NAME) == (model_cfg.LLM_BASE_URL, model_cfg.LLM_MODEL_NAME)
    vision_client = None if same_model else client(model_cfg.VLM_BASE_URL, model_cfg.VLM_MODEL_NAME, model_cfg.VLM_API_KEY)
    # Phase 1 windows are sized from the context window: use the served one, not the profile default
    context_len = settings.MODEL_SERVING_CONTEXT_LEN or await text_client.max_model_len()
    if context_len:
        cfg = replace(cfg, context_len=context_len)
    else:
        logger.warning(f"Memory {memory_id}: model context window unknown, assuming {cfg.context_len} "
                       "(set MODEL_SERVING_CONTEXT_LEN to the served max_model_len)")

    async def on_stage(stage: str, event: str, details: Dict) -> None:
        base, weight = _stage_base(stage)
        if event == "started":
            await handle.set_stage(stage, **details)
            await handle.report(phase_done=0, phase_total=1, overall_pct=100 * base)
        else:
            await handle.finish_stage(stage, **details)
            await handle.report(phase_done=1, phase_total=1, overall_pct=100 * (base + weight))
            stages = (store.manifest(memory_id) or {}).get("stages", {})
            store.update(memory_id, stages=stages | {stage: details})

    log_path = str(store.path(memory_id) / "build.log") if settings.MEMORY_BUILD_LOG else None
    return await build_memory(text_client, vision_client=vision_client, video_id=memory_id, chunks=chunks,
                              video_path=video_path, work_dir=store.path(memory_id), cfg=cfg,
                              unit_s=profile.query_unit_s(avg_chunk_s), log_path=log_path, on_stage=on_stage)
