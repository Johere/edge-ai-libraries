# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Long-video memory: construct (async job, cached by video content), import, inspect, pin, delete."""

import asyncio
import io
import json
import os
import time
import zipfile
from typing import List, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from fastapi.responses import JSONResponse, Response

from video_analyzer.api.deps import get_job_backend
from video_analyzer.core.summarizer import ModelConfig
from video_analyzer.core.settings import settings
from video_analyzer.jobs.backend import JobBackend
from video_analyzer.jobs.schemas import JobStatus, JobType
from video_analyzer.memory import fingerprint as F
from video_analyzer.memory.construct import SUBTITLES_FILE, building_job_key, lock_key, memory_store
from video_analyzer.memory.importer import content_hash, parse_state
from video_analyzer.memory.okf.render import write_memory
from video_analyzer.memory.profile import get_profile, resolve_chunking
from video_analyzer.memory.schemas import (
    CaptionsPage,
    MemoryClearResponse,
    MemoryConstructRequest,
    MemoryConstructResponse,
    MemoryImportRequest,
    MemoryInfo,
    MemoryListResponse,
    MemoryPatchRequest,
)
from video_analyzer.schemas.summarization import ErrorResponse
from video_analyzer.utils.file_utils import validate_video_path
from video_analyzer.utils.subtitle_utils import load_subtitles
from video_analyzer.utils.logger import logger

router = APIRouter(tags=["Memory API"])

MemoryIdPath = Path(..., pattern=F.MEMORY_ID_PATTERN.pattern, description="Memory id (<video name>-<video hash>-<config>)")


def _error(code: int, message: str, details: str) -> HTTPException:
    return HTTPException(status_code=code, detail=ErrorResponse(error_message=message, details=details).model_dump())


def _manifest_or_404(memory_id: str) -> dict:
    manifest = memory_store().manifest(memory_id)
    if manifest is None:
        raise _error(status.HTTP_404_NOT_FOUND, "Memory not found", f"No memory with id {memory_id}")
    return manifest


async def _cached_fingerprint(backend: JobBackend, path: str) -> dict:
    """Fingerprint of a local file, cached in Redis by (path, size, mtime) to skip decoding."""
    st = os.stat(path)
    key = f"mvu:fp:v{F.FINGERPRINT_VERSION}:{os.path.realpath(path)}:{st.st_size}:{int(st.st_mtime)}"
    cached = await backend.redis.get(key)
    if cached:
        return json.loads(cached)
    fp = await asyncio.to_thread(F.video_fingerprint, path)
    await backend.redis.set(key, json.dumps(fp), ex=30 * 86400)
    return fp


async def _active_job(backend: JobBackend, memory_id: str) -> Optional[str]:
    job_id = await backend.redis.get(building_job_key(memory_id))
    if job_id:
        info = await backend.store.get(job_id)
        if info is not None and not info.status.is_terminal:
            return job_id
    return None


@router.post(
    "/memory",
    response_model=MemoryConstructResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={200: {"model": MemoryConstructResponse, "description": "Memory already exists"},
               400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 507: {"model": ErrorResponse}},
    summary="Construct the memory of a video (async job; reused when the video was seen before)",
)
async def construct_memory(request: MemoryConstructRequest, backend: JobBackend = Depends(get_job_backend)):
    try:
        profile = get_profile(request.profile)
    except KeyError as e:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid profile", str(e))
    subtitles = None
    if not request.video or request.video.lower() == "none":
        subtitles, chunking, name = await _subtitle_source(request, profile)
        video = "none"
    else:
        if request.video_subtitles:
            raise _error(status.HTTP_400_BAD_REQUEST, "Invalid request",
                         "video_subtitles builds a text-only memory: use it with video=\"none\" "
                         "(frame captions of this profile do not take subtitles)")
        chunking, unknown = resolve_chunking(profile, request.processor_kwargs)
        if unknown:
            raise _error(status.HTTP_400_BAD_REQUEST, "Invalid processor_kwargs",
                         f"Memory construction accepts chunking parameters only; unknown: {unknown}")
        video = validate_video_path(request.video)
        name = video
    store = memory_store()
    if store.free_gb() < settings.MEMORY_MIN_FREE_GB:
        raise _error(status.HTTP_507_INSUFFICIENT_STORAGE, "Not enough disk space",
                     f"Less than {settings.MEMORY_MIN_FREE_GB} GB free for memories; delete some memories first")

    model_cfg = ModelConfig()
    cfg_fp = F.config_fingerprint(profile.version, chunking, model_cfg.VLM_MODEL_NAME, model_cfg.LLM_MODEL_NAME)
    job_request = {"video": video, "profile": profile.version, "chunking": chunking, "cfg_fp": cfg_fp,
                   "force_rebuild": request.force_rebuild}

    memory_id = None
    if urlparse(video).scheme not in ("http", "https"):
        if subtitles is not None:
            fp = {"video_hash": content_hash([[s["start"], s["end"], s["text"]] for s in subtitles]),
                  "subtitles": len(subtitles), "duration": max(float(s["end"]) for s in subtitles)}
        else:
            fp = await _cached_fingerprint(backend, video)
        memory_id = store.lookup(fp["video_hash"], cfg_fp) or F.make_memory_id(name, fp["video_hash"], cfg_fp)
        if store.is_complete(memory_id) and not request.force_rebuild:
            old = (store.manifest(memory_id) or {}).get("video")
            if subtitles is None and old != video and not (old and os.path.exists(old)):
                store.update(memory_id, video=video)   # the first video is gone (e.g. a deleted upload)
            return JSONResponse(status_code=status.HTTP_200_OK, content=MemoryConstructResponse(
                status="ready", memory_id=memory_id, overview=(store.manifest(memory_id) or {}).get("overview")).model_dump())
        job_id = await _active_job(backend, memory_id)
        if job_id:
            info = await backend.store.get(job_id)
            return MemoryConstructResponse(status=info.status.value, memory_id=memory_id, job_id=job_id)
        job_request |= {"fingerprint": fp, "memory_id": memory_id, "name": name}
        if subtitles is not None:                   # large: kept on disk, not in the job request
            store.create(memory_id, {"video": "none", "source": "subtitles"})
            path = store.path(memory_id) / SUBTITLES_FILE
            path.write_text(json.dumps(subtitles, ensure_ascii=False), encoding="utf-8")
            os.chmod(path, 0o600)

    info = await backend.store.create(JobType.MEMORY_CONSTRUCT, job_request, memory_id=memory_id)
    if memory_id:
        # claim the memory for this job; a concurrent request that got here first wins
        if not await backend.redis.set(building_job_key(memory_id), info.job_id, nx=True, ex=settings.JOB_EVENT_TTL_S):
            other = await _active_job(backend, memory_id)
            if other:
                await backend.store.finish(info.job_id, JobStatus.CANCELLED, error=f"Joined job {other}")
                return MemoryConstructResponse(status="queued", memory_id=memory_id, job_id=other)
            await backend.redis.set(building_job_key(memory_id), info.job_id, ex=settings.JOB_EVENT_TTL_S)
    await backend.enqueue(info.job_id, JobType.MEMORY_CONSTRUCT, attempt=1)
    logger.info("Submitted memory construction job %s (memory %s)", info.job_id, memory_id or "from URL")
    return MemoryConstructResponse(status="queued", memory_id=memory_id, job_id=info.job_id)


async def _subtitle_source(request: MemoryConstructRequest, profile):
    """Text-only build: the parsed subtitles, the chunking (subtitle windows) and a readable name."""
    if not request.video_subtitles:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid request", "Either video or video_subtitles must be provided")
    unknown = sorted(set(request.processor_kwargs) - {"chunk_duration"})
    if unknown:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid processor_kwargs",
                     f"A text-only memory accepts chunk_duration only; unknown: {unknown}")
    chunk_s = float(request.processor_kwargs.get("chunk_duration", profile.default_chunking["chunk_duration"]))
    if chunk_s <= 0:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid processor_kwargs", "chunk_duration must be > 0")
    try:
        subtitles = await asyncio.to_thread(load_subtitles, request.video_subtitles, settings.MAX_SUBTITLE_BYTES)
    except Exception as e:  # noqa: BLE001 - any parse / download / size error is the request's fault
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid video_subtitles", str(e))
    if not subtitles:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid video_subtitles", "No subtitle entries")
    src = request.video_subtitles.get("path") or request.video_subtitles.get("url") or "subtitles"
    return subtitles, {"chunking_method": "subtitles", "chunk_duration": chunk_s}, src


@router.post(
    "/memory/import",
    response_model=MemoryConstructResponse,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 413: {"model": ErrorResponse}},
    summary="Register a finished memory (state) built elsewhere",
)
async def import_memory(request: MemoryImportRequest) -> MemoryConstructResponse:
    try:
        profile = get_profile(request.profile)
    except KeyError as e:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid profile", str(e))
    size_mb = len(json.dumps(request.state, ensure_ascii=False).encode()) / 1024 ** 2
    if size_mb > settings.MEMORY_IMPORT_MAX_MB:
        raise _error(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Memory too large",
                     f"{size_mb:.1f} MB > MEMORY_IMPORT_MAX_MB={settings.MEMORY_IMPORT_MAX_MB}")
    video = validate_video_path(request.video) if request.video else "none"
    store = memory_store()
    if store.free_gb() < settings.MEMORY_MIN_FREE_GB:
        raise _error(status.HTTP_507_INSUFFICIENT_STORAGE, "Not enough disk space",
                     f"Less than {settings.MEMORY_MIN_FREE_GB} GB free for memories; delete some memories first")
    content = {k: v for k, v in request.state.items() if k not in ("video_id", "media_root", "provenance")}
    cfg_fp = F.config_fingerprint(profile.version, {"source": "import"}, "", "")
    memory_id = F.make_memory_id(request.name, content_hash([content, video]), cfg_fp)
    state, problems = parse_state(content, memory_id, video)
    if problems:
        raise _error(status.HTTP_400_BAD_REQUEST, "Invalid memory state", "; ".join(problems))
    if store.manifest(memory_id) is not None:
        if not request.overwrite:
            raise _error(status.HTTP_409_CONFLICT, "Memory exists",
                         f"Memory {memory_id} already exists; pass overwrite=true to replace it")
        store.reset(memory_id)
    store.register(memory_id.rsplit("-", 2)[1], cfg_fp, memory_id)
    store.create(memory_id, {"video": video, "video_name": request.name, "profile": profile.version,
                             "chunking": {"source": "import"}, "cfg_fp": cfg_fp, "source": "import",
                             "video_duration": state.duration, "overview": state.overview, "complete": False})
    bundle = await asyncio.to_thread(write_memory, state, store.path(memory_id) / "okf")
    store.harden(memory_id)
    store.update(memory_id, complete=True, completed_at=time.time(),
                 bundle={k: v for k, v in bundle.items() if k != "lint"}, size_bytes=store.size_bytes(memory_id))
    logger.info("Imported memory %s", memory_id)
    return MemoryConstructResponse(status="ready", memory_id=memory_id, overview=state.overview)


def _with_overview(m: dict) -> dict:
    """Memories completed before the manifest kept the overview: read it from the state once."""
    if m.get("complete") and "overview" not in m:
        store = memory_store()
        m = store.update(m["memory_id"], overview=(store.read_json(m["memory_id"], "okf/.okf_state.json") or {}).get("overview", ""))
    return m


@router.get("/memory", response_model=MemoryListResponse, summary="List memories")
async def list_memories() -> MemoryListResponse:
    return MemoryListResponse(memories=[MemoryInfo(**_with_overview(m)) for m in memory_store().list()])


EXPORT_FILES = (("manifest.json", "manifest.json"), ("okf/.okf_state.json", "state.json"), ("captions.jsonl", "captions.jsonl"))


@router.get("/memory/export", response_class=Response, summary="Download memories as a zip",
            responses={200: {"content": {"application/zip": {}}}, 404: {"model": ErrorResponse}})
async def export_memories(ids: List[str] = Query(..., description="Memory ids (repeat the parameter)")) -> Response:
    """One folder per memory: manifest.json, state.json (as GET .../state; importable with
    POST /v1/memory/import or scripts/helpers/import_memories.py) and captions.jsonl."""
    store = memory_store()
    for memory_id in ids:
        if not F.MEMORY_ID_PATTERN.match(memory_id) or not store.is_complete(memory_id):
            raise _error(status.HTTP_404_NOT_FOUND, "Memory not found", f"No complete memory with id {memory_id}")

    def build() -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for memory_id in ids:
                for src, name in EXPORT_FILES:
                    path = store.path(memory_id) / src
                    if path.is_file():
                        z.write(path, f"{memory_id}/{name}")
        return buf.getvalue()

    data = await asyncio.to_thread(build)
    name = ids[0] if len(ids) == 1 else f"memories-{len(ids)}"
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})


@router.get("/memory/{memory_id}", response_model=MemoryInfo, summary="Memory metadata and build stages")
async def get_memory(memory_id: str = MemoryIdPath) -> MemoryInfo:
    return MemoryInfo(**_with_overview(_manifest_or_404(memory_id)))


@router.get("/memory/{memory_id}/captions", response_model=CaptionsPage,
            summary="Chunk captions of a memory (also while it is being built)")
async def get_memory_captions(
    memory_id: str = MemoryIdPath,
    since: int = Query(-1, description="Return chunks with id > since"),
    limit: int = Query(200, ge=1, le=2000),
) -> CaptionsPage:
    manifest = _manifest_or_404(memory_id)
    caps = memory_store().captions(memory_id)
    ids = sorted(i for i in caps if i > since)
    page = ids[:limit]
    return CaptionsPage(captions=[caps[i] for i in page],
                        next_since=page[-1] if len(ids) > limit else None,
                        complete=bool(manifest.get("complete")))


@router.get("/memory/{memory_id}/state", summary="The memory: scenes, entities, events, relations")
async def get_memory_state(memory_id: str = MemoryIdPath) -> JSONResponse:
    manifest = _manifest_or_404(memory_id)
    if not manifest.get("complete"):
        raise _error(status.HTTP_409_CONFLICT, "Memory not ready", f"Memory {memory_id} is still being built")
    store = memory_store()
    store.touch(memory_id)
    return JSONResponse(store.read_json(memory_id, "okf/.okf_state.json") or {})


@router.patch("/memory/{memory_id}", response_model=MemoryInfo, summary="Pin or unpin a memory")
async def patch_memory(request: MemoryPatchRequest, memory_id: str = MemoryIdPath) -> MemoryInfo:
    _manifest_or_404(memory_id)
    return MemoryInfo(**memory_store().update(memory_id, pinned=request.pinned))


async def _is_building(backend: JobBackend, memory_id: str) -> bool:
    return bool(await backend.redis.get(lock_key(memory_id))) or bool(await _active_job(backend, memory_id))


@router.delete("/memory/{memory_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a memory")
async def delete_memory(memory_id: str = MemoryIdPath,
                        force: bool = Query(False, description="Cancel the job building it first"),
                        backend: JobBackend = Depends(get_job_backend)) -> None:
    _manifest_or_404(memory_id)
    if await _is_building(backend, memory_id):
        if not force:
            raise _error(status.HTTP_409_CONFLICT, "Memory is being built",
                         "Cancel its job first or pass force=true")
        job_id = await _active_job(backend, memory_id)
        if job_id:
            await backend.cancel(job_id)
            for _ in range(50):                      # let the job stop before its files go away
                if not await backend.redis.get(lock_key(memory_id)):
                    break
                await asyncio.sleep(0.2)
    await asyncio.to_thread(memory_store().delete, memory_id)


@router.delete("/memory", response_model=MemoryClearResponse, summary="Delete many memories")
async def clear_memories(
    confirm: bool = Query(False, description="Must be true"),
    include_pinned: bool = Query(False),
    older_than_days: Optional[float] = Query(None, description="Only memories not accessed for this many days"),
    incomplete_only: bool = Query(False, description="Only memories whose construction never finished"),
    backend: JobBackend = Depends(get_job_backend),
) -> MemoryClearResponse:
    if not confirm:
        raise _error(status.HTTP_400_BAD_REQUEST, "Confirmation required", "Pass confirm=true to delete memories")
    store = memory_store()
    now = time.time()
    deleted, skipped, freed = [], [], 0
    for m in store.list():
        mid = m["memory_id"]
        if older_than_days is not None and now - m.get("last_access", now) <= older_than_days * 86400:
            continue
        if incomplete_only and m.get("complete"):
            continue
        if (m.get("pinned") and not include_pinned) or await _is_building(backend, mid):
            skipped.append(mid)
            continue
        freed += await asyncio.to_thread(store.delete, mid)
        deleted.append(mid)
    return MemoryClearResponse(deleted=deleted, freed_bytes=freed, skipped=skipped)
