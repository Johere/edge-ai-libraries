# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from video_analyzer.memory.profile import CHUNKING_KEYS, DEFAULT_PROFILE


class MemoryConstructRequest(BaseModel):
    video: str = Field(..., description="Video path or URL, same forms as POST /v1/summary; \"none\" with "
                                        "video_subtitles builds a text-only memory from the subtitles")
    video_subtitles: Optional[Dict[str, str]] = Field(
        None, description="Text-only memory (with video=\"none\"): SubRip subtitles, same forms as POST /v1/summary "
                          "({path|url|text|b64gzip}). The subtitles are cut into chunk_duration windows instead of "
                          "frame captions; there are no frames, so the build skips the frame looks and questions are "
                          "answered without clips.")
    profile: str = Field(DEFAULT_PROFILE, description="Memory profile version (fixes captions and build phases)")
    force_rebuild: bool = Field(False, description="Build again even if a complete memory of this video exists")
    processor_kwargs: Dict[str, Union[float, int, str]] = Field(
        default_factory=dict,
        description="Chunking only: " + ", ".join(CHUNKING_KEYS) + ". Defaults come from the profile "
                    "(1.0.0: uniform, chunk_duration 60, process_fps 1).")


class MemoryConstructResponse(BaseModel):
    status: str = Field(..., description="ready (memory exists), queued or running (follow the job)")
    memory_id: Optional[str] = Field(None, description="Known at once for local files; for URLs it is set on the job")
    job_id: Optional[str] = None
    overview: Optional[str] = Field(None, description="Overall description of the video (when the memory is ready)")


class MemoryInfo(BaseModel):
    memory_id: str
    video: Optional[str] = None
    video_name: Optional[str] = None
    video_hash: Optional[str] = None
    video_duration: Optional[float] = None
    overview: Optional[str] = Field(None, description="Overall description of the video, written by the build")
    caption_gaps: List[Dict[str, Any]] = Field(default_factory=list,
                                               description="Chunks that could not be captioned: {chunk_id, start, end, reason}")
    profile: Optional[str] = None
    chunking: Dict[str, Any] = Field(default_factory=dict)
    models: Dict[str, Any] = Field(default_factory=dict)
    source: Optional[str] = None
    complete: bool = False
    pinned: bool = False
    stages: Dict[str, Any] = Field(default_factory=dict, description="Per stage: what was built (counts)")
    bundle: Dict[str, Any] = Field(default_factory=dict, description="Memory size: scenes, events, entities, ...")
    usage: Optional[Dict[str, Any]] = None
    build_seconds: Optional[float] = Field(None, description="Construction time (captions and phases, all attempts)")
    size_bytes: Optional[int] = None
    job_id: Optional[str] = Field(None, description="Job that built (or is building) it")
    created_at: Optional[float] = None
    completed_at: Optional[float] = None
    last_access: Optional[float] = None


class MemoryListResponse(BaseModel):
    memories: List[MemoryInfo]


class CaptionRecord(BaseModel):
    chunk_id: int
    start: float
    end: float
    text: str


class CaptionsPage(BaseModel):
    captions: List[CaptionRecord]
    next_since: Optional[int] = Field(None, description="Pass as `since` for the next page; null when nothing is left")
    complete: bool = Field(False, description="True once the memory is complete (no more captions will come)")


class MemoryPatchRequest(BaseModel):
    pinned: bool = Field(..., description="Pinned memories are never deleted by cleanup or DELETE /v1/memory")


class MemoryClearResponse(BaseModel):
    deleted: List[str]
    freed_bytes: int
    skipped: List[str] = Field(default_factory=list, description="Pinned or being built")


class MemoryImportRequest(BaseModel):
    name: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,48}$", description="Readable part of the memory id")
    video: Optional[str] = Field(None, description="Video of the memory (path or URL as for POST /v1/memory); "
                                                   "without it the memory is text-only (answers without clips)")
    profile: str = Field(DEFAULT_PROFILE, description="Memory profile the state follows (same major version)")
    state: Dict[str, Any] = Field(..., description="The memory: {duration, overview, chapters, scenes, entities, "
                                                   "events, relations} in the format of GET /v1/memory/{id}/state")
    overwrite: bool = Field(False, description="Replace an existing memory with the same id")
