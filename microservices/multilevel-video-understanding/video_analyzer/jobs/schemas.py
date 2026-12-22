# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import re
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)


class JobType(str, Enum):
    SUMMARY = "summary"
    MEMORY_CONSTRUCT = "memory_construct"


class JobEventType(str, Enum):
    STAGE_STARTED = "stage_started"
    STAGE_FINISHED = "stage_finished"
    CHUNK_CAPTION = "chunk_caption"
    MACRO_SUMMARY = "macro_summary"
    PHASE_PROGRESS = "phase_progress"
    LOG = "log"
    RETRY = "retry"
    ERROR = "error"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


# Event types after which nothing more is written to a job's stream.
TERMINAL_EVENT_TYPES = {JobEventType.COMPLETED.value, JobEventType.ERROR.value, JobEventType.CANCELLED.value}


class JobProgress(BaseModel):
    captions_done: int = Field(0, description="Micro chunks with a caption")
    captions_total: int = Field(0, description="Micro chunks in the video (0 until chunking finished)")
    phase_pct: float = Field(0.0, description="Progress of the current stage, 0-100")
    overall_pct: float = Field(0.0, description="Progress of the whole job, 0-100")


class JobInfo(BaseModel):
    job_id: str
    type: JobType
    status: JobStatus
    stage: Optional[str] = Field(None, description="Current stage, e.g. chunking / caption / macro / global")
    progress: JobProgress = Field(default_factory=JobProgress)
    eta_s: Optional[float] = Field(None, description="Estimated seconds left, when it can be estimated")
    error: Optional[str] = None
    attempt: int = Field(1, description="Run attempt, increases on resume and on recovery after a worker crash")
    memory_id: Optional[str] = None
    result: Optional[Dict[str, Any]] = Field(None, description="Job output once completed (summary jobs: the summary response)")
    created_at: float
    updated_at: float
    started_at: Optional[float] = Field(None, description="First start (kept across attempts)")
    finished_at: Optional[float] = None
    run_seconds: float = Field(0.0, description="Time spent running, summed over attempts (the running one included); "
                                                "excludes queueing and the time between a cancel and its resume")


class JobSubmitResponse(BaseModel):
    job_id: str
    type: JobType
    status: JobStatus


class JobListResponse(BaseModel):
    jobs: List[JobInfo]
    next_cursor: Optional[str] = Field(None, description="Pass as `cursor` to get the next page; null on the last page")


class JobEvent(BaseModel):
    id: str = Field(..., description="Stream entry id; use it as `cursor` (polling) or `Last-Event-ID` (SSE)")
    ts: float
    type: JobEventType
    data: Dict[str, Any] = Field(default_factory=dict)


class JobEventsPage(BaseModel):
    events: List[JobEvent]
    next_cursor: Optional[str] = Field(None, description="Cursor to poll from next time; unchanged when there are no new events")
    finished: bool = Field(False, description="True once the job reached a terminal state and all its events were returned")
