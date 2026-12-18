# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from fastapi import HTTPException, Request, status

from video_analyzer.jobs.backend import JobBackend
from video_analyzer.schemas.summarization import ErrorResponse


def get_job_backend(request: Request) -> JobBackend:
    """The job backend connected at startup; 503 when Redis was unreachable."""
    backend = getattr(request.app.state, "job_backend", None)
    if backend is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ErrorResponse(
                error_message="Job backend unavailable",
                details="Async jobs need Redis (REDIS_URL). Check that it is reachable and restart the service.",
            ).model_dump(),
        )
    return backend
