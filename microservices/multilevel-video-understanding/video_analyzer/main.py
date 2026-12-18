# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from video_analyzer.api.router import api_router
from video_analyzer.core.settings import settings
from video_analyzer.utils.logger import logger


def _load_prompt_registry() -> None:
    """Load runtime-registered video summary task prompts from the cache dir."""
    try:
        from video_analyzer.prompts.prompt_registry import get_registry
        get_registry()  # lazy singleton triggers load()
    except Exception as e:
        logger.warning("Prompt registry failed to load at startup: %s", e)


def _log_available_routes(app: FastAPI) -> None:
    """Dump every mounted HTTP route so users can tell at startup what the
    service exposes. Paths here already carry the API_V1_PREFIX."""
    logger.info("Available routes are:")
    for route in app.routes:
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", None)
        if not methods or not path:
            continue
        logger.info("Route: %s, Methods: %s", path, ", ".join(sorted(methods)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_prompt_registry()
    _log_available_routes(app)

    # Async jobs: the API needs the job backend; with SERVICE_ROLE=all this process also runs the worker.
    # An unreachable Redis disables only the job endpoints (503); POST /summary keeps working.
    from video_analyzer.jobs.backend import JobBackend
    from video_analyzer.jobs.worker import EmbeddedWorker

    app.state.job_backend = await JobBackend.connect()
    worker = None
    if app.state.job_backend is not None and settings.SERVICE_ROLE == "all":
        worker = EmbeddedWorker(app.state.job_backend)
        worker.start()
    elif settings.SERVICE_ROLE == "worker":
        logger.warning("SERVICE_ROLE=worker: start the worker with `python -m video_analyzer.jobs.worker`; "
                       "this API process runs no jobs")
    try:
        yield
    finally:
        if worker is not None:
            await worker.stop()
        if app.state.job_backend is not None:
            await app.state.job_backend.close()


app = FastAPI(
    title=f"{settings.APP_NAME} API",
    version=settings.API_VER,
    description=settings.API_DESCRIPTION,
    openapi_url=f"{settings.API_V1_PREFIX}/openapi.json",
    debug=settings.DEBUG,
    lifespan=lifespan,
)

# Set up CORS middleware
if settings.BACKEND_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(origin) for origin in settings.BACKEND_CORS_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Include the API router containing all endpoints
app.include_router(api_router, prefix=settings.API_V1_PREFIX)

# Video memory dashboard: a static page on the same origin as the API it reads
if settings.DASHBOARD_ENABLED:
    app.mount("/dashboard", StaticFiles(directory=Path(__file__).parent / "dashboard" / "static", html=True),
              name="dashboard")


# The canonical schema lives under API_V1_PREFIX, but tooling (and users) expect
# FastAPI's default path too — serve the same document from both.
if app.openapi_url != "/openapi.json":

    @app.get("/openapi.json", include_in_schema=False)
    def openapi_schema_alias() -> JSONResponse:
        return JSONResponse(app.openapi())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "video_analyzer.main:app",
        host="127.0.0.1",
        port=8000,
        reload=settings.DEBUG,
        log_level="debug" if settings.DEBUG else "info",
        timeout_keep_alive=180,                             # Increase keep-alive timeout to 3 minutes (180 seconds)
        timeout=settings.REQUEST_TIMEOUT,
        limit_max_requests=settings.MAX_CONCURRENT_REQUESTS,
    )
