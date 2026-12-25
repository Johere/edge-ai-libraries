# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Dict, List, Literal, Union
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class PeltChunkingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_nested_delimiter="__")
    initial_pen: float = 20
    max_iteration: int = 5
    max_frame_size: int = 512
    sample_fps: int = 1                     # In chunking algorithm, use a specific video sample fps, -1 use video's original fps
    min_avg_duration: float = 10            # Minimum average duration for chunks, unit: seconds
    max_avg_duration: float = 45            # Maximum average duration for chunks, unit: seconds
    min_chunk_duration: float = 1           # Minimum duration for each chunk: unit: seconds

class UniformChunkingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_nested_delimiter="__")
    chunk_duration: float = 15

class Settings(BaseSettings):
    """
    Configuration settings used across whole application.
    
    These settings can be configured via environment variables on host or inside container.
    """
    model_config = SettingsConfigDict(env_nested_delimiter="__")
    
    DEBUG: bool = Field(False, env="DEBUG")                     # Debug flag to run API server with DEBUG logs. Used in Development only.

    # API configuration
    API_V1_PREFIX: str = Field("/v1", env="API_V1_PREFIX")      # API version prefix to be used with each endpoint route
    API_VER: str = Field("1.0.0", env="API_VER")
    APP_NAME: str = "Multi-level Video Understanding Service"
    API_DESCRIPTION: str = "API for intelligent video summarization based on Large Language Models and Vision Language Models."
    MAX_CONCURRENT_REQUESTS: int = Field(6, env="MAX_CONCURRENT_REQUESTS")
    REQUEST_TIMEOUT: int = Field(14400, env="REQUEST_TIMEOUT")        # Increase request timeout to support very long video processing (4 hours)

    # API Health check configuration
    API_STATUS: str = "healthy"
    API_STATUS_MSG: str = "Service is running smoothly." 

    # CORS configuration
    BACKEND_CORS_ORIGINS: List[str] = ["*"]

    # Video Chunking configs
    DEFAULT_VIDEO_CHUNKING_METHOD: str = "pelt"
    MAX_NUM_FRAMES_PER_CHUNK: int = Field(128, env="MAX_NUM_FRAMES_PER_CHUNK")
    PELT_CHUNK_CONFIG: PeltChunkingSettings = PeltChunkingSettings()
    UNIFORM_CHUNK_CONFIG: UniformChunkingSettings = UniformChunkingSettings()

    # Summarizer configs
    DEFAULT_SUMMARIZATION_METHOD: str = "USE_ALL_T-1"
    ## Default levels for multi-level description
    DEFAULT_LEVELS: Union[int, Literal["auto"]] = "auto"    # "auto": chosen from the captions and the model context; else level 0: micro_chunks, level 1~(N-2): macro_chunks, level N-1: global
    DEFAULT_LEVEL_SIZES: List = [1, 6, -1]                  # chunk group size for each level, -1 means use single group (used when levels is an integer)
    ## Subtitle payload size limit (bytes) for inline text or decompressed b64gzip
    MAX_SUBTITLE_BYTES: int = Field(10 * 1024 * 1024, env="MAX_SUBTITLE_BYTES")  # default: 10MB
    VIDEO_ALLOWED_PATHS: List[str] = Field(
        default_factory=lambda: ["/app", "/tmp"],
        env="VIDEO_ALLOWED_PATHS",
    )
    PROMPT_URL_ALLOWLIST: List[str] = Field(
        default_factory=list,
        env="PROMPT_URL_ALLOWLIST",
    )
    
    ## Frame processing settings
    DEFAULT_PROCESS_FPS: float = Field(1, env="DEFAULT_PROCESS_FPS")
    VIDEO_FRAME_HEIGHT: int  = Field(270, env="VIDEO_FRAME_HEIGHT")             # Frame height for resizing
    VIDEO_FRAME_WIDTH: int = Field(480, env="VIDEO_FRAME_WIDTH")                # Frame width for resizing
    
    ## Model serving request settings
    MODEL_REQUEST_TIMEOUT: int = Field(300, env="MODEL_REQUEST_TIMEOUT")        # Seconds
    MODEL_MAX_RETRIES: int = Field(3, env="MODEL_MAX_RETRIES")
    MODEL_SERVING_BACKEND: Literal["llm-scaler", "vllm-xpu", "ovms"] = Field(
        "llm-scaler",
        description="Model-serving backend used to select the video request encoding.",
    )
    MODEL_SERVING_CONTEXT_LEN: int = 0              # Context window of the served text model; 0 = read max_model_len from the model server

    @property
    def VLM_VIDEO_FORMAT(self) -> Literal["vllm", "ovms"]:
        """Video encoding derived from the backend, never from a format environment variable."""
        return "ovms" if self.MODEL_SERVING_BACKEND == "ovms" else "vllm"
    
    # Inference parameters
    LLM_REMOVE_THINKING: bool = True
    VLM_REMOVE_THINKING: bool = True
    DEFAULT_TEMPERATURE: float = 0.2
    DEFAULT_MAX_TOKENS: int = Field(512, env="DEFAULT_MAX_TOKENS")
    ENABLE_THINKING: bool = Field(False, env="ENABLE_THINKING")
    JPEG_QUALITY: int = 90

    # Runtime prompt registry: persistent cache dir for dynamic video summary tasks.
    # Container bind-mount target; on the host this typically maps to
    # ~/.cache/.multilevel-video-understanding via docker compose.
    VIDEO_SUMMARY_CACHE: str = Field(
        default_factory=lambda: os.path.expanduser("~/.cache/.multilevel-video-understanding"),
        env="VIDEO_SUMMARY_CACHE",
    )

    # Async jobs (async summary / memory construction), backed by Redis + arq.
    # Without a reachable Redis the service still starts; only the job endpoints return 503.
    SERVICE_ROLE: Literal["api", "worker", "all"] = "all"   # "all": API process also runs the job worker
    REDIS_URL: str = "redis://localhost:6379/0"
    JOB_MAX_CONCURRENT: int = 2                     # Jobs one worker runs at the same time
    JOB_TIMEOUT_S: int = 6 * 3600                   # Max run time of one job attempt
    JOB_MAX_TRIES: int = 5                          # Attempts before a job interrupted by worker restarts fails
    JOB_HEARTBEAT_S: int = 15                       # A running job refreshes its heartbeat this often
    JOB_EVENT_TTL_S: int = 7 * 24 * 3600            # Job record and event stream are kept this long after the job ends
    JOB_EVENT_MAXLEN: int = 10000                   # Approximate cap of events kept per job
    JOB_LOG_EVENT_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"   # Min level of logs forwarded as job events

    # Long-video memory (POST /v1/memory). Memories live under VIDEO_SUMMARY_CACHE/memory.
    MEMORY_AUTO_CLEANUP: bool = False               # Periodically delete memories by the two retain rules below
    MEMORY_RETAIN_MAX_COUNT: int = 0                # Keep at most N memories (least recently used deleted first); 0 = no limit
    MEMORY_RETAIN_MAX_DAYS: float = 0               # Delete memories not accessed for N days; 0 = no limit
    MEMORY_CLEANUP_INTERVAL_H: float = 6            # Cleanup period (also runs after each construction)
    MEMORY_MIN_FREE_GB: float = 1                   # Refuse new constructions (507) below this free disk space
    MEMORY_BUILD_LOG: bool = False                  # Keep each build's full prompt/response log in the memory directory
    MEMORY_STAGE_WEIGHTS: Dict[str, float] = {"caption": 0.6, "phase1": 0.05, "phase2": 0.25, "phase3": 0.1}
    MEMORY_IMPORT_MAX_MB: float = 20                # Max size of an imported memory state (POST /v1/memory/import)
    DASHBOARD_ENABLED: bool = True                  # Serve the video memory dashboard at /dashboard/
    VIDEO_UPLOAD_MAX_MB: int = 20480                # Max size of a video uploaded with POST /v1/videos
    VIDEO_ASSET_TTL_H: float = 24                   # Uploads without persist left unused (or by a failed job) are deleted after this

settings = Settings()
