# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Memory profiles: everything that defines how a memory is built, under one version.

A profile fixes the caption prompt, the build phases and their knobs. Users choose only
the chunking (same parameter names as video_chunking / POST /v1/summary). Versions are
semver: major = memory format change, minor = prompt or algorithm change, patch = fixes
that do not change the output.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Tuple

from video_analyzer.memory.okf.build import BuildConfig

# processor_kwargs a memory request may set
CHUNKING_KEYS = ("chunking_method", "chunk_duration", "process_fps", "initial_pen", "max_iteration",
                 "max_frame_size", "sample_fps", "min_avg_duration", "max_avg_duration", "min_chunk_duration")


@dataclass(frozen=True)
class MemoryProfile:
    version: str
    caption_task: str                       # prompt task of the micro chunk captions
    caption_method: str                     # summarization method (T-1 handling) of the captions
    caption_max_tokens: int                 # VLM output limit per caption
    default_chunking: Dict[str, Any]
    build: BuildConfig = field(default_factory=BuildConfig)
    phase2_window_s: float = 480.0          # Phase 2 writes long scenes in windows of about this length
    unit_s: float = 20.0                    # query units (retrieval / frame addresses) for chunks >= 2 x unit_s

    def build_config(self, avg_chunk_s: float) -> BuildConfig:
        """Build knobs for this chunking: Phase 2 windows keep ~phase2_window_s whatever the chunk
        length (dev repo: 8 x 60 s, 16 x 30 s, 30 x 16 s)."""
        return replace(self.build, phase2_scene_window_chunks=max(1, round(self.phase2_window_s / avg_chunk_s)))

    def query_unit_s(self, avg_chunk_s: float) -> float:
        """60 s chunks -> 20 s units; shorter chunks are one unit each (dev repo 30 s / 16 s runs)."""
        return self.unit_s if avg_chunk_s >= 2 * self.unit_s else avg_chunk_s


PROFILES: Dict[str, MemoryProfile] = {
    # The validated configuration: 60 s uniform captions with the `summary` prompt,
    # no T-1 context, Phase 1-3 with entity repair from frames.
    "1.0.0": MemoryProfile(
        version="1.0.0",
        caption_task="summary",
        caption_method="SIMPLE",
        # 60 s captions: median ~170 tokens, max ~550; longer outputs are repetition loops
        caption_max_tokens=1024,
        default_chunking={"chunking_method": "uniform", "chunk_duration": 60, "process_fps": 1},
    ),
}
DEFAULT_PROFILE = "1.0.0"


def get_profile(version: str) -> MemoryProfile:
    if version not in PROFILES:
        raise KeyError(f"Unknown memory profile {version!r}; available: {sorted(PROFILES)}")
    return PROFILES[version]


def resolve_chunking(profile: MemoryProfile, processor_kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], list]:
    """Profile defaults overridden by the request. Returns (chunking kwargs, unknown keys)."""
    unknown = sorted(set(processor_kwargs) - set(CHUNKING_KEYS))
    chunking = dict(profile.default_chunking)
    chunking.update({k: v for k, v in processor_kwargs.items() if k in CHUNKING_KEYS})
    if chunking.get("chunking_method") != "uniform":
        chunking.pop("chunk_duration", None)
    return chunking, unknown
