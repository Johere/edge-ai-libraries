# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Video fingerprint and memory ids.

The same video file gets the same ``video_hash`` whatever its file name or location,
so its memory is reused. ``memory_id = <video name>-<video_hash>-<config fingerprint>``:
the name is only for people reading ids; lookups use the hash and the config fingerprint.
"""

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List
from urllib.parse import urlparse

import numpy as np

# bump when the frame sampling / hashing changes: cached fingerprints of the old algorithm are ignored
FINGERPRINT_VERSION = 3
SAMPLE_FRAMES = 16
THUMB = 64
SAMPLE_BYTES = 4 << 20      # bytes read at the start, middle and end of the file
FINGERPRINT_WORKERS = 4
MEMORY_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,48}-[0-9a-f]{16}-[0-9a-f]{8}$")


def _grab(path: str, idx: List[int]) -> List[np.ndarray]:
    """64x64 grey thumbnails of frames ``idx`` (one capture per call; seeks are deterministic)."""
    import cv2

    cap = cv2.VideoCapture(path)
    out = []
    try:
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {i} of {path}")
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out.append(cv2.resize(grey, (THUMB, THUMB), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return out


def _byte_sample(path: str) -> bytes:
    """File size and the bytes at its start, middle and end. Two recordings that look the same in the
    sampled frames (e.g. a fixed camera on a static scene) still differ here."""
    size = os.path.getsize(path)
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        for offset in (0, max(0, size // 2 - SAMPLE_BYTES // 2), max(0, size - SAMPLE_BYTES)):
            f.seek(offset)
            h.update(f.read(SAMPLE_BYTES))
    return h.digest()


def video_fingerprint(path: str) -> Dict[str, Any]:
    """Hash of 16 evenly spaced frames (64x64 grey, quantized), frame count, fps and size, and the
    file size and bytes at its start, middle and end. The frames are decoded by a few captures in
    parallel: seeking dominates on long videos."""
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {path}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if n <= 0:
        raise ValueError(f"Cannot read the frame count of {path}")
    # the last frames of the container's count are not always decodable: stay a little inside
    idx = sorted({int(i) for i in np.linspace(0, max(n - 1 - int(fps), 0), SAMPLE_FRAMES)})
    groups = [idx[k::FINGERPRINT_WORKERS] for k in range(FINGERPRINT_WORKERS)]
    with ThreadPoolExecutor(FINGERPRINT_WORKERS) as pool:
        thumbs = dict(zip([i for g in groups for i in g],
                          [t for ts in pool.map(lambda g: _grab(path, g), groups) for t in ts]))
    h = hashlib.sha256(f"{n}|{fps:.3f}|{width}x{height}".encode())
    h.update(_byte_sample(path))
    for i in idx:
        h.update((thumbs[i] >> 3).tobytes())        # 32 grey levels: tolerant to decoder rounding
    return {"video_hash": h.hexdigest()[:16], "num_frames": n, "fps": fps,
            "width": width, "height": height, "duration": n / fps if fps else 0.0}


def config_fingerprint(profile: str, chunking: Dict[str, Any], vlm_model: str, llm_model: str) -> str:
    """Everything besides the video that changes the memory."""
    key = json.dumps({"profile": profile, "chunking": chunking, "vlm": vlm_model, "llm": llm_model},
                     sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def video_name(video: str) -> str:
    stem = os.path.splitext(os.path.basename(urlparse(video).path or video))[0]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:48] or "video"


def make_memory_id(name: str, video_hash: str, cfg_fp: str) -> str:
    return f"{video_name(name)}-{video_hash}-{cfg_fp}"
