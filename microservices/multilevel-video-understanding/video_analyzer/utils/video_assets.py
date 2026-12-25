# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Uploaded videos, under ``<VIDEO_SUMMARY_CACHE>/videos/<asset_id>/``::

    meta.json      asset_id, filename, size_bytes, persist, created_at
    <filename>     the video

The returned path is accepted wherever a local video path is (``/v1/summary``, ``/v1/memory``).
A video uploaded without ``persist`` is deleted once a job using it completed; one left behind
(failed or cancelled job, never used) is removed by the periodic cleanup after VIDEO_ASSET_TTL_H.
"""

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from video_analyzer.core.settings import settings
from video_analyzer.utils.logger import logger

ASSET_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".mpeg", ".mpg", ".ts", ".m4v"}
CHUNK_BYTES = 8 * 1024 * 1024


class AssetError(ValueError):
    pass


def assets_root() -> Path:
    return Path(settings.VIDEO_SUMMARY_CACHE) / "videos"


def _safe_name(filename: str) -> str:
    base = os.path.basename(filename or "")
    stem, ext = os.path.splitext(base)
    if ext.lower() not in VIDEO_EXTENSIONS:
        raise AssetError(f"Not a supported video file: {base!r} (extensions: {', '.join(sorted(VIDEO_EXTENSIONS))})")
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "video"
    return stem[:80] + ext.lower()


class AssetStore:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root or assets_root())
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _dir(self, asset_id: str) -> Path:
        if not ASSET_ID_PATTERN.match(asset_id or ""):
            raise AssetError(f"Invalid asset id: {asset_id!r}")
        return self.root / asset_id

    def save(self, stream, filename: str, persist: bool, max_bytes: int) -> Dict[str, Any]:
        """Copy a file-like ``stream`` (read(n) -> bytes) into a new asset; refuses more than ``max_bytes``."""
        name = _safe_name(filename)
        asset_id = uuid.uuid4().hex
        d = self._dir(asset_id)
        d.mkdir(mode=0o700)
        path, size = d / name, 0
        try:
            with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                while chunk := stream.read(CHUNK_BYTES):
                    size += len(chunk)
                    if size > max_bytes:
                        raise AssetError(f"Upload larger than {max_bytes // (1024 * 1024)} MB")
                    f.write(chunk)
            if size == 0:
                raise AssetError("Empty upload")
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        meta = {"asset_id": asset_id, "filename": name, "size_bytes": size, "persist": bool(persist),
                "created_at": time.time()}
        self._write_meta(asset_id, meta)
        return self._info(meta)

    def _write_meta(self, asset_id: str, meta: Dict[str, Any]) -> None:
        tmp = self._dir(asset_id) / ".meta.json.tmp"
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self._dir(asset_id) / "meta.json")

    def _info(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        return meta | {"video": str(self._dir(meta["asset_id"]) / meta["filename"])}

    def get(self, asset_id: str) -> Optional[Dict[str, Any]]:
        try:
            return self._info(json.loads((self._dir(asset_id) / "meta.json").read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def list(self) -> List[Dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()) if self.root.is_dir() else []:
            if d.is_dir() and ASSET_ID_PATTERN.match(d.name):
                info = self.get(d.name)
                if info:
                    out.append(info)
        return sorted(out, key=lambda a: -a["created_at"])

    def update(self, asset_id: str, persist: bool) -> Optional[Dict[str, Any]]:
        info = self.get(asset_id)
        if info is None:
            return None
        meta = {k: v for k, v in info.items() if k != "video"} | {"persist": bool(persist)}
        self._write_meta(asset_id, meta)
        return self._info(meta)

    def delete(self, asset_id: str) -> bool:
        d = self._dir(asset_id)
        if not d.is_dir():
            return False
        shutil.rmtree(d)
        return True

    def asset_of(self, video_path: Optional[str]) -> Optional[str]:
        """The asset id a video path belongs to, if it is an uploaded video."""
        if not video_path:
            return None
        try:
            rel = Path(os.path.abspath(video_path)).relative_to(self.root.resolve())
        except ValueError:
            return None
        return rel.parts[0] if rel.parts and ASSET_ID_PATTERN.match(rel.parts[0]) else None

    def release(self, video_path: Optional[str]) -> bool:
        """A job using ``video_path`` completed: delete the video unless it was uploaded with persist."""
        asset_id = self.asset_of(video_path)
        info = self.get(asset_id) if asset_id else None
        if info is None or info["persist"]:
            return False
        self.delete(asset_id)
        logger.info("Deleted uploaded video %s (%s) after use", asset_id, info["filename"])
        return True

    def cleanup(self, ttl_hours: float, in_use: Iterable[str] = (), now: Optional[float] = None) -> List[str]:
        """Delete non-persistent uploads older than ``ttl_hours`` that no active job uses."""
        now = now or time.time()
        busy = {self.asset_of(p) for p in in_use}
        deleted = []
        for a in self.list():
            if not a["persist"] and a["asset_id"] not in busy and now - a["created_at"] > ttl_hours * 3600:
                self.delete(a["asset_id"])
                deleted.append(a["asset_id"])
                logger.info("Video cleanup: deleted upload %s (%s)", a["asset_id"], a["filename"])
        return deleted
