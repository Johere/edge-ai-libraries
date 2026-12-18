# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Memories on disk, under ``<VIDEO_SUMMARY_CACHE>/memory/``::

    _index.json              "<video_hash>:<cfg_fp>" -> memory_id
    <memory_id>/
      manifest.json          video, profile, chunking, models, stage flags, usage, size, access, pin
      captions.jsonl         Phase 0: one line per captioned chunk, appended as they finish
      state.*.json meta.json Phase 1-3 checkpoints (okf/build.py)
      okf/.okf_state.json  okf/.okf_query_index.json  okf/.okf_meta.json

Only a manifest with ``complete: true`` is a usable memory. Writes are atomic; directories
are 0700 and files 0600.
"""

import fcntl
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from video_analyzer.memory.fingerprint import MEMORY_ID_PATTERN
from video_analyzer.utils.logger import logger


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class MemoryStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    # ------------------------------------------------------------------ paths / index
    def path(self, memory_id: str) -> Path:
        if not MEMORY_ID_PATTERN.match(memory_id):
            raise ValueError(f"Invalid memory id: {memory_id!r}")
        return self.root / memory_id

    @contextmanager
    def _index_lock(self):
        fd = os.open(self.root / "_index.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read_index(self) -> Dict[str, str]:
        try:
            return json.loads((self.root / "_index.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def lookup(self, video_hash: str, cfg_fp: str) -> Optional[str]:
        """memory_id registered for this video content and config, if its directory still exists."""
        memory_id = self._read_index().get(f"{video_hash}:{cfg_fp}")
        return memory_id if memory_id and (self.root / memory_id).is_dir() else None

    def register(self, video_hash: str, cfg_fp: str, memory_id: str) -> str:
        """Map the content+config to ``memory_id``, unless another id already holds it (returned)."""
        with self._index_lock():
            index = self._read_index()
            key = f"{video_hash}:{cfg_fp}"
            existing = index.get(key)
            if existing and (self.root / existing).is_dir():
                return existing
            index[key] = memory_id
            _atomic_write(self.root / "_index.json", json.dumps(index, indent=1))
            return memory_id

    def _unregister(self, memory_ids: Iterable[str]) -> None:
        drop = set(memory_ids)
        with self._index_lock():
            index = {k: v for k, v in self._read_index().items() if v not in drop}
            _atomic_write(self.root / "_index.json", json.dumps(index, indent=1))

    # ------------------------------------------------------------------ manifest
    def create(self, memory_id: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
        d = self.path(memory_id)
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        current = self.manifest(memory_id) or {}
        now = time.time()
        merged = {"created_at": now, "last_access": now, "pinned": False, "complete": False, "stages": {}} \
            | current | manifest | {"memory_id": memory_id}
        self.write_manifest(memory_id, merged)
        return merged

    def manifest(self, memory_id: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads((self.path(memory_id) / "manifest.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def write_manifest(self, memory_id: str, manifest: Dict[str, Any]) -> None:
        _atomic_write(self.path(memory_id) / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))

    def update(self, memory_id: str, **fields: Any) -> Dict[str, Any]:
        manifest = self.manifest(memory_id) or {}
        manifest.update(fields)
        self.write_manifest(memory_id, manifest)
        return manifest

    def touch(self, memory_id: str) -> None:
        if self.manifest(memory_id) is not None:
            self.update(memory_id, last_access=time.time())

    def is_complete(self, memory_id: str) -> bool:
        m = self.manifest(memory_id)
        return bool(m and m.get("complete"))

    # ------------------------------------------------------------------ captions
    def append_caption(self, memory_id: str, record: Dict[str, Any]) -> None:
        path = self.path(memory_id) / "captions.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def captions(self, memory_id: str) -> Dict[int, Dict[str, Any]]:
        """chunk id -> caption record (a later line for the same chunk wins; broken lines skipped)."""
        out: Dict[int, Dict[str, Any]] = {}
        try:
            with open(self.path(memory_id) / "captions.jsonl", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        out[int(rec["chunk_id"])] = rec
                    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                        continue
        except FileNotFoundError:
            pass
        return out

    def read_json(self, memory_id: str, relpath: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads((self.path(memory_id) / relpath).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    # ------------------------------------------------------------------ list / delete / cleanup
    def list(self) -> List[Dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()):
            if d.is_dir() and MEMORY_ID_PATTERN.match(d.name):
                m = self.manifest(d.name)
                if m is not None:
                    out.append(m)
        return out

    def size_bytes(self, memory_id: str) -> int:
        return sum(p.stat().st_size for p in self.path(memory_id).rglob("*") if p.is_file())

    def delete(self, memory_id: str) -> int:
        d = self.path(memory_id)
        if not d.is_dir():
            return 0
        size = self.size_bytes(memory_id)
        shutil.rmtree(d)
        self._unregister([memory_id])
        return size

    def reset(self, memory_id: str) -> None:
        """Drop everything built so far (force rebuild); the manifest is rewritten by the caller."""
        d = self.path(memory_id)
        if d.is_dir():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True, mode=0o700)

    def cleanup(self, *, max_count: int, max_days: float, skip: Iterable[str] = (),
                now: Optional[float] = None) -> List[str]:
        """Delete memories not accessed for more than ``max_days`` days, then the least recently
        accessed ones beyond ``max_count``. Pinned memories and ``skip`` (building) are never
        deleted and do not count. 0 disables a rule. Returns the deleted ids."""
        now = now or time.time()
        skip = set(skip)
        candidates = [m for m in self.list() if not m.get("pinned") and m["memory_id"] not in skip]
        deleted = []
        if max_days > 0:
            for m in candidates:
                if now - m.get("last_access", now) > max_days * 86400:
                    deleted.append(m["memory_id"])
        if max_count > 0:
            remaining = sorted((m for m in candidates if m["memory_id"] not in deleted),
                               key=lambda m: m.get("last_access", 0), reverse=True)
            deleted.extend(m["memory_id"] for m in remaining[max_count:])
        for memory_id in deleted:
            self.delete(memory_id)
            logger.info("Memory cleanup: deleted %s", memory_id)
        return deleted

    def harden(self, memory_id: str) -> None:
        """0700 directories / 0600 files for everything under the memory (the build writes with the umask)."""
        d = self.path(memory_id)
        for p in [d, *d.rglob("*")]:
            try:
                os.chmod(p, 0o700 if p.is_dir() else 0o600)
            except OSError:
                pass

    def free_gb(self) -> float:
        return shutil.disk_usage(self.root).free / 1024 ** 3
