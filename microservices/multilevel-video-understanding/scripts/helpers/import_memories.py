#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Import video memories into a running multilevel-video-understanding service, e.g. to look
at them in the memory dashboard. Uses POST /v1/memory/import; needs Python 3 only.

Accepted inputs (any mix):
  - a zip downloaded from the dashboard or GET /v1/memory/export (one folder per memory)
  - a directory: searched recursively for memory states (state.json of an export,
    .okf_state.json of a memory bundle)
  - a memory state JSON file

Examples:
  python3 scripts/helpers/import_memories.py memories-3.zip
  python3 scripts/helpers/import_memories.py ./bundles --video-dir /app/videos --server http://localhost:8192

The video of a memory (needed to answer with frames, optional otherwise) is the path stored in an
export's manifest, or <video-dir>/<name>.mp4 with --video-dir. Paths are as the SERVICE sees them
(inside the container) and must be under VIDEO_ALLOWED_PATHS.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

STATE_FILES = ("state.json", ".okf_state.json")


def safe_name(text: str) -> str:
    text = re.sub(r"^videos_", "", text)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:48] or "memory"


def from_zip(path: Path):
    """(name, state, manifest) per memory folder of an export zip."""
    with zipfile.ZipFile(path) as z:
        folders = sorted({n.split("/", 1)[0] for n in z.namelist() if n.endswith("/state.json")})
        for folder in folders:
            state = json.loads(z.read(f"{folder}/state.json"))
            manifest = json.loads(z.read(f"{folder}/manifest.json")) if f"{folder}/manifest.json" in z.namelist() else {}
            yield manifest.get("video_name") or folder.rsplit("-", 2)[0], state, manifest


def from_dir(path: Path):
    for name in STATE_FILES:
        for f in sorted(path.rglob(name)):
            manifest_path = f.parent / "manifest.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
            folder = f.parent.parent.name if f.parent.name == "okf" else f.parent.name
            yield manifest.get("video_name") or folder, json.loads(f.read_text(encoding="utf-8")), manifest


def collect(inputs):
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            yield from from_dir(p)
        elif zipfile.is_zipfile(p):
            yield from from_zip(p)
        elif p.is_file():
            yield p.stem, json.loads(p.read_text(encoding="utf-8")), {}
        else:
            print(f"skip {item}: not found", file=sys.stderr)


def post(server: str, body: dict):
    req = urllib.request.Request(f"{server.rstrip('/')}/v1/memory/import", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            detail = json.load(e).get("detail", {})
        except (ValueError, AttributeError):
            detail = {}
        return e.code, detail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="Export zips, directories or state JSON files")
    ap.add_argument("--server", default=f"http://localhost:{os.environ.get('SERVICE_PORT', '8192')}")
    ap.add_argument("--video-dir", default="", help="Service-side directory with <name>.mp4 (overrides the export's video)")
    ap.add_argument("--no-video", action="store_true", help="Import as text-only memories")
    ap.add_argument("--profile", default="1.0.0")
    ap.add_argument("--overwrite", action="store_true", help="Replace memories that already exist")
    args = ap.parse_args()

    ok = failed = 0
    for name, state, manifest in collect(args.inputs):
        name = safe_name(name)
        video = None
        if not args.no_video:
            if args.video_dir:
                video = f"{args.video_dir.rstrip('/')}/{name}.mp4"
            elif manifest.get("video") and manifest["video"] != "none":
                video = manifest["video"]
        body = {"name": name, "state": state, "profile": manifest.get("profile", args.profile), "overwrite": args.overwrite}
        if video:
            body["video"] = video
        code, out = post(args.server, body)
        if code == 201:
            ok += 1
            print(f"imported {name} -> {out['memory_id']}")
        else:
            failed += 1
            print(f"FAILED   {name}: HTTP {code} {out.get('error_message', '')} {out.get('details', '')}".rstrip(),
                  file=sys.stderr)
    print(f"{ok} imported, {failed} failed")
    return 0 if ok and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
