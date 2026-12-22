# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reference client for long-video memories: construct, follow, inspect, manage.

Constructs a memory with POST /v1/memory (a video the service has seen before is reused at once),
follows the construction job (stages, chunk captions, progress) and prints the result: overview,
size, chunks that could not be captioned. The video can be a path the service sees, a local file
uploaded first (POST /v1/videos), or subtitles alone (a text-only memory).

Usage:
    python examples/memory_construct_client.py --server http://localhost:8192 --video /app/videos/match.mp4
    python examples/memory_construct_client.py --server ... --upload ./match.mp4 [--keep-upload]
    python examples/memory_construct_client.py --server ... --subtitles ./episode1.srt      # text-only memory
    python examples/memory_construct_client.py --server ... --video ... --chunk-duration 30 --follow sse
    python examples/memory_construct_client.py --server ... --job <job_id>                   # follow a job
    python examples/memory_construct_client.py --server ... --cancel <job_id> | --resume <job_id>
    python examples/memory_construct_client.py --server ... --list
    python examples/memory_construct_client.py --server ... --pin <memory_id> | --unpin <memory_id> | --delete <memory_id>
    python examples/memory_construct_client.py --server ... --export <memory_id> [<memory_id> ...] --out memories.zip

Only needs ``requests``.
"""

import argparse
import os
import sys
import time

import requests

from summary_client import JobsClient   # examples/summary_client.py: job polling / SSE


class MemoryClient(JobsClient):
    def construct(self, payload: dict) -> dict:
        resp = requests.post(f"{self.base}/memory", json=payload, timeout=600)   # local files are fingerprinted first
        return self._check(resp)

    def upload(self, path: str, keep: bool) -> dict:
        with open(path, "rb") as f:
            resp = requests.post(f"{self.base}/videos", files={"file": (os.path.basename(path), f)},
                                 data={"persist": "true" if keep else "false"}, timeout=None)
        return self._check(resp)

    def memory(self, memory_id: str) -> dict:
        return self._check(requests.get(f"{self.base}/memory/{memory_id}", timeout=self.timeout))

    def memories(self) -> list:
        return self._check(requests.get(f"{self.base}/memory", timeout=self.timeout))["memories"]

    def pin(self, memory_id: str, pinned: bool) -> dict:
        return self._check(requests.patch(f"{self.base}/memory/{memory_id}", json={"pinned": pinned}, timeout=self.timeout))

    def delete(self, memory_id: str, force: bool = False) -> None:
        resp = requests.delete(f"{self.base}/memory/{memory_id}", params={"force": str(force).lower()}, timeout=120)
        if resp.status_code >= 400:
            self._check(resp)

    def export(self, memory_ids: list, out: str) -> int:
        resp = requests.get(f"{self.base}/memory/export", params=[("ids", m) for m in memory_ids], timeout=600)
        if resp.status_code >= 400:
            self._check(resp)
        with open(out, "wb") as f:
            f.write(resp.content)
        return len(resp.content)


def hms(s: float) -> str:
    s = int(round(s or 0))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def follow(client: MemoryClient, job_id: str, how: str, captions: bool) -> dict:
    """Print stages, captions (optional) and progress until the job ends; returns the final job."""
    events = client.stream_events(job_id) if how == "sse" else client.poll_events(job_id)
    last = 0.0
    for event in events:
        kind, data = event["type"], event.get("data", {})
        if kind == "stage_started":
            extra = f" ({data['total']} chunks, {data.get('prefilled', 0)} reused)" if "total" in data else ""
            print(f"-- {data['stage']}{extra}")
        elif kind == "stage_finished":
            extra = {k: v for k, v in data.items() if k not in ("stage", "memory_id")}
            print(f"   done: {data['stage']} {extra if extra else ''}")
        elif kind == "chunk_caption":
            if captions:
                print(f"   [{data['start']:6.0f}s-{data['end']:6.0f}s] {str(data['text'])[:160]}")
            job = client.get(job_id)
            pct = job["progress"]["overall_pct"]
            if pct - last >= 5:
                p = job["progress"]
                eta = f", ETA {hms(job['eta_s'])}" if job.get("eta_s") else ""
                print(f"   {pct:3.0f}%  captions {p['captions_done']}/{p['captions_total']}, run {hms(job['run_seconds'])}{eta}")
                last = pct
        elif kind == "log" and data.get("level") in ("WARNING", "ERROR"):
            print(f"   {data['level']}: {data['msg']}")
        elif kind in ("retry", "error", "cancelled", "completed"):
            print(f"== {kind} {data if data else ''}")
    return client.get(job_id)


def print_memory(m: dict) -> None:
    b = m.get("bundle") or {}
    print(f"\nmemory {m['memory_id']}")
    print(f"  video     {m.get('video')}  ({hms(m.get('video_duration'))})")
    print(f"  memory    {b.get('chapters', '?')} chapters, {b.get('scenes', '?')} scenes, {b.get('events', '?')} events, "
          f"{b.get('entities', '?')} entities, {b.get('relations', '?')} relations")
    if m.get("build_seconds") is not None:
        print(f"  built in  {hms(m['build_seconds'])} with {(m.get('models') or {}).get('vlm')} / {(m.get('models') or {}).get('llm')}")
    for g in m.get("caption_gaps") or []:
        print(f"  gap       {g['start']:.0f}-{g['end']:.0f}s: {g['reason']}")
    if m.get("overview"):
        print(f"  overview  {m['overview']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://localhost:8192")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--video", help="Video path or URL as the service sees it")
    src.add_argument("--upload", metavar="FILE", help="Local video file to upload first")
    src.add_argument("--subtitles", metavar="SRT", help="Build a text-only memory from these subtitles")
    p.add_argument("--keep-upload", action="store_true", help="Keep the uploaded video after the memory is built")
    p.add_argument("--chunking-method", choices=["uniform", "pelt"])
    p.add_argument("--chunk-duration", type=float, help="Seconds per chunk (default: the profile's 60)")
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--follow", choices=["poll", "sse"], default="poll")
    p.add_argument("--captions", action="store_true", help="Print every chunk caption as it arrives")
    p.add_argument("--job", help="Follow an existing construction job")
    p.add_argument("--cancel", metavar="JOB_ID")
    p.add_argument("--resume", metavar="JOB_ID")
    p.add_argument("--list", action="store_true", help="List memories")
    p.add_argument("--pin", metavar="MEMORY_ID")
    p.add_argument("--unpin", metavar="MEMORY_ID")
    p.add_argument("--delete", metavar="MEMORY_ID")
    p.add_argument("--export", nargs="+", metavar="MEMORY_ID")
    p.add_argument("--out", default="memories.zip", help="Zip written by --export")
    args = p.parse_args()
    client = MemoryClient(args.server)

    if args.list:
        for m in client.memories():
            state = "ready" if m.get("complete") else "building"
            print(f"{m['memory_id']:60s} {state:8s} {hms(m.get('video_duration')):>9s} "
                  f"{(m.get('bundle') or {}).get('events', '-'):>5} events {'pinned' if m.get('pinned') else ''}")
        return
    if args.pin or args.unpin:
        m = client.pin(args.pin or args.unpin, bool(args.pin))
        print(f"{m['memory_id']}: pinned={m['pinned']}")
        return
    if args.delete:
        client.delete(args.delete)
        print(f"deleted {args.delete}")
        return
    if args.export:
        n = client.export(args.export, args.out)
        print(f"wrote {args.out} ({n / 1048576:.1f} MB); import elsewhere with scripts/helpers/import_memories.py")
        return
    if args.cancel or args.resume:
        job = client.cancel(args.cancel) if args.cancel else client.resume(args.resume)
        print(f"job {job['job_id']}: {job['status']}")
        if args.cancel:
            return
        args.job = job["job_id"]

    job_id = args.job
    if not job_id:
        kwargs = {k: v for k, v in (("chunking_method", args.chunking_method), ("chunk_duration", args.chunk_duration)) if v}
        if args.subtitles:
            with open(args.subtitles, encoding="utf-8") as f:
                payload = {"video": "none", "video_subtitles": {"text": f.read()}}
        elif args.upload:
            up = client.upload(args.upload, args.keep_upload)
            print(f"uploaded {up['filename']} ({up['size_bytes'] / 1048576:.0f} MB) -> {up['video']}"
                  f"{' (kept)' if up['persist'] else ' (deleted once the memory is built)'}")
            payload = {"video": up["video"]}
        elif args.video:
            payload = {"video": args.video}
        else:
            p.error("give --video, --upload or --subtitles (or --job / --list / ...)")
        payload |= {"force_rebuild": args.force_rebuild, "processor_kwargs": kwargs}
        r = client.construct(payload)
        if r["status"] == "ready":
            print("memory exists: reused, nothing to build")
            print_memory(client.memory(r["memory_id"]))
            return
        job_id = r["job_id"]
        print(f"construction {r['status']}: job {job_id}" + (f", memory {r['memory_id']}" if r.get("memory_id") else ""))

    t0 = time.time()
    job = follow(client, job_id, args.follow, args.captions)
    print(f"\njob {job['status']} after {hms(time.time() - t0)} (run time {hms(job['run_seconds'])})")
    if job["status"] != "completed":
        print(f"error: {job.get('error')}\nresume with: --resume {job_id}", file=sys.stderr)
        sys.exit(1)
    print_memory(client.memory(job["result"]["memory_id"]))


if __name__ == "__main__":
    main()
