# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Summarize many videos, or build their memories, one after another.

Reads a list of local video files (one path per line), and for each video: uploads it
(POST /v1/videos), submits the summary job or memory construction, prints its progress until it
ends, saves the result, and deletes the uploaded video. Results go to ``<out>/<video name>.json``
(and ``.txt`` with the summary) plus one row per video in ``<out>/results.csv``.

Run the same command again after an interruption: completed videos are skipped, and a job that was
still running is followed again instead of being submitted twice.

Usage:
    find /data/videos -name '*.mp4' > /tmp/videos.txt
    python examples/batch_client.py summary --server http://localhost:8192 --video-list /tmp/videos.txt --out ./runs/summary
    python examples/batch_client.py memory  --server http://localhost:8192 --video-list /tmp/videos.txt --out ./runs/memory
    python examples/batch_client.py summary ... --no-upload     # the list holds paths the service already sees

Only needs ``requests``.
"""

import argparse
import csv
import json
import os
import sys
import time

import requests

from memory_construct_client import MemoryClient, hms

SUMMARY_COLUMNS = ["video", "status", "video_duration", "levels", "level_sizes", "total_tokens", "seconds", "job_id", "error"]
MEMORY_COLUMNS = ["video", "status", "memory_id", "video_duration", "seconds", "job_id", "error"]
FINISHED = {"completed", "failed", "cancelled"}


class BatchClient(MemoryClient):
    def delete_video(self, asset_id: str) -> None:
        resp = requests.delete(f"{self.base}/videos/{asset_id}", timeout=self.timeout)
        if resp.status_code not in (204, 404):          # 404: already deleted after its job completed
            self._check(resp)


def wait(client: BatchClient, job_id: str, label: str, interval: float) -> dict:
    """Poll the job until it ends, printing a progress line whenever it changes."""
    last = None
    while True:
        job = client.get(job_id)
        p = job["progress"]
        line = f"{label} {job['status']:<9} {job.get('stage') or '':<9} {p['overall_pct']:5.1f}%"
        if p.get("captions_total"):
            line += f"  captions {p['captions_done']}/{p['captions_total']}"
        if job.get("eta_s"):
            line += f"  ETA {hms(job['eta_s'])}"
        if line != last:
            print(line, flush=True)
            last = line
        if job["status"] in FINISHED:
            return job
        time.sleep(interval)


def submit(client: BatchClient, args, video: str) -> tuple:
    """Submit the job of one video. Returns (job_id, memory_id); job_id is None for a memory that exists."""
    kwargs = {k: v for k, v in (("chunking_method", args.chunking_method), ("chunk_duration", args.chunk_duration)) if v}
    if args.mode == "memory":
        r = client.construct({"video": video, "force_rebuild": args.force_rebuild, "processor_kwargs": kwargs})
        return (None if r["status"] == "ready" else r["job_id"]), r.get("memory_id")
    if args.levels != "auto":
        kwargs["levels"] = int(args.levels)
        if args.level_sizes:
            kwargs["level_sizes"] = [int(x) for x in args.level_sizes.split(",")]
    payload = {"video": video, "method": args.method, "task": args.task, "processor_kwargs": kwargs}
    if args.prompt:
        payload["prompt"] = args.prompt
    return client.submit_summary(payload)["job_id"], None


def record(client: BatchClient, args, path: str, job: dict, memory_id: str) -> dict:
    """The result of one video as saved to <name>.json."""
    result = (job or {}).get("result") or {}
    row = {"video": path, "status": job["status"] if job else "completed", "job_id": (job or {}).get("job_id"),
           "seconds": (job or {}).get("run_seconds"), "error": (job or {}).get("error")}
    if args.mode == "summary":
        row |= {k: result.get(k) for k in ("summary", "video_duration", "levels", "level_sizes", "usage")}
        row["total_tokens"] = (result.get("usage") or {}).get("total_tokens")
        if result.get("status") == "failed":
            row["status"], row["error"] = "failed", result.get("summary")
    else:
        memory_id = result.get("memory_id") or memory_id
        row["memory_id"] = memory_id
        if row["status"] == "completed" and memory_id:
            m = client.memory(memory_id)
            row |= {"video_duration": m.get("video_duration"), "overview": m.get("overview")}
    return row


def write_csv(out: str, names: list, columns: list) -> None:
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for name in names:
            path = os.path.join(out, name + ".json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as r:
                    w.writerow(json.load(r))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["summary", "memory"])
    p.add_argument("--server", default="http://localhost:8192")
    p.add_argument("--video-list", required=True, help="Text file with one video path per line")
    p.add_argument("--out", required=True, help="Directory for the results")
    p.add_argument("--no-upload", action="store_true", help="Paths in the list are visible to the service: do not upload")
    p.add_argument("--chunking-method", choices=["pelt", "uniform"])
    p.add_argument("--chunk-duration", type=float, help="Seconds per chunk (uniform chunking)")
    p.add_argument("--retry-failed", action="store_true", help="Run videos whose earlier result failed again")
    p.add_argument("--interval", type=float, default=10, help="Seconds between progress checks")
    s = p.add_argument_group("summary only")
    s.add_argument("--levels", default="auto", help="'auto' (default) or the number of levels")
    s.add_argument("--level-sizes", help="Comma separated, with an integer --levels, e.g. 1,6,-1")
    s.add_argument("--method", default="USE_ALL_T-1")
    s.add_argument("--task", default="summary")
    s.add_argument("--prompt")
    m = p.add_argument_group("memory only")
    m.add_argument("--force-rebuild", action="store_true")
    args = p.parse_args()

    with open(args.video_list, encoding="utf-8") as f:
        videos = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    names = [os.path.splitext(os.path.basename(v))[0] for v in videos]
    if len(set(names)) != len(names):
        p.error("video file names must be unique: results are saved by file name")
    os.makedirs(args.out, exist_ok=True)
    pending_path = os.path.join(args.out, "pending.json")   # jobs submitted but not finished yet
    pending = json.load(open(pending_path)) if os.path.exists(pending_path) else {}
    client = BatchClient(args.server)
    columns = SUMMARY_COLUMNS if args.mode == "summary" else MEMORY_COLUMNS
    counts = {"completed": 0, "failed": 0, "skipped": 0}

    def save_pending():
        with open(pending_path, "w") as f:
            json.dump(pending, f, indent=1)

    for i, (path, name) in enumerate(zip(videos, names), 1):
        label = f"[{i}/{len(videos)}] {name}"
        result_path = os.path.join(args.out, name + ".json")
        if os.path.exists(result_path):
            with open(result_path, encoding="utf-8") as f:
                if json.load(f)["status"] == "completed" or not args.retry_failed:
                    counts["skipped"] += 1
                    continue
        state = pending.get(name) or {}
        try:
            if state:
                print(f"{label} following job {state['job_id']} of an earlier run")
            else:
                if args.no_upload:
                    video = path
                else:
                    if not os.path.isfile(path):
                        raise RuntimeError(f"no such file: {path}")
                    up = client.upload(path, keep=False)
                    state["asset_id"], video = up["asset_id"], up["video"]
                    print(f"{label} uploaded {up['size_bytes'] / 1048576:.0f} MB")
                state["job_id"], state["memory_id"] = submit(client, args, video)
                pending[name] = state
                save_pending()
            job = wait(client, state["job_id"], label, args.interval) if state["job_id"] else None
            row = record(client, args, path, job, state.get("memory_id"))
        except KeyboardInterrupt:
            print(f"\n{label} interrupted; its job keeps running on the service. Run the same command to continue.")
            sys.exit(130)
        except Exception as e:                                   # one bad video does not stop the batch
            if state.get("job_id"):
                # submitted, then lost track of it (e.g. the service restarted): keep it to follow next run
                print(f"{label} {type(e).__name__}: {e}; run the same command again to follow job {state['job_id']}",
                      file=sys.stderr)
                counts["failed"] += 1
                continue
            row = {"video": path, "status": "failed", "error": str(e)[:2000]}
        if state.get("asset_id"):
            try:
                client.delete_video(state["asset_id"])
            except Exception as e:
                print(f"{label} could not delete the uploaded video {state['asset_id']}: {e}", file=sys.stderr)
        pending.pop(name, None)
        save_pending()

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=1)
        if args.mode == "summary" and row.get("summary"):
            with open(os.path.join(args.out, name + ".txt"), "w", encoding="utf-8") as f:
                f.write(row["summary"])
        write_csv(args.out, names, columns)
        counts["completed" if row["status"] == "completed" else "failed"] += 1
        extra = f" levels={row.get('levels')} level_sizes={row.get('level_sizes')}" if row.get("levels") else ""
        print(f"{label} {row['status']}{extra}" + (f": {row['error']}" if row.get("error") else ""), flush=True)

    write_csv(args.out, names, columns)
    print(f"done: {counts['completed']} completed, {counts['failed']} failed, {counts['skipped']} skipped "
          f"-> {os.path.join(args.out, 'results.csv')}")


if __name__ == "__main__":
    main()
