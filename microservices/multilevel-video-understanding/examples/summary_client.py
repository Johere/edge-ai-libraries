# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reference client for async summary jobs.

Submits POST /v1/summary/jobs and follows the job until it finishes, printing chunk captions
and macro summaries as they are produced. Two ways to follow a job are shown:

- ``--follow poll``: GET /v1/jobs/{id}/events with a cursor (plain REST, works everywhere)
- ``--follow sse``:  GET /v1/jobs/{id}/stream (Server-Sent Events, pushed as they happen);
                     on a dropped connection it reconnects with Last-Event-ID

Usage:
    python examples/summary_client.py --server http://localhost:8192 --video /app/videos/demo.mp4
    python examples/summary_client.py --server ... --video ... --follow sse --chunk-duration 60
    python examples/summary_client.py --server ... --job <job_id>                 # follow an existing job
    python examples/summary_client.py --server ... --list                          # list jobs
    python examples/summary_client.py --server ... --cancel <job_id> | --resume <job_id>

Only needs ``requests``.
"""

import argparse
import json
import sys
import time
from typing import Iterator, Optional

import requests

TERMINAL_EVENTS = {"completed", "error", "cancelled"}


class JobsClient:
    def __init__(self, server: str, timeout: float = 30):
        self.base = server.rstrip("/") + "/v1"
        self.timeout = timeout

    def _check(self, resp: requests.Response) -> dict:
        if resp.status_code >= 400:
            raise RuntimeError(f"{resp.request.method} {resp.url} -> {resp.status_code}: {resp.text}")
        return resp.json()

    def submit_summary(self, payload: dict) -> dict:
        return self._check(requests.post(f"{self.base}/summary/jobs", json=payload, timeout=self.timeout))

    def get(self, job_id: str) -> dict:
        return self._check(requests.get(f"{self.base}/jobs/{job_id}", timeout=self.timeout))

    def list(self, status: Optional[str] = None, limit: int = 20) -> dict:
        params = {"limit": limit, **({"status": status} if status else {})}
        return self._check(requests.get(f"{self.base}/jobs", params=params, timeout=self.timeout))

    def cancel(self, job_id: str) -> dict:
        return self._check(requests.post(f"{self.base}/jobs/{job_id}/cancel", timeout=self.timeout))

    def resume(self, job_id: str) -> dict:
        return self._check(requests.post(f"{self.base}/jobs/{job_id}/resume", timeout=self.timeout))

    def poll_events(self, job_id: str, interval: float = 2.0) -> Iterator[dict]:
        """Yield every event once, polling with the cursor of the previous page."""
        cursor = None
        while True:
            params = {"limit": 500, **({"cursor": cursor} if cursor else {})}
            page = self._check(requests.get(f"{self.base}/jobs/{job_id}/events", params=params, timeout=self.timeout))
            yield from page["events"]
            cursor = page["next_cursor"]
            if page["finished"]:
                return
            if not page["events"]:
                time.sleep(interval)

    def stream_events(self, job_id: str) -> Iterator[dict]:
        """Yield events from the SSE stream; reconnect after Last-Event-ID if the connection drops."""
        last_id = None
        while True:
            headers = {"Accept": "text/event-stream", **({"Last-Event-ID": last_id} if last_id else {})}
            try:
                with requests.get(f"{self.base}/jobs/{job_id}/stream", headers=headers, stream=True,
                                  timeout=(self.timeout, 60)) as resp:
                    if resp.status_code >= 400:
                        self._check(resp)
                    event = {}
                    for line in resp.iter_lines(decode_unicode=True):
                        if line.startswith("id: "):
                            event["id"] = line[4:]
                        elif line.startswith("event: "):
                            event["type"] = line[7:]
                        elif line.startswith("data: "):
                            event.update(json.loads(line[6:]))
                        elif line == "" and "type" in event:      # blank line ends an event
                            last_id = event["id"]
                            yield event
                            if event["type"] in TERMINAL_EVENTS:
                                return
                            event = {}
                return                                              # server closed after the job finished
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                print(f"[stream dropped: {e}; reconnecting after {last_id}]", file=sys.stderr)
                time.sleep(2)


def print_event(event: dict) -> None:
    kind, data = event["type"], event.get("data", {})
    if kind == "chunk_caption":
        print(f"\n[caption {data['chunk_id']:>3}] {data['start']:7.1f}s - {data['end']:7.1f}s\n{data['text']}")
    elif kind == "macro_summary":
        label = "GLOBAL SUMMARY" if data.get("is_global") else f"macro L{data['level']}#{data['chunk_id']}"
        print(f"\n[{label}] {data['start']:7.1f}s - {data['end']:7.1f}s\n{data['text']}")
    elif kind in ("stage_started", "stage_finished"):
        extra = {k: v for k, v in data.items() if k != "stage"}
        print(f"-- {kind.replace('_', ' ')}: {data['stage']} {extra if extra else ''}")
    elif kind == "log":
        print(f"   log {data['level']}: {data['msg']}")
    else:
        print(f"== {kind}: {data}")


def follow(client: JobsClient, job_id: str, how: str) -> dict:
    events = client.stream_events(job_id) if how == "sse" else client.poll_events(job_id)
    last_progress = 0.0
    for event in events:
        print_event(event)
        if event["type"] == "chunk_caption":
            job = client.get(job_id)
            pct = job["progress"]["overall_pct"]
            if pct - last_progress >= 10:
                eta = f", ETA {job['eta_s']:.0f}s" if job.get("eta_s") else ""
                print(f"   progress {pct:.0f}%{eta}")
                last_progress = pct
    return client.get(job_id)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://localhost:8192")
    p.add_argument("--video", help="Video path or URL visible to the service")
    p.add_argument("--method", default="USE_ALL_T-1")
    p.add_argument("--task", default="summary")
    p.add_argument("--chunking-method", choices=["pelt", "uniform"])
    p.add_argument("--chunk-duration", type=float, help="Seconds per chunk (uniform chunking)")
    p.add_argument("--follow", choices=["poll", "sse"], default="poll")
    p.add_argument("--job", help="Follow an existing job instead of submitting one")
    p.add_argument("--list", action="store_true", help="List recent jobs")
    p.add_argument("--cancel", metavar="JOB_ID")
    p.add_argument("--resume", metavar="JOB_ID")
    args = p.parse_args()
    client = JobsClient(args.server)

    if args.list:
        for job in client.list()["jobs"]:
            print(f"{job['job_id']}  {job['type']:<17} {job['status']:<10} {job['progress']['overall_pct']:5.1f}%  "
                  f"stage={job['stage']}")
        return
    if args.cancel:
        print(json.dumps(client.cancel(args.cancel), indent=2))
        return
    if args.resume:
        job_id = client.resume(args.resume)["job_id"]
    elif args.job:
        job_id = args.job
    else:
        if not args.video:
            p.error("--video is required to submit a job")
        kwargs = {}
        if args.chunking_method:
            kwargs["chunking_method"] = args.chunking_method
        if args.chunk_duration:
            kwargs["chunk_duration"] = args.chunk_duration
        job_id = client.submit_summary({"video": args.video, "method": args.method, "task": args.task,
                                        "processor_kwargs": kwargs})["job_id"]
    print(f"job {job_id}  (follow: {args.follow})")

    job = follow(client, job_id, args.follow)
    print(f"\njob {job_id} {job['status']}")
    if job["status"] == "completed":
        print(f"levels {job['result'].get('levels')}, level_sizes {job['result'].get('level_sizes')}")
        print(json.dumps(job["result"].get("usage"), indent=2))
    elif job.get("error"):
        print(f"error: {job['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
