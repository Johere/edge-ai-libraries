<!-- SPDX-FileCopyrightText: (C) 2026 Intel Corporation -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Batch Summarize Videos

Summarize a list of local videos with the service running in Docker. Each video is uploaded with
`POST /v1/videos`, summarized as an async job, and deleted from the service once its summary is
saved.

## Prerequisites

- The service is running (see [Get Started](../get-started.md)), for example at `http://localhost:8192`.
- Python 3 with `requests` on the machine that has the videos, and the `examples/` folder of this
  microservice.

## Steps

1. Write the videos to summarize into a temporary list, one path per line:

   ```bash
   find /data/videos -name '*.mp4' | sort > /tmp/videos.txt
   ```

   File names must be unique: results are saved by file name.

2. Run the batch client:

   ```bash
   python3 examples/batch_client.py summary --server http://localhost:8192 \
       --video-list /tmp/videos.txt --out ./runs/summary
   ```

   Common options: `--chunking-method uniform --chunk-duration 60`, `--task summary_zh`,
   `--prompt "..."`, `--levels 3 --level-sizes 1,6,-1` (default `--levels auto`). Run with `--help`
   for all options.

3. Remove the list when done: `rm /tmp/videos.txt`.

## Follow the progress

- In the terminal, the client prints one line per change, for example
  `[3/20] match_03 running   caption    42.0%  captions 25/61  ETA 4m10s`.
- In the [dashboard](../get-started.md#video-memory-dashboard) at `http://<host>:8192/dashboard/`,
  the running and queued jobs are listed with their progress.
- From another terminal: `python3 examples/summary_client.py --server http://localhost:8192 --list`
  lists the jobs, and `--job <job_id> --follow sse` prints the captions and summaries of one job as
  they are produced.

## Results

In `--out`:

- `<video name>.txt`: the summary.
- `<video name>.json`: the summary with its details (status, duration, `levels`, `level_sizes`, token usage, error).
- `results.csv`: one row per video with `video, status, video_duration, levels, level_sizes, total_tokens, seconds, job_id, error`.

## Interruptions

Run the same command again. Completed videos are skipped, and a job that was still running on the
service is followed again rather than submitted twice. Add `--retry-failed` to run failed videos
again.

If the videos are already in a directory the service can read (under `VIDEO_ALLOWED_PATHS`), list
the paths as the service sees them and add `--no-upload`.
