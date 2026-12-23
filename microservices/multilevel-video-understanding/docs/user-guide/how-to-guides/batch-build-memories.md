<!-- SPDX-FileCopyrightText: (C) 2026 Intel Corporation -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Batch Build Video Memories

Build the memories of a list of local videos with the service running in Docker. Each video is
uploaded with `POST /v1/videos`, its memory is built with `POST /v1/memory`, and the uploaded
video is deleted from the service once the build ended. The memories stay on the service.

## Prerequisites

- The service is running (see [Get Started](../get-started.md)), for example at `http://localhost:8192`.
- Python 3 with `requests` on the machine that has the videos, and the `examples/` folder of this
  microservice.

## Steps

1. Write the videos into a temporary list, one path per line:

   ```bash
   find /data/videos -name '*.mp4' | sort > /tmp/videos.txt
   ```

   File names must be unique: results are saved by file name.

2. Run the batch client:

   ```bash
   python3 examples/batch_client.py memory --server http://localhost:8192 \
       --video-list /tmp/videos.txt --out ./runs/memory
   ```

   A video whose memory already exists is not built again (add `--force-rebuild` to rebuild).
   `--chunk-duration` sets the seconds per chunk. Run with `--help` for all options.

3. Remove the list when done: `rm /tmp/videos.txt`.

## Follow the progress

- In the terminal, the client prints one line per change, for example
  `[3/20] match_03 running   caption    42.0%  captions 25/61  ETA 4m10s`.
- In the [dashboard](../get-started.md#video-memory-dashboard) at `http://<host>:8192/dashboard/`,
  the builds and the finished memories are listed.
- From another terminal: `python3 examples/memory_construct_client.py --server http://localhost:8192 --job <job_id>`
  follows one build, and `--list` lists the memories.

## Results

In `--out`:

- `<video name>.json`: status, `memory_id`, duration, overview and error of the video.
- `results.csv`: one row per video with `video, status, memory_id, video_duration, seconds, job_id, error`.

Use the `memory_id` to ask questions about the video (see the Memory APIs in the
[API Reference](../api-reference.md)).

## Interruptions

Run the same command again. Completed videos are skipped, and a build that was still running on the
service is followed again rather than submitted twice. Add `--retry-failed` to run failed videos
again.

If the videos are already in a directory the service can read (under `VIDEO_ALLOWED_PATHS`), list
the paths as the service sees them and add `--no-upload`.
