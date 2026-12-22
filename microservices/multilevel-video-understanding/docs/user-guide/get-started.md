<!-- SPDX-FileCopyrightText: (C) 2026 Intel Corporation -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Get Started

The **Multi-level Video Understanding Microservice** enables developers to create video summaries from video files (especially long videos). This section provides step-by-step instructions to:

- Set up an on-device GenAI model serving (VLM + LLM) that exposes an OpenAI-compatible API.
- Set up the microservice using a pre-built Docker image for quick deployment.
- Run predefined tasks to explore its functionality.
- Learn how to modify basic configurations to suit specific requirements.

## Prerequisites

Before you begin, ensure the following:

- **System Requirements**: Verify that your system meets the [minimum requirements](./get-started/system-requirements.md).
- **GPU Driver Installed**: This guide assumes the GPU driver on the target machine is already installed. If it is not, install the Intel GPU driver packages by following the official [Installing Packages from the Intel PPA](https://dgpu-docs.intel.com/installation-guides/installing-packages-from-the-intel-ppa.html) guide first.
- **Docker Installed**: Install Docker. For installation instructions, see [Get Docker](https://docs.docker.com/get-docker/).

This guide assumes basic familiarity with Docker commands and terminal usage. If you are new to Docker, see [Docker Documentation](https://docs.docker.com/) for an introduction.

## On-device AI Services

In the reference deployment, both the model serving and this microservice run **locally on a single Intel® Core™ Ultra (Panther Lake, PTL) host**, with the integrated GPU sharing system RAM — no discrete accelerator or remote inference cluster is required.

This microservice is designed to work effortlessly with GenAI model servings that provide OpenAI-compatible APIs. We recommend take **vLLM-XPU** as an example. A single Mixture-of-Experts model, **Qwen3.6-35B-A3B** (35B total / 3B active), is configured to serve both the **VLM** role (per-chunk captioning) and the **LLM** role (hierarchical aggregation) from one endpoint.

> **Platform note:** This guide is written around the **on-device PTL iGPU** profile, where the serving and the microservice share one host. Only the vLLM-XPU serving ([llm-scaler](https://github.com/intel/llm-scaler)) is platform-sensitive. To run on a discrete-GPU host such as **Intel® Arc™ Pro B60** instead, deploy vLLM-XPU on that machine (serving `Qwen3.6-35B-A3B` may require multiple GPUs)。

### Memory & swap requirements

The default `Qwen3.6-35B-A3B` configuration uses FP8 with a 60k context window and targets a **64 GB system**. Verify model compatibility and peak memory use on your deployment; changing the default model does not establish runtime validation.

- Provide at least **32 GB of swap** as a memory-pressure safety net; swap does not guarantee that model or device allocations will succeed. If your host lacks enough swap, see [Adding Swap Space](./get-started/add-swap.md).
- To lower KV-cache memory requirements, reduce `MAX_MODEL_LEN` (e.g. `32768`) in [set_env.sh](https://github.com/open-edge-platform/edge-ai-libraries/blob/main/microservices/multilevel-video-understanding/docker/set_env.sh).
- The **first startup takes about 30 minutes** while the weights are downloaded and compiled. The serving becomes healthy once it answers on `http://<host>:41091/v1/models`.

## Step 1. Configure the environment

All environment variables for both the model serving and the microservice live in one file, [docker/set_env.sh](https://github.com/open-edge-platform/edge-ai-libraries/blob/main/microservices/multilevel-video-understanding/docker/set_env.sh). Source it in your shell before starting anything:

```bash
cd edge-ai-libraries/microservices/multilevel-video-understanding

# Change to mirror endpoint if you are in China and want to use the mirror site for Hugging Face.
export HF_ENDPOINT=https://hf-mirror.com

export TAG=2026.3.0
source docker/set_env.sh
```

**Key variables**:

Model serving (llm-scaler):

- `LLM_MODEL`: model served for both roles (default `Qwen/Qwen3.6-35B-A3B`).
- `MAX_MODEL_LEN`: context window; drives KV-cache memory (default `61440` = 60k).
- `LOAD_QUANTIZATION`: quantization method (default `fp8`); compatibility depends on the checkpoint and serving implementation.
- `GPU_MEM_UTIL`: fraction of device-reported memory budgeted for model profiling and KV cache (default `0.7`), not a whole-host RAM cap.
- `VLLM_OFFLOAD_WEIGHTS_BEFORE_QUANT`: weight-offload option for llm-scaler (default `0`).
- `VLLM_SERVICE_PORT`: OpenAI-compatible serving port (default `41091`).

Microservice:

- `VLM_MODEL_NAME` / `LLM_MODEL_NAME`: must match the served model name (both default to `LLM_MODEL`).
- `VLM_BASE_URL` / `LLM_BASE_URL`: OpenAI-compatible endpoints (both default to the on-device serving).
- `SERVICE_PORT`: microservice port (default `8192`).
- `MAX_CONCURRENT_REQUESTS`: max concurrent inference requests (default `4`).
- `VIDEO_SUMMARY_CACHE_HOST`: host directory for the runtime prompt-registry cache. Must exist as a user-owned directory before `docker compose up` (the script creates it for you).

Async jobs (`POST /v1/summary/jobs` and the Jobs API) use the bundled `redis` container:

- `SERVICE_ROLE`: `all` (default) runs the job worker inside the microservice container; `api` serves the API only, for deployments with separate worker containers (see the commented `multilevel-video-understanding-worker` service in `docker/compose.yaml`; a worker runs `python -m video_analyzer.jobs.worker`).
- `REDIS_URL`: Redis used for job state and the job queue (default `redis://redis:6379/0` in compose).
- `JOB_MAX_CONCURRENT`: jobs one worker runs at the same time (default `2`). Each job still respects `MAX_CONCURRENT_REQUESTS` for its model calls.
- Optional: `JOB_TIMEOUT_S` (max run time of one job attempt, default 6 h), `JOB_EVENT_TTL_S` (how long finished jobs and their events are kept, default 7 days), `JOB_LOG_EVENT_LEVEL` (min level of logs sent to clients as job events, default `INFO`).

If Redis is unreachable at startup the service still runs; only the async job endpoints return `503`.

Long-video memories (`POST /v1/memory`, see the [API Reference](./api-reference.md)) are stored under the cache directory (`VIDEO_SUMMARY_CACHE_HOST`) and use the same job worker:

- `MEMORY_AUTO_CLEANUP`: periodically delete memories (default `false`: nothing is deleted automatically). With it on, `MEMORY_RETAIN_MAX_DAYS` (not accessed for N days) and `MEMORY_RETAIN_MAX_COUNT` (keep the N most recently used) apply; `0` disables a rule. Pinned memories are always kept.
- `MEMORY_MIN_FREE_GB`: new constructions are refused below this free disk space (default `1`).
- `MEMORY_IMPORT_MAX_MB`: size limit of a memory registered with `POST /v1/memory/import` (default `20`).

## Step 2. Prepare the microservice image

Provide the `multilevel-video-understanding` image in one of two ways:

- **Option 1.** [Build the docker image](./get-started/build-from-source.md#steps-to-build)
- **Option 2.** Download the prebuilt image from Docker Hub ([intel/multilevel-video-understanding](https://hub.docker.com/r/intel/multilevel-video-understanding))

  ```bash
  docker pull intel/multilevel-video-understanding:2026.3.0
  ```

> [!NOTE]
> If `REGISTRY_URL` is provided, the final image name is `${REGISTRY_URL}/multilevel-video-understanding:${TAG}`; otherwise it is `multilevel-video-understanding:${TAG}`.

## Step 3. Launch

The Compose file ([docker/compose.yaml](https://github.com/open-edge-platform/edge-ai-libraries/blob/main/microservices/multilevel-video-understanding/docker/compose.yaml)) defines services on a shared network: `model-serving` (the llm-scaler model serving), `redis` (the async job backend), and `multilevel-video-understanding`. The image, mounts, and entrypoint for llm-scaler are defined under `docker/model_serving/llm-scaler/`. Choose one of the two deployment options below.

```bash
chmod +x ./setup_docker.sh
```

### Option 1 — End-to-end (bundled model serving)

Start **all** services, including the on-device model serving, Redis, and the microservice together. This is the default. Compose pulls `intel/llm-scaler-vllm:0.14.0-b8.3.2` automatically and names the container `model-serving-llm-scaler`. The microservice `depends_on` the serving being **healthy**, so on the first run Compose waits while the model downloads, loads, and profiles.

```bash
export TAG=2026.3.0
source docker/set_env.sh
./setup_docker.sh            # or: ./setup_docker.sh --prod
```

### Option 2 — Use an existing model serving

If you already have an OpenAI-compatible serving running — a **warm local llm-scaler instance** (fast iteration on the same host) or a **remote** endpoint — point the microservice at it in [docker/set_env.sh](https://github.com/open-edge-platform/edge-ai-libraries/blob/main/microservices/multilevel-video-understanding/docker/set_env.sh) and start with `--light`:

```bash
# in docker/set_env.sh (or your shell), set the endpoint(s), e.g. a remote host:
export VLM_BASE_URL=http://<serving-host>:41091/v1
export LLM_BASE_URL=http://<serving-host>:41091/v1

export TAG=2026.3.0
source docker/set_env.sh
./setup_docker.sh --light
```

`--light` always skips `model-serving` and recreates/restarts **every other configured service**, including `redis`, `multilevel-video-understanding`, and any enabled dedicated workers. It does not probe model-serving health, start model-serving, or fall back to a full-stack start. Existing model-serving containers remain untouched; you are responsible for making the configured `VLM_BASE_URL` / `LLM_BASE_URL` reachable. Named volumes and the host memory cache are preserved. Restarting the job backend and workers can interrupt active jobs, which use the service's normal recovery behavior.

Check the status and logs:

```bash
docker ps
```

```text
CONTAINER ID   IMAGE                                          PORTS                                         NAMES
a1b2c3d4e5f6   intel/llm-scaler-vllm:0.14.0-b8.3.2            0.0.0.0:41091->8000/tcp                       model-serving-llm-scaler
6f00712bf4b6   intel/multilevel-video-understanding:2026.3.0    0.0.0.0:8192->8000/tcp, [::]:8192->8000/tcp   multilevel-video-understanding
```

```bash
# Follow the model-serving startup (weights download + compile on first run):
docker logs -f model-serving-llm-scaler  # ready when it serves /v1/models
# Then the microservice:
docker logs -f multilevel-video-understanding
```

```text
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

(In Option 2 all configured containers except `model-serving` are recreated and started.)

To stop everything: `./setup_docker.sh --down`.

> [!NOTE]
> For the default Compose services, `--light` is equivalent to `docker compose up -d --no-deps --force-recreate redis multilevel-video-understanding`. The script discovers the configured service list and excludes only `model-serving`, so enabled workers are included automatically. `--no-deps` prevents Compose from starting model-serving indirectly.

## Uninstallation

To stop and remove the containers, the network, and the named volumes, run:

```bash
./setup_docker.sh --down
```

Host files such as the downloaded model weights (`HF_HOME`) are not deleted.

> [!NOTE]
> After `--down`, `free` may still show high memory usage.
> This is expected: the GPU driver keeps freed pages in a pool, and this memory is reusable, so you can ignore it.
> To release it immediately, reboot, or run the following from an SSH session or a TTY:
>
> ```bash
> bash scripts/helpers/release_gpu_memory.sh --reload-gpu --hard
> ```
>
> This stops all Docker containers and the desktop (unsaved work is lost), reloads the GPU driver, and restores the desktop; log in again afterwards.
> If the driver is still in use, reboot instead.

## Microservice Usage Examples

Below are examples of how to use the API with curl.

### Health Check

Health check endpoint.
**Returns:**  A response indicating the service status, version and a descriptive message.

```bash
curl -X GET "http://localhost:8192/v1/health"
```

### Get Available Models

Get a list of available model variants that are configured for summarization.
**Returns:** A response with the list of available models with their details and the default model

```bash
curl -X GET "http://localhost:8192/v1/models"
```

### Request video summarization

Generate a summary text from a video file to describe its content.
**Returns:** A response with the processing status and summary output

```bash
curl http://localhost:8192/v1/summary -H "Content-Type: application/json" -d '{
    "video": "https://videos.pexels.com/video-files/5992517/5992517-hd_1920_1080_30fps.mp4",
    "method": "USE_ALL_T-1",
    "processor_kwargs": {"levels": 4, "level_sizes": [1,6,8,-1], "process_fps": 1}
}'
```

Response example:

```json
{
  "status":"completed",
  "summary":"The video presents xxx",
  "job_id":"37a09a31",
  "video_name":"https://videos.pexels.com/video-files/5992517/5992517-hd_1920_1080_30fps.mp4",
  "video_duration":55.6
}
```

This API endpoint returns a video summary, job ID, and other details once the summarization is done.

### Run a summarization as an async job

For long videos, submit the same request to `/v1/summary/jobs`. It returns a job id at once; chunk captions are available while the job runs:

```bash
JOB=$(curl -s http://localhost:8192/v1/summary/jobs -H "Content-Type: application/json" -d '{
    "video": "https://videos.pexels.com/video-files/5992517/5992517-hd_1920_1080_30fps.mp4",
    "processor_kwargs": {"chunking_method": "uniform", "chunk_duration": 30}
}' | python3 -c "import sys, json; print(json.load(sys.stdin)['job_id'])")

curl -s http://localhost:8192/v1/jobs/$JOB            # status, stage, progress, ETA; result when completed
curl -s http://localhost:8192/v1/jobs/$JOB/events     # captions so far; poll again with ?cursor=<next_cursor>
curl -N http://localhost:8192/v1/jobs/$JOB/stream     # or receive events as Server-Sent Events
```

`examples/summary_client.py` is a complete client (polling or SSE, cancel, resume). See the Jobs API in the [API Reference](./api-reference.md).

### Build the memory of a long video

A memory describes a video once (chapters, scenes, people and objects, events) and is reused for any number of questions. The video path must be under `VIDEO_ALLOWED_PATHS`:

```bash
curl -s http://localhost:8192/v1/memory -H "Content-Type: application/json" -d '{"video": "/app/videos/match.mp4"}'
# -> {"status": "queued", "memory_id": "match-3fa2c9d1e07b4a55-a1b2c3d4", "job_id": "..."}; follow the job as above
```

Questions are answered with the Memory Query API; `examples/memory_mcqa_client.py` is a complete client. See the Memory APIs in the [API Reference](./api-reference.md).

### View memories in the dashboard

The service serves a video memory dashboard at `http://<host>:8192/dashboard/`: the memories of the service, the timeline graph of one memory (chapters, scenes, events, people / places / objects and how they connect; click any node for its full description), the memory as text pages (index, one page per scene and per entity, the chunk captions), the memory APIs with how a question you type is indexed step by step (units, contract, operators, selected clips; anchors and evidence highlighted on the graph; no answer is generated), and a zip download of the memories you select. It has no login, like the rest of the API; set `DASHBOARD_ENABLED=false` to turn it off.

To look at video memories that were built elsewhere, for example memories downloaded from another dashboard, import them with the helper script. It takes downloaded zips, directories of memories, or memory state files:

```bash
python3 scripts/helpers/import_memories.py memories-3.zip --server http://localhost:8192
# memories of videos the service can read: add --video-dir <directory of <name>.mp4, as the service sees it>
```

Imported memories show up in the dashboard and can be queried like the others (with frames only when their video is given).

## API Documentation

When running the service, you can access the Swagger UI documentation at:

```bash
http://localhost:8192/docs
```

## Manual Host Setup using Poetry

1. Clone the repository and change directory to the `multilevel-video-understanding` microservice:

   ```bash
   git clone https://github.com/open-edge-platform/edge-ai-libraries.git edge-ai-libraries -b main
   cd edge-ai-libraries/microservices/multilevel-video-understanding
   ```

2. Install Poetry if not already installed.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install poetry==2.4.1
   ```

3. Install dependencies:

   ```bash
   poetry install
   ```

   > [!NOTE]
   > sometimes `poetry install` may take a long time; in that case, an alternative option to install packages could be:
   > 
   > ```bash
   > poetry export -f requirements.txt > requirements.txt
   > pip install -r requirements.txt
   > ```

4. Install video-chunking-utils from OEP/EAL source

   ```bash
   pip install ../../libraries/video-chunking-utils/
   ```

5. Set the environment variables. The simplest way is to reuse the deployment env file (it also works for a host run):

   ```bash
   source docker/set_env.sh
   ```

   > [!NOTE]
   > Ensure `VLM_MODEL_NAME` / `LLM_MODEL_NAME` match the served model and `VLM_BASE_URL` / `LLM_BASE_URL` point at your on-device serving.

6. Run the service:

   ```bash
   DEBUG=True poetry run uvicorn video_analyzer.main:app --host 0.0.0.0 --port ${SERVICE_PORT} --reload
   ```

   For async jobs, also run a Redis and point the service at it (the job worker runs inside the service by default):

   ```bash
   docker run -d --name mvu-redis -p 127.0.0.1:6379:6379 redis:7-alpine
   export REDIS_URL=redis://127.0.0.1:6379/0
   ```

<!-- ## Troubleshooting -->

## Supporting Resources

- [Overview](./index.md)
- [API Reference](./api-reference.md)
- [System Requirements](./get-started/system-requirements.md)

<!--hide_directive
:::{toctree}
:hidden:

./get-started/system-requirements
./get-started/build-from-source
./get-started/add-swap.md

:::
hide_directive-->
