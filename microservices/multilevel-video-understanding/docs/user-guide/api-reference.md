# API Reference

**Version: 1.0.0**

<!--hide_directive```{eval-rst}
.. swagger-plugin:: ./_assets/openapi.yaml
```hide_directive-->

When running the service, you can access the Swagger UI documentation at:

```bash
http://{service-ip}:8192/docs
```

## 1. Health API
**GET /v1/health**

**Description:**
Health check endpoint.

**Response:**
A response indicating the service status, version and a descriptive message.

**Response Example Value**

```json
{
  "message": "Service is running smoothly.",
  "status": "healthy",
  "version": "1.0.0"
}
```

## 2. Models API

**GET /v1/models**

**Description:**
Get a list of available Whisper model variants that can be used for summarization.

This endpoint returns all the llm & vlm models that are configured in the service and available for summarization requests, along with detailed information including display names, descriptions, and the default model that is used when no specific model is requested.

**Response:**
A response with the list of available models with their details and the default model

**Response Example Value**

```json
{
  "llms": [
    {
      "base_url": "http://localhost:41090/v1",
      "description": "Large Language Models for summarization",
      "display_name": "Qwen/Qwen3-32B-AWQ",
      "model_id": "Qwen/Qwen3-32B-AWQ"
    }
  ],
  "vlms": [
    {
      "base_url": "http://localhost:41091/v1",
      "description": "Vision and Language Models for summarization",
      "display_name": "Qwen/Qwen2.5-VL-7B-Instruct",
      "model_id": "Qwen/Qwen2.5-VL-7B-Instruct"
    }
  ]
}
```

## 3. Summarization API

**POST /v1/summary**

**Description:**
Generate a summary text from a video file to describe its content.

The endpoint accepts three input combinations:

- **Video only** — normal VLM captioning per chunk, then hierarchical LLM summary.
- **Video + subtitles** — VLM captioning with the matching subtitle text injected into each chunk prompt as extra context.
- **Subtitles only (caption-only)** — set `video` to `"none"` and provide `video_subtitles`; the VLM is skipped and each subtitle segment becomes a chunk description, then the LLM produces the summary/report. Useful for aggregating pre-built event logs (e.g. a day of motion events) into a report.

**Request Parameters**
Request parameters for the summarization endpoint

- **video**: *Required.*. Path to the video file, support 'file:/', 'http://', 'https://' and local path. Local paths must be within one of the JSON-array directories configured by `VIDEO_ALLOWED_PATHS` (default: `[/app, /tmp]`). Set to the string `"none"` for caption-only mode (requires `video_subtitles`).
- **Remote video URL policy**: The host must resolve to public addresses from the service environment. Private, loopback and link-local targets are rejected by SSRF protection, including internal DNS names that resolve to such addresses. DNS resolution failures are also rejected before a job is created. For internal media, use a service-visible local file under `VIDEO_ALLOWED_PATHS`; the local-file allowlist does not permit private remote URLs. `PROMPT_URL_ALLOWLIST` applies only to prompt content, not video downloads.
- **PROMPT_URL_ALLOWLIST**: Deployment environment variable containing a JSON array of exact HTTPS prompt URLs permitted for dynamic-task `content.url` input. It defaults to `[]`; configure each permitted URL explicitly.
- **video_subtitles**: *Optional*. Subtitles in SubRip (.srt) format, as one of `{"path": "/app/subs.srt"}` (a local .srt file readable by the service, e.g. after `docker cp` — mirrors the local-path support of `video`), `{"url": "https://..."}`, `{"text": "<srt>"}`, or `{"b64gzip": "<base64 of gzipped srt>"}`. Required when `video` is `"none"`. Local file, inline text and `b64gzip` inputs are capped by `MAX_SUBTITLE_BYTES`.
- **task**: *Optional*. Prompt task selecting the summarization flavor. Built-in values: `"summary"` (English, default) and `"summary_zh"` (Chinese). Any other value must be a dynamic task registered via the Prompt Tasks API (see section 4); unknown names are rejected.
- **prompt**: *Optional*. User prompt to guide summarization details.
- **method**: *Optional*. Summarization method, choices: ["SIMPLE", "USE_VLM_T-1", "USE_LLM_T-1", "USE_ALL_T-1"]. Default as *"USE_ALL_T-1"*. Each method definition:
  - **SIMPLE**: Simple summarization, do not incorporate time dependency between consecutive chunks
  - **USE_VLM_T-1**: Incorporate time dependency between consecutive chunks for VLM inference.
  - **USE_LLM_T-1**: Incorporate time dependency between consecutive chunks for LLM inference.
  - **USE_ALL_T-1**: Incorporate time dependency between consecutive chunks for both VLM and LLM inference.
- **processor_kwargs**: *Optional*. Summarization processing parameters. Currently supported items:
  - **process_fps**: Extract frames at process_fps for input video. Default as *1*.
  - **levels**: Specify total levels for hierarchical summarization. Default as *3*.
  - **level_sizes**: Specify chunk group size for each level, must match with `levels`. Default as *[1, 6, -1]*, -1 means using single group at the level.
  - **chunking_method**: video chunking algorithm, choices: ["pelt", "uniform"], Default as *"pelt"*. Call video-chunking-utils with specific method, pelt with scene-switch based video chunking; uniform with 15s duration for video chunking.
  - **chunk_duration**: uniform chunking only, seconds per chunk. Default from `UNIFORM_CHUNK_CONFIG` (15s).
  - **initial_pen**, **max_iteration**, **max_frame_size**, **sample_fps**, **min_avg_duration**, **max_avg_duration**, **min_chunk_duration**: pelt chunking only, same names and meaning as in `video_chunking.PeltChunking`. Defaults from `PELT_CHUNK_CONFIG`.

  Chunking parameters apply to this request only.

**POST /v1/summary/jobs**

Same request body as `POST /v1/summary`, but runs as an async job: returns `202` at once with `{"job_id", "type": "summary", "status": "queued"}`. Follow the job with the Jobs API (section 5); chunk captions and macro summaries arrive as events while the job runs, and the response `POST /v1/summary` would return is in the job's `result` once it completed. Returns `503` when the job backend (Redis) is unavailable.

**Response**
A response with the processing status and summary output.

**Response Example Value**

- Successful Response. Code: 200

```json
{
  "status": "completed",
  "summary": "string",
  "message": "string",
  "job_id": "string",
  "video_name": "string",
  "video_duration": 0,
  "usage": {
    "prompt_tokens": 0,
    "image_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0
  }
}
```

- Bad Request. Code: 400

```json
{
  "details": "Invalid file format",
  "error_message": "Summarization failed!"
}
```

- Internal Server Error. Code: 500

```json
{
    "details":"An error occurred during Summarization. Please check logs for details.",
    "error_message":"Summarization failed!"
}
```

## 4. Prompt Tasks API

A **task** bundles up to four prompt sections used across the summarization hierarchy:

- `GLOBAL_PROMPT` — final whole-video summary / report. **Required.**
- `LOCAL_PROMPT` — per-chunk (per-clip) description. **Required.**
- `MACRO_CHUNK_PROMPT` — mid-level aggregation over a time range. *Optional* — a generic default is used if omitted.
- `T_MINUS_1_PROMPT` — previous-chunk context for temporal coherence. *Optional* — a generic default is used if omitted.

**Registration is forgiving** (avoidable errors are auto-fixed rather than rejected):

- Only `GLOBAL_PROMPT` + `LOCAL_PROMPT` are required; the other two sections are auto-filled from generic defaults when omitted.
- Missing placeholders are auto-scaffolded: `MACRO_CHUNK_PROMPT`/`LOCAL_PROMPT` get `{st_tm}`/`{end_tm}`, `T_MINUS_1_PROMPT` gets `{dur}`/`{st_tm}`/`{end_tm}`/`{past_summary}`, and `{question}`/`{chunk_subtitle}` are appended where absent (they render only when supplied at request time).
- Recognized placeholders are `{question, st_tm, end_tm, dur, past_summary, chunk_subtitle}`. **Any other `{...}` (e.g. example JSON or code) is treated as literal text** and rendered as-is — it will not break registration.

Only two tasks are **built-in**: `summary` (English) and `summary_zh` (Chinese). Any other task is **dynamic** — registered at runtime through the endpoints below and persisted under the service cache directory (`VIDEO_SUMMARY_CACHE`, default `~/.cache/.multilevel-video-understanding/tasks/`). Built-in tasks cannot be modified or deleted.

**GET /v1/tasks** — list all tasks (built-in + dynamic).

```json
{
  "tasks": [
    {"name": "summary", "source": "builtin", "description": "General-purpose video summarization ..."},
    {"name": "summary_zh", "source": "builtin", "description": "General-purpose video summarization (Chinese prompts)."},
    {"name": "fridge_monitor", "source": "dynamic", "description": "Fridge monitor + daily report (EN)."}
  ]
}
```

**GET /v1/tasks/{name}** — return the four prompt sections for a task as a single anchor-style `content` string (round-trip safe: it can be re-submitted as `content.text`). Works for built-in and dynamic tasks.

**POST /v1/tasks** — register a new dynamic task. `task_name` must be lowercase ascii (`^[a-z][a-z0-9_]{1,63}$`) and must not collide with a built-in.

- `mode: "full"` — supply the sections via `content` (at minimum `GLOBAL_PROMPT` + `LOCAL_PROMPT`):

```json
{
  "task_name": "fridge_monitor",
  "mode": "full",
  "content": {
    "text": "GLOBAL_PROMPT = '''...'''\n\nMACRO_CHUNK_PROMPT = '''...{st_tm}...{end_tm}...'''\n\nLOCAL_PROMPT = '''...{st_tm}...{end_tm}...'''\n\nT_MINUS_1_PROMPT = '''...{dur}...{st_tm}...{end_tm}...{past_summary}...'''"
  }
}
```

  `content` may instead be `{"url": "https://.../task.txt"}` (HTTPS only, ≤ 256 KB, SSRF-protected). Omitted optional sections and missing placeholders are auto-filled (see "Registration is forgiving" above), then the sections are render-validated before persisting. On failure the error names the offending `section` and includes a `hint`.

- `mode: "autogen"` — the service's own LLM drafts all four sections from a natural-language `description`:

```json
{"task_name": "playground_safety", "mode": "autogen", "description": "Detect unsafe playground behavior for toddlers."}
```

Success returns `201` with the task detail (same shape as GET `/{name}`). Conflicts return `409` (`builtin_conflict` / `already_registered`); malformed content returns `400`/`422`.

**PATCH /v1/tasks/{name}** — rename (`new_task_name`), change `description`, and/or regenerate sections (`mode` + `description`/`content`). At least one field required. Built-ins return `403 builtin_immutable`.

**DELETE /v1/tasks/{name}** — delete a dynamic task (`204`). Built-ins return `403 builtin_immutable`; unknown names return `404`.

## 5. Jobs API

Async jobs (`POST /v1/summary/jobs`) run in a job worker and are tracked in Redis. The worker runs inside the service container by default (`SERVICE_ROLE=all`); see [Get Started](./get-started.md) for the settings. Without a reachable Redis the service still starts and `POST /v1/summary` keeps working, but the endpoints below return `503`.

A job moves through `queued` → `running` → `completed` | `failed` | `cancelled`. Job records and events are kept for `JOB_EVENT_TTL_S` (default 7 days) after a job ends.

**GET /v1/jobs?status=&type=&limit=&cursor=** — list jobs, newest first. `next_cursor` is returned when there are more pages.

**GET /v1/jobs/{job_id}** — job status and progress:

```json
{
  "job_id": "7f7cc9c417b648a6961284fba4ff5d95",
  "type": "summary",
  "status": "running",
  "stage": "caption",
  "progress": {"captions_done": 19, "captions_total": 61, "phase_pct": 31.1, "overall_pct": 26.0},
  "eta_s": 271.8,
  "error": null,
  "attempt": 1,
  "result": null,
  "created_at": 1797500148.77, "updated_at": 1797500171.69, "started_at": 1797500149.09, "finished_at": null
}
```

Stages of a summary job: `chunking` → `caption` (one VLM call per micro chunk) → `macro` → `global`.

**GET /v1/jobs/{job_id}/events?cursor=&limit=** — incremental events after `cursor`. Poll with the returned `next_cursor`; `finished` becomes `true` once the job ended and every event was returned.

```json
{
  "events": [
    {"id": "1797500171695-0", "ts": 1797500171.69, "type": "chunk_caption",
     "data": {"chunk_id": 2, "start": 120.0, "end": 180.0, "text": "The user opens a web browser ..."}}
  ],
  "next_cursor": "1797500171695-0",
  "finished": false
}
```

Event types:

| type | data |
|---|---|
| `stage_started` / `stage_finished` | `stage`, plus e.g. `total`, `num_chunks`, `chunking` |
| `chunk_caption` | `chunk_id`, `start`, `end`, `text` |
| `macro_summary` | `level`, `chunk_id`, `start`, `end`, `text`, `is_global` |
| `log` | `level`, `msg` — service logs of this job (level ≥ `JOB_LOG_EVENT_LEVEL`) |
| `retry` | `attempt`, `reason` — the job runs again (resume, or worker restart) |
| `error` / `completed` / `cancelled` | terminal; `error` carries `message` |

**GET /v1/jobs/{job_id}/stream** — the same events as Server-Sent Events, pushed as they happen (`id:` = event id, `event:` = type, `data:` = `{"ts", "data"}`). Reconnect with the `Last-Event-ID` header (or `?cursor=`) to continue where the connection dropped. The stream closes after the terminal event.

```bash
curl -N http://{service-ip}:8192/v1/jobs/{job_id}/stream
```

**POST /v1/jobs/{job_id}/cancel** — cancel a queued or running job. A queued job is cancelled at once; a running job reports `cancelled` shortly after. `409` if the job already ended.

**POST /v1/jobs/{job_id}/resume** — run a `failed` or `cancelled` job again. Chunk captions finished by earlier attempts are reused, only the missing ones are sent to the VLM. `409` for other states.

Jobs survive service restarts: a job interrupted by a graceful shutdown continues when the worker starts again, and a job whose worker died is re-queued once its heartbeat is stale (about `4 × JOB_HEARTBEAT_S`). Both reuse finished chunk captions.

A reference client (polling and SSE) is in [`examples/summary_client.py`](../../examples/summary_client.py).

## 6. Memory API

A **memory** is a structured description of one long video (chapters, scenes, people and objects, events, relations, on-screen text, plus the per-chunk captions it was built from), constructed once and reused for any number of questions. Construction runs as a job (section 5) in four stages: `caption` (one VLM caption per chunk), `phase1` (skeleton: chapters, scenes, cast), `phase2` (events and relations), `phase3` (people checked in frames).

Memories are cached under `VIDEO_SUMMARY_CACHE/memory/`. A memory is identified by the video **content** (a hash of 16 sampled frames) and the configuration, so the same video under another name or path reuses it. Its id reads `<video name>-<video hash>-<config hash>`.

**POST /v1/memory** — construct a memory, or reuse an existing one.

```json
{
  "video": "/app/videos/match.mp4",
  "profile": "1.0.0",
  "force_rebuild": false,
  "processor_kwargs": {"chunking_method": "uniform", "chunk_duration": 60}
}
```

- **video**: same forms as `POST /v1/summary`.
- **Remote video URLs**: the public-host policy of section 3 also applies here; a rejected URL returns `400` without creating a job. Local media must be placed in a service-visible directory under `VIDEO_ALLOWED_PATHS`.
- **profile**: memory profile version. `1.0.0`: 60 s uniform captions, then phases 1-3.
- **processor_kwargs**: chunking only (`chunking_method`, `chunk_duration`, `process_fps`, and the pelt parameters of section 3). Other keys return `400`. Different chunking gives a different memory. Results were validated with the profile defaults.
- Responses: `200 {"status": "ready", "memory_id", "overview"}` when the memory exists (`overview`: the memory's description of the whole video); `202 {"status": "queued" | "running", "memory_id", "job_id"}` otherwise (a request for a memory that is already being built joins that job). For a URL video, `memory_id` is set on the job once the video was downloaded and hashed. `507` when free disk space is below `MEMORY_MIN_FREE_GB`.

Follow the job like any other: progress per stage, `chunk_caption` events while captions are produced. An interrupted construction resumes where it stopped (finished captions and phases are kept).

**Text-only memory from subtitles** — with `"video": "none"` and `video_subtitles` (same forms as `POST /v1/summary`: `{"path"|"url"|"text"|"b64gzip": ...}`, SubRip), the subtitles are cut into `chunk_duration` windows (default 60 s; the only accepted `processor_kwargs` key) that stand in for the frame captions; phases 1-2 run as usual and phase 3 skips its frame looks. The memory is identified by the subtitle content. It has no frames: its units carry no `frame_times` and questions are answered without clips. `video_subtitles` together with a real video returns `400` (the captions of profile `1.0.0` do not take subtitles).

```json
{"video": "none", "video_subtitles": {"path": "/app/subs/episode1.srt"}, "processor_kwargs": {"chunk_duration": 60}}
```

**POST /v1/memory/import** — register a memory built elsewhere, in the format `GET /v1/memory/{memory_id}/state` returns.

```json
{
  "name": "episode1",
  "video": "/app/videos/episode1.mp4",
  "profile": "1.0.0",
  "state": {"duration": 1800, "overview": "...", "chapters": [...], "scenes": [...], "entities": [...], "events": [...], "relations": []},
  "overwrite": false
}
```

- The state is checked, never repaired: scenes tile `0..duration`, every span lies inside the video, every event sits in its scene, all entity / scene / event references resolve, ids are unique. Problems are listed in the `400` response.
- **video** is optional; without it the memory is text-only (answers without clips).
- `201 {"status": "ready", "memory_id", "overview"}`; `409` if the same memory exists (pass `overwrite: true`); `413` above `MEMORY_IMPORT_MAX_MB`.

**GET /v1/memory** — list memories. **GET /v1/memory/{memory_id}** — metadata: video, `overview`, profile, chunking, models, per-stage results, memory size, usage, `complete`, `pinned`.

**GET /v1/memory/{memory_id}/captions?since=-1&limit=200** — chunk captions (`chunk_id`, `start`, `end`, `text`), available while the memory is being built. Page with `next_since`.

**GET /v1/memory/{memory_id}/state** — the memory itself (scenes, entities, events, relations, overview). `409` until complete.

**GET /v1/memory/export?ids=<id>&ids=<id>...** — download complete memories as a zip: one folder per memory with `manifest.json`, `state.json` (importable with `POST /v1/memory/import` or `scripts/helpers/import_memories.py`) and `captions.jsonl`.

**PATCH /v1/memory/{memory_id}** `{"pinned": true}` — pinned memories are never deleted by cleanup or `DELETE /v1/memory`.

**DELETE /v1/memory/{memory_id}?force=false** — delete one memory; `409` while it is being built unless `force=true` (cancels the job first).

**DELETE /v1/memory?confirm=true[&include_pinned=false][&older_than_days=N][&incomplete_only=false]** — delete many memories; returns `{"deleted", "freed_bytes", "skipped"}`. Memories being built are always skipped.

Automatic cleanup (off by default): with `MEMORY_AUTO_CLEANUP=true`, every `MEMORY_CLEANUP_INTERVAL_H` hours and after each construction, memories not accessed for `MEMORY_RETAIN_MAX_DAYS` days are deleted, then the least recently used beyond `MEMORY_RETAIN_MAX_COUNT` (0 disables a rule; pinned and building memories are kept).

## 7. Memory Query API

A question is **indexed** against a memory step by step; the client ranks the units, chooses the clips and answers with its own models. **The service never computes embeddings and never answers.** `examples/memory_mcqa_client.py` (with `examples/memory_answer.py`) is a complete multiple-choice client: Cosmos-Embed1 on a GPU or ViCLIP-B as an OpenVINO package on the CPU, the fusion weights and clip choice of the validated recipe, and the answer from the client's own OpenAI-compatible vision model.

| Step | Endpoint | Input → output |
|---|---|---|
| index | `GET /v1/memory/{id}/index` | → the query index: units, events, entities, scenes, captions (what clip choice and the answer prompt use) |
| units | `GET /v1/memory/{id}/units` | → `[{unit_id, span, text, frame_times}]`: 20 s units with the text and 8 frame times to embed (no frame times for a text-only memory) |
| contract | `POST /v1/memory/{id}/query/contract` | `{question, options?}` → `{question, contract, times, embed: {base, subs, anchor}, ops}` |
| graph-ops | `POST /v1/memory/{id}/query/graph-ops` | `{ops: [...]}` → `{results: {op_id: {units, ...}}}` |

- **contract**: one LLM call that states what evidence the question needs: `target`, `anchors` (cast entities, events, on-screen text), `constraint` (before / after / first / last / nth), `scope`, `sub_queries`. `embed` lists the texts to embed; `ops` the graph operators that follow from the contract alone.
- **graph-ops** (evaluated on the memory graph, no model): `time_window {windows}`, `entity {entity_id, include_where}`, `ocr {needles}`, `occurrence {entity_id, k}` (k-th appearance; 0 first, -1 last), `stretch {anchor_units, k, gap_s}`, `order {anchor_unit, relation: before|after, window_s}`, `intersect {ops}`.
- The dashboard (`/dashboard/`, section "Index the memory") runs these steps for a typed question and highlights the anchors and matched events on the graph.
