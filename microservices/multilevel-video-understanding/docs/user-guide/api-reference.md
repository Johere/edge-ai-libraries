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
  - **levels**: Total levels for hierarchical summarization, or *"auto"* (default): after the chunks are captioned, each level groups as many summaries as fit in the model context, so the fewest model calls are used. A video that fits in one chunk takes a single VLM call. The context length is read from the model serving, or set with the `MODEL_SERVING_CONTEXT_LEN` environment variable.
  - **level_sizes**: Chunk group size for each level, must match with an integer `levels`; ignored with *"auto"*. Default as *[1, 6, -1]*, -1 means using single group at the level.
  - **chunking_method**: video chunking algorithm, choices: ["pelt", "uniform"], Default as *"pelt"*. Call video-chunking-utils with specific method, pelt with scene-switch based video chunking; uniform with 15s duration for video chunking.
  - **global_with_subtitles**: With `video_subtitles`, the global summary also reads the subtitles of the whole video (more accurate). Default as *true*. With `"auto"` levels, subtitles over 80% of the model context are rejected with `413`; set *false* to make the global summary from the chunk summaries only.
  - **chunk_duration**: uniform chunking only, seconds per chunk. Default from `UNIFORM_CHUNK_CONFIG` (15s).
  - **initial_pen**, **max_iteration**, **max_frame_size**, **sample_fps**, **min_avg_duration**, **max_avg_duration**, **min_chunk_duration**: pelt chunking only, same names and meaning as in `video_chunking.PeltChunking`. Defaults from `PELT_CHUNK_CONFIG`.

  Chunking parameters apply to this request only.

If the client disconnects (for example, `curl` interrupted with Ctrl+C), `POST /v1/summary` stops the summarization. To keep it running without a client, use `POST /v1/summary/jobs`.

**POST /v1/summary/jobs**

Same request as `POST /v1/summary`, run as an async job: returns `202 {"job_id", "type", "status"}` at once. Follow it with the Jobs API (section 5); the summary is in the job's `result`.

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
  },
  "levels": 3,
  "level_sizes": [1, 11, -1]
}
```

`levels` and `level_sizes` are the ones used for this summary; with `"auto"` they show the chosen structure.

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

Async jobs (`POST /v1/summary/jobs`, `POST /v1/memory`) run in a job worker and need Redis (see [Get Started](./get-started.md)); without it these endpoints return `503`. A job moves through `queued` → `running` → `completed` | `failed` | `cancelled`.

**GET /v1/jobs?status=&type=&limit=&cursor=** — list jobs, newest first.

**GET /v1/jobs/{job_id}** — status, stage, progress and, once completed, the result:

```json
{
  "job_id": "7f7cc9c417b648a6961284fba4ff5d95",
  "type": "summary",
  "status": "running",
  "stage": "caption",
  "progress": {"captions_done": 19, "captions_total": 61, "phase_pct": 31.1, "overall_pct": 26.0},
  "eta_s": 271.8,
  "attempt": 1,
  "result": null,
  "created_at": 1797500148.77, "started_at": 1797500149.09, "finished_at": null, "run_seconds": 22.6
}
```

**GET /v1/jobs/{job_id}/events?cursor=&limit=** — events after `cursor` (poll with the returned `next_cursor`). **GET /v1/jobs/{job_id}/stream** — the same events as Server-Sent Events; reconnect with `Last-Event-ID`.

| type | data |
|---|---|
| `stage_started` / `stage_finished` | `stage`, … |
| `chunk_caption` | `chunk_id`, `start`, `end`, `text` |
| `macro_summary` | `level`, `chunk_id`, `start`, `end`, `text`, `is_global` |
| `log` | `level`, `msg` |
| `retry` | `attempt`, `reason` |
| `error` / `completed` / `cancelled` | terminal; `error` carries `message` |

**POST /v1/jobs/{job_id}/cancel** — cancel a queued or running job. **POST /v1/jobs/{job_id}/resume** — run a failed or cancelled job again; finished work (e.g. chunk captions) is reused.

`examples/summary_client.py` is a reference client.

## 6. Memory API

A **memory** is a structured description of one long video — overview, chapters, scenes, people and objects, events, relations, on-screen text — built once and reused for any number of questions. It is identified by the video content and the configuration, so the same video under another name or path is not built again.

**POST /v1/memory** — construct a memory (as a job), or reuse an existing one.

```json
{"video": "/app/videos/match.mp4", "profile": "1.0.0", "force_rebuild": false, "processor_kwargs": {"chunk_duration": 60}}
```

- **video**: same forms as `POST /v1/summary`. `"none"` with `video_subtitles` (same forms as `POST /v1/summary`) builds a text-only memory from subtitles. Remote URLs follow the policy of section 3; a rejected URL returns `400` without creating a job.
- **processor_kwargs**: chunking parameters only (section 3).
- Returns `200 {"status": "ready", "memory_id", "overview"}` when the memory exists, otherwise `202 {"status", "memory_id", "job_id"}`.

**POST /v1/memory/import** — register a memory built elsewhere, in the format of `GET /v1/memory/{memory_id}/state`: `{"name", "video"?, "state", "overwrite"?}`. Returns `201 {"status": "ready", "memory_id", "overview"}`; an invalid state returns `400` with the problems.

| Method | Path | |
|---|---|---|
| GET | `/v1/memory` · `/v1/memory/{memory_id}` | list memories · metadata (video, overview, models, build stages, size, pinned; `caption_gaps`: parts of the video that could not be captioned) |
| GET | `/v1/memory/{memory_id}/state` | the memory |
| GET | `/v1/memory/{memory_id}/captions` | chunk captions, also while the memory is being built |
| GET | `/v1/memory/export?ids=…` | download memories as a zip |
| PATCH | `/v1/memory/{memory_id}` | `{"pinned": true}`: never removed by cleanup |
| DELETE | `/v1/memory/{memory_id}` · `/v1/memory?confirm=true` | delete one memory · many memories |

## 7. Memory Query API

These endpoints index a question against a memory. The service does not compute embeddings or generate the answer: the client ranks the units with its own embedder and answers with its own vision model. `examples/memory_mcqa_client.py` is a complete multiple-choice client.

| Endpoint | Input → output |
|---|---|
| `GET /v1/memory/{id}/index` | the query index of the memory (units, events, entities, scenes, captions) |
| `GET /v1/memory/{id}/units` | `[{unit_id, span, text, frame_times}]`: what the client embeds |
| `POST /v1/memory/{id}/query/contract` | `{question, options?}` → the evidence the question needs (target, anchors, constraint, scope), texts to embed, graph operators |
| `POST /v1/memory/{id}/query/graph-ops` | `{ops: [...], weights?}` → units matched by each operator (`time_window`, `entity`, `ocr`, `occurrence`, `stretch`, `order`, `intersect`), a score per unit, and the resident memory map (overview, timeline, cast) |

## 8. Videos API

Upload a video to the service and pass the returned `video` path to `POST /v1/summary`, `/v1/summary/jobs` or `/v1/memory`. Unless uploaded with `persist=true`, a video is deleted once a job using it completed; unused uploads are removed after `VIDEO_ASSET_TTL_H` hours.

| Method | Path | |
|---|---|---|
| POST | `/v1/videos` | multipart `file`, `persist` (default `false`) → `201 {asset_id, video, filename, size_bytes, persist}` |
| GET | `/v1/videos` · `/v1/videos/{asset_id}` | list uploads · one upload |
| PATCH | `/v1/videos/{asset_id}` | `{"persist": true}`: keep it after use |
| DELETE | `/v1/videos/{asset_id}` | delete an upload |
