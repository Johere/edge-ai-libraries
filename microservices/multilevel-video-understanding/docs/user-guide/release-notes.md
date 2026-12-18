# Release Notes: Multi-level Video Understanding

## Version 2026.3

**Release Date**: TBD

This release adds **long-video memory** — a structured, reusable description of a video that answers any number of questions — and runs long work as **async jobs** that can be followed, cancelled and resumed.

**New**:

- **Long-video memory** (`/v1/memory`): build the memory of a video once (chunk captions, then an overview, chapters, scenes, people and objects, events, relations, on-screen text; people checked in frames) and reuse it. Memories are cached on disk and found again by video content, so the same video under another name or path is not rebuilt. List, pin, delete, clear, and optional automatic cleanup by age or count.
- **Indexing questions against a memory** (`/v1/memory/{id}/index`, `/units`, `/query/contract`, `/query/graph-ops`): the evidence contract of a question and typed graph operators on the memory. Ranking, clip choice and answering stay on the client; `examples/memory_mcqa_client.py` is a complete multiple-choice client (Cosmos-Embed1 on a GPU or ViCLIP-B with OpenVINO on the CPU, its own vision model for the answer).
- **Video memory dashboard** (`/dashboard/`): browse memories with a memory card (overview, video, models, build time), a clickable timeline graph of each (chapters, scenes, events, entities, relations), the memory as text pages, how a question is indexed by the query APIs with the evidence highlighted, and zip download of selected memories.
- **Text-only memories**: build a memory from subtitles alone (`video: "none"` + subtitles), or import a memory built elsewhere (`/v1/memory/import`).
- **Async jobs** (`/v1/jobs`, `/v1/summary/jobs`): progress, stage and ETA; chunk captions while the job runs (polling or Server-Sent Events); cancel and resume, with finished captions kept. Jobs use a bundled Redis; one image runs the API and the worker (`SERVICE_ROLE`).
- **Chunking per request**: `chunk_duration` and the PELT parameters can be set in `processor_kwargs` of each request.

**Fixed**:

- A chunk starting past the end of the decodable video is now dropped instead of being sent to the VLM.
- A chunk with a single frame is sent as two frames (Qwen-VL rejects one-frame videos).

## Version 2026.2

**Release Date**: September 9, 2026

This release moves the pipeline to **on-device AI services** and adds runtime-extensible prompt tasks and subtitle-aware summarization.

**New**:

- **On-device AI Services**: vLLM-IPEX-serving and multilevel-video-understanding run locally on a single Intel® PTL 358H host with shared system RAM — no discrete accelerator or remote inference cluster. A single `Qwen3.5-35B-A3B` model serves both the VLM (captioning) and LLM (aggregation) roles from one OpenAI-compatible endpoint.
- **Dynamic prompt tasks**: register/update/delete custom summarization tasks at runtime via the `/v1/tasks` API. Two built-in tasks ship by default — `summary` (English) and `summary_zh` (Chinese); everything else is user-registered.
- **Subtitle-aware summarization**: pass subtitles alongside a video for extra per-chunk context, or run **caption-only** mode (`video: "none"` + subtitles) to summarize a pre-built event log without any VLM inference.
- **Single env file**: all deployment variables consolidated in `docker/set_env.sh`, with a default 64 GB / 32 GB-swap on-device profile.

**HW used for validation**:

- Intel® Core™ Ultra (Panther Lake, PTL 358H) with integrated GPU sharing system RAM
- 64 GB system RAM + 32 GB swap

## Previous Releases

- [Release Notes 2025](./release-notes/release-notes-2025.md)

<!--hide_directive
:::{toctree}
:hidden:

Release Notes 2025 <release-notes/release-notes-2025.md>

:::
hide_directive-->
