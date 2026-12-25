# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""arq job functions. Each one hands its body to ``runner.run_job``."""

import asyncio
import os
import time
from typing import Any, Dict

from video_analyzer.core.summarizer import ModelConfig, VideoSummarizer
from video_analyzer.jobs.runner import JobHandle, run_job
from video_analyzer.jobs.schemas import JobEventType
from video_analyzer.schemas.state import SummarizationStatus
from video_analyzer.utils.file_utils import download_to_temp


async def run_summary_job(ctx: Dict[str, Any], job_id: str) -> None:
    await run_job(ctx, job_id, summarize_body)


async def run_memory_construct_job(ctx: Dict[str, Any], job_id: str) -> None:
    from video_analyzer.memory.construct import construct_body
    await run_job(ctx, job_id, construct_body)


async def _previous_captions(handle: JobHandle) -> Dict[int, Dict[str, Any]]:
    """Captions an earlier attempt of this job already produced, from its event stream."""
    captions = {}
    for event in await handle.store.all_events(handle.job_id, JobEventType.CHUNK_CAPTION):
        captions[int(event.data["chunk_id"])] = event.data
    return captions


async def summarize_body(handle: JobHandle) -> Dict[str, Any]:
    """Async counterpart of POST /v1/summary. The request was validated when the job was submitted."""
    request = handle.request
    model_cfg = ModelConfig()
    video = request.get("video")
    video_path = "none" if not video or str(video).lower() == "none" else video

    temp_video_path = None
    try:
        await handle.set_stage("chunking")
        if video_path != "none":
            temp_video_path = await asyncio.to_thread(download_to_temp, video_path)
            if temp_video_path:
                video_path = temp_video_path

        counts = {"caption_done": 0, "caption_total": 0, "units_done": 0, "units_total": 0, "reused": 0}
        started = {"caption": None}

        async def on_event(event_type: str, data: Dict[str, Any]) -> None:
            if event_type == "stage_started":
                await handle.set_stage(data["stage"], **{k: v for k, v in data.items() if k != "stage"})
                if data["stage"] == "caption":
                    counts["caption_total"] = data["total"]
                    started["caption"] = time.time()
                    await _report(handle, counts, None)      # show the totals (and reused captions) at once
                elif data["stage"] == "macro" and "level" in data:
                    counts["units_total"] += data["total"]  # auto levels: each level is known once planned
                    await _report(handle, counts, started["caption"])
                return
            if event_type == "stage_finished":
                await handle.finish_stage(data["stage"])
                return
            if event_type == "chunk_caption":
                counts["caption_done"] += 1
                await handle.emit(JobEventType.CHUNK_CAPTION, data)
            elif event_type == "macro_summary":
                await handle.emit(JobEventType.MACRO_SUMMARY, data)
            counts["units_done"] += 1
            await _report(handle, counts, started["caption"])

        summarizer = await asyncio.to_thread(
            VideoSummarizer,
            task=request["task"],
            video_path=video_path,
            user_prompt=request.get("prompt"),
            video_subtitles=request.get("video_subtitles"),
            method=request["method"],
            vlm_model_name=model_cfg.VLM_MODEL_NAME,
            llm_model_name=model_cfg.LLM_MODEL_NAME,
            vlm_base_url=model_cfg.VLM_BASE_URL,
            llm_base_url=model_cfg.LLM_BASE_URL,
            vlm_api_key=model_cfg.VLM_API_KEY,
            llm_api_key=model_cfg.LLM_API_KEY,
            on_event=on_event,
            **(request.get("processor_kwargs") or {}),
        )
        await handle.finish_stage("chunking", num_chunks=len(summarizer.chunklist_dict[0]),
                                  chunking=summarizer.chunking_params)

        # One unit per model call: each micro chunk, each macro chunk, and the global summary
        if summarizer.rootLevel is None:
            # auto levels: the macro levels are added as they are planned
            counts["units_total"] = len(summarizer.chunklist_dict[0]) + 1
        else:
            counts["units_total"] = (len(summarizer.chunklist_dict[0])
                                     + sum(len(summarizer.chunklist_dict[lv]) for lv in range(1, summarizer.rootLevel))
                                     + (1 if summarizer.rootLevel > 0 else 0))
        # A resumed or restarted job skips the chunks an earlier attempt already captioned
        reused = summarizer.apply_prefilled_captions(await _previous_captions(handle))
        if reused:
            counts["caption_done"] = counts["units_done"] = counts["reused"] = reused
            await handle.emit(JobEventType.LOG, {"level": "INFO",
                                                 "msg": f"Reusing {reused} chunk captions from the previous attempt"})

        job_id, response = await summarizer.summarize()
        summary = response["summary"]
        failed = summary.startswith("Error:")
        return {
            "status": (SummarizationStatus.FAILED if failed else SummarizationStatus.COMPLETED).value,
            "summary": summary,
            "message": "Summarization generated error ouputs." if failed else "Summarization completed successfully",
            "job_id": handle.job_id,
            "video_name": request.get("video"),
            "video_duration": response["video_duration"],
            "usage": response.get("usage"),
            "levels": response.get("levels"),
            "level_sizes": response.get("level_sizes"),
        }
    finally:
        if temp_video_path:
            try:
                os.unlink(temp_video_path)
            except OSError:
                pass


async def _report(handle: JobHandle, counts: Dict[str, int], caption_started_at) -> None:
    handle.progress.captions_done = counts["caption_done"]
    handle.progress.captions_total = counts["caption_total"]
    total = counts["units_total"] or 1
    done_here = counts["units_done"] - counts["reused"]     # throughput only counts work done in this attempt
    eta = None
    if caption_started_at and done_here > 0:
        eta = (time.time() - caption_started_at) / done_here * (total - counts["units_done"])
    if counts["caption_done"] < counts["caption_total"]:
        phase_done, phase_total = counts["caption_done"], counts["caption_total"]
    else:
        phase_done, phase_total = counts["units_done"] - counts["caption_total"], total - counts["caption_total"]
    await handle.report(phase_done=phase_done, phase_total=phase_total,
                        overall_pct=100.0 * counts["units_done"] / total, eta_s=eta)
