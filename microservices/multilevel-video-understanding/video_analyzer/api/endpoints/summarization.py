# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import asyncio
import traceback

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from video_analyzer.schemas.summarization import (
    ErrorResponse,
    SummarizationResponse,
    SummarizationRequest,
    SummarizerParamsManager,
)
from video_analyzer.schemas.state import SummarizationStatus
from video_analyzer.core.summarizer import ModelConfig, VideoSummarizer
from video_analyzer.api.deps import get_job_backend
from video_analyzer.jobs.backend import JobBackend
from video_analyzer.jobs.schemas import JobSubmitResponse, JobType
from video_analyzer.utils.logger import logger
from video_analyzer.utils.file_utils import validate_video_path, download_to_temp
from video_analyzer.utils.video_assets import AssetStore

router = APIRouter()
model_cfg = ModelConfig()

CLIENT_CLOSED_REQUEST = 499       # nginx's code for a request the client gave up on; never received


class ClientDisconnected(Exception):
    pass


async def _wait_disconnect(http_request: Request) -> None:
    # the body was already read into the request model: the next ASGI message is the disconnect
    while (await http_request.receive())["type"] != "http.disconnect":
        pass


class _DisconnectWatch:
    """Cancels the work of a request when its client disconnects: nobody would receive the result.
    Same pattern as vLLM's with_cancellation (request.is_disconnected does not work with middleware).
    Cancelling the model calls closes their connections, so the model server stops them too."""

    def __init__(self, http_request: Request):
        self._listener = asyncio.ensure_future(_wait_disconnect(http_request))

    async def run(self, awaitable):
        task = asyncio.ensure_future(awaitable)
        try:
            await asyncio.wait({task, self._listener}, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                return task.result()
            raise ClientDisconnected()
        finally:
            # also when this request itself is cancelled: never leave the work running on its own
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def close(self) -> None:
        self._listener.cancel()


def _validate_request(request: SummarizationRequest) -> str:
    """
    Validate method, task and video input of a summarization request.

    Returns:
        The validated video path, or "none" in caption-only mode
    """
    video_subtitles = request.video_subtitles
    method = request.method
    task = request.task

    # Validate summarization method
    available_methods = SummarizerParamsManager.list_supported_summarization_methods()
    if method not in available_methods:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ErrorResponse(
                error_message=f"Summarization failed!",
                details=f"Unsupported summarization method: {method}, choices: {available_methods}"
            ).model_dump()
        )
    available_tasks = SummarizerParamsManager.list_supported_summarization_tasks()
    if task not in available_tasks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ErrorResponse(
                error_message=f"Summarization failed!",
                details=f"Unsupported summarization task: {task}, choices: {available_tasks}"
            ).model_dump()
        )

    # Handle caption-only mode: allow video="none" when subtitles are provided
    if not request.video or str(request.video).lower() == "none":
        if not video_subtitles:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=ErrorResponse(
                    error_message="Summarization failed!",
                    details="Either video or video_subtitles must be provided"
                ).model_dump()
            )
        # Caption-only mode
        logger.info("Caption-only mode: no video file provided, using subtitles only")
        return "none"
    return validate_video_path(request.video)


@router.post(
    "/summary",
    response_model=SummarizationResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
    },
    tags=["Summarization API"],
    summary="Summarize audio from uploaded video file or a video stored at Minio"
)
async def summarize_video(
    request: SummarizationRequest,
    http_request: Request,
) -> SummarizationResponse:
    """
    Generate a summary text from a video file to describe its content.
    
    To provide the video:
    - support "file://", "http://", "https://" and local path.
     
    Args:
        request: Form video containing the file and summarization settings
    
    Returns:
        A response with the processing status and summary output

    The summarization stops if the client disconnects; use POST /summary/jobs to keep it running.
    """
    temp_video_path = None
    summarizer = None
    watch = _DisconnectWatch(http_request)
    try:
        # Parse request parameters
        video_subtitles = request.video_subtitles
        user_prompt = request.prompt
        method = request.method
        task = request.task

        video_path = _validate_request(request)
        video_name = video_path                        # as given: not the temporary download
        if video_path != "none":
            # Normal video mode: download remote video file
            temp_video_path = await watch.run(asyncio.to_thread(download_to_temp, video_path))
            if temp_video_path:
                video_path = temp_video_path

        processor_kwargs = request.processor_kwargs
        logger.debug("Validated summarization request parameters")

        # Create a VideoSummarizer instance (opens and chunks the video: off the event loop)
        summarizer = await watch.run(asyncio.to_thread(
            VideoSummarizer,
            task=task,
            video_path=video_path,
            user_prompt=user_prompt,
            video_subtitles=video_subtitles,
            method=method,
            vlm_model_name=model_cfg.VLM_MODEL_NAME,
            llm_model_name=model_cfg.LLM_MODEL_NAME,
            vlm_base_url=model_cfg.VLM_BASE_URL,
            llm_base_url=model_cfg.LLM_BASE_URL,
            vlm_api_key=model_cfg.VLM_API_KEY,
            llm_api_key=model_cfg.LLM_API_KEY,
            **(processor_kwargs),
        ))

        # Perform summarization
        job_id, response = await watch.run(summarizer.summarize())

        try:
            summary = response['summary']
            video_duration = response['video_duration']
            usage = response.get('usage')  # Extract token usage
            levels = {k: response.get(k) for k in ("levels", "level_sizes")}
        except Exception as e:
            raise RuntimeError(f"Failed to generate summary output: {str(e)}")

        if summary.startswith("Error:"):
            return SummarizationResponse(
                status=SummarizationStatus.FAILED,
                summary=summary,
                message="Summarization generated error ouputs.",
                job_id=job_id,
                video_name=video_name,
                video_duration=video_duration,
                usage=usage,
                **levels
            )

        AssetStore().release(video_path)               # an upload without persist is done with
        return SummarizationResponse(
            status=SummarizationStatus.COMPLETED,
            summary=summary,
            message="Summarization completed successfully",
            job_id=job_id,
            video_name=video_name,
            video_duration=video_duration,
            usage=usage,
            **levels
        )
    except ClientDisconnected:
        logger.info("Client disconnected: summarization stopped" + (
            f" after {summarizer.captions_done}/{len(summarizer.chunklist_dict[0])} chunk captions" if summarizer else ""))
        return Response(status_code=CLIENT_CLOSED_REQUEST)
    except HTTPException as http_exc:
        raise http_exc

    except Exception as e:
        error_details = traceback.format_exc()
        logger.exception("Summarization failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error_message=f"Summarization failed!",
                details="An error occurred during Summarization. Please check logs for details."
            ).model_dump()
        )
    finally:
        watch.close()
        if temp_video_path:
            import os
            try:
                os.unlink(temp_video_path)
            except OSError:
                pass

@router.post(
    "/summary/jobs",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    tags=["Summarization API"],
    summary="Submit a summarization as an async job"
)
async def submit_summary_job(
    request: SummarizationRequest,
    backend: JobBackend = Depends(get_job_backend),
) -> JobSubmitResponse:
    """
    Same request as `POST /summary`, but returns at once with a job id.

    Follow the job with `GET /jobs/{job_id}` (progress), `GET /jobs/{job_id}/events` or
    `GET /jobs/{job_id}/stream` (chunk captions and macro summaries as they are produced).
    The final response of `POST /summary` is in the job's `result` once it completed.
    """
    video_path = _validate_request(request)
    job_request = request.model_dump(mode="json")
    job_request["video"] = video_path
    info = await backend.submit(JobType.SUMMARY, job_request)
    logger.info("Submitted summary job %s", info.job_id)
    return JobSubmitResponse(job_id=info.job_id, type=info.type, status=info.status)
