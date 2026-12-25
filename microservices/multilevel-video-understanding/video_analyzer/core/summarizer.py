# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import math
import logging
import asyncio
import threading
import traceback
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple
from PIL import Image
from fastapi import HTTPException, status

from video_chunking import PeltChunking, UniformChunking
from video_chunking.data import ChunkMeta, MicroChunkMeta, MacroChunkMeta
from video_analyzer.schemas.summarization import ErrorResponse

from video_analyzer.core.settings import settings
from video_analyzer.prompts.prompt_builder import assign_global_prompt, assign_macro_prompt, assign_local_prompt, assign_t_minus_prompt
from video_analyzer.schemas.summarization import SUMMARIZATION_METHOD_TYPE
from video_analyzer.model_serving import LLM, VLM
from video_analyzer.model_serving.openai_llm import CONTEXT_EXCEEDED, REJECTED_PREFIX, ModelNotServed
from video_analyzer.utils.summarization_utils import remove_brackets, uniform_sample, warn_unused_kwargs, redact_base64
from video_analyzer.utils.logger import logger
from video_analyzer.utils.file_utils import robust_video_reader
from video_analyzer.utils.subtitle_utils import load_subtitles, extract_subtitles_for_chunk
from video_analyzer.schemas.summarization import TASKNAME


AUTO_LEVELS_MARGIN_TOKENS = 256    # chat template and token count estimate slack
AUTO_LEVELS_MAX_SUBTITLE_RATIO = 0.8   # with global_with_subtitles: max share of the model context for the subtitles
AUTO_LEVELS_HEADER_TOKENS = 32      # timestamp header and separator of a summary in a prompt
AUTO_LEVELS_MAX_RETRIES = 2         # re-plans of a level the model server rejected (usually too long)
MACRO_SEPARATOR = "\n>|<\n"


class VideoSummarizer:
    """
    Video summarization pipeline that processes videos in a multi-level manner.
    """
    @warn_unused_kwargs
    def __init__(
        self,
        video_path: str,
        vlm_model_name: str,
        llm_model_name: str,
        vlm_base_url: str,
        llm_base_url: str,
        vlm_api_key: Optional[str] = "Empty",
        llm_api_key: Optional[str] = "Empty",
        user_prompt: Optional[str] = None,
        video_subtitles: Optional[Dict[str, str]] = None,
        method: Optional[str] = settings.DEFAULT_SUMMARIZATION_METHOD,
        levels: Optional[int | str] = settings.DEFAULT_LEVELS,
        level_sizes: Optional[list[int]] = None,
        chunking_method: Optional[str] = settings.DEFAULT_VIDEO_CHUNKING_METHOD,
        process_fps: Optional[float] = settings.DEFAULT_PROCESS_FPS,
        task: Optional[str] = TASKNAME.SUMMARY.value,
        chunk_duration: Optional[float] = None,
        global_with_subtitles: Optional[bool] = True,
        initial_pen: Optional[float] = None,
        max_iteration: Optional[int] = None,
        max_frame_size: Optional[int] = None,
        sample_fps: Optional[int] = None,
        min_avg_duration: Optional[float] = None,
        max_avg_duration: Optional[float] = None,
        min_chunk_duration: Optional[float] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
        **kwargs,
    ):
        """
        Initialize the video summarizer.

        Args:
            video_path: Path to the video file
            vlm_model_name: Model name for vision-language model
            llm_model_name: Model name for language model
            vlm_base_url: Base URL for remote vision-language model inference
            llm_base_url: Base URL for remote language model
            vlm_api_key: API key for remote vision-language model inference
            llm_api_key: API key for remote language model
            user_prompt: User prompt to guide summarization details
            video_subtitles: Video subtitles, this should follow SubRip format. Accept video_subtitles as:
                             - Local .srt file readable by the service (e.g. after `docker cp`): {"path": str}
                             - HTTP/HTTPS URL to an .srt file (preferred for containers): {"url": str}
                             - Inline SRT text for short videos: {"text": str}
                             - Base64+gzip SRT payload for long videos: {"b64gzip": str}
            method: Summarization method, choices: [SIMPLE, USE_VLM_T-1, USE_LLM_T-1, USE_ALL_T-1]
            levels: total levels for hierarchical summarization, or "auto": after the chunks are captioned,
                    each level groups as many chunks as fit in the model context (fewest model calls)
            level_sizes: chunk group size for each level, -1 means using single group at the level.
                         Default: settings.DEFAULT_LEVEL_SIZES; ignored when levels is "auto".
            chunking_method: video chunking algorithm, choices: [pelt, uniform]
            process_fps: Extract frames at process_fps for input video
            chunk_duration: uniform chunking only, seconds per chunk (default: UNIFORM_CHUNK_CONFIG)
            global_with_subtitles: the global summary prompt carries the subtitles of the whole video (more
                             accurate); False: it is made from the summaries below it only. With auto levels,
                             subtitles too long for the model context are rejected (413) unless this is False
            initial_pen, max_iteration, max_frame_size, sample_fps, min_avg_duration, max_avg_duration,
            min_chunk_duration: pelt chunking only, same meaning as in video_chunking.PeltChunking
                             (defaults: PELT_CHUNK_CONFIG)
            on_event: optional async callback(event_type, data), called as chunks get their descriptions
                      ("stage_started", "stage_finished", "chunk_caption", "macro_summary")
        """
        self.video_path = video_path
        self.subtitles = None
        self.user_prompt = user_prompt
        self.task = task
        logger.info("Start video understanding")

        # Multi-level configurations
        self.auto_levels = (levels == "auto")
        if self.auto_levels and level_sizes is not None:
            logger.warning(f"levels is 'auto', ignoring level_sizes: {level_sizes}")
        level_sizes = settings.DEFAULT_LEVEL_SIZES if level_sizes is None else level_sizes
        self.total_levels = levels
        self.level_sizes = level_sizes
        if not self.auto_levels and (not isinstance(self.total_levels, int) or isinstance(self.total_levels, bool)
                                     or self.total_levels < 1):
            raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error_message=f"Summarization failed!",
                        details=f"Invalid levels is specified, levels must be 'auto' or integer and at least 1, got: {self.total_levels}"
                    ).model_dump()
                )
        if not self.auto_levels and not len(self.level_sizes) == self.total_levels:
            raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error_message=f"Summarization failed!",
                        details=f"The configured level sizes ({self.level_sizes}) "
                                f"should match with total levels: {self.total_levels}"
                    ).model_dump()
                )
        logger.info(f"Multi-level config: levels={self.total_levels}"
                    + ("" if self.auto_levels else f", level_sizes={self.level_sizes}"))

        # Parse processor_kwargs from user's request
        self.chunking_method = chunking_method
        self.process_fps = process_fps
        self.on_event = on_event
        self._prefilled_ids: Set[int] = set()
        self._levels_without_subtitles: Set[int] = set()     # their prompts leave out the subtitles
        self.captions_done = 0                                # level-0 chunks captioned by this summarizer
        if not isinstance(global_with_subtitles, bool):
            raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error_message=f"Summarization failed!",
                        details=f"Invalid global_with_subtitles is specified, must be true or false: ({global_with_subtitles})"
                    ).model_dump()
                )
        self.global_with_subtitles = global_with_subtitles

        # Chunking parameters of this request; unset ones fall back to settings. These are copies:
        # the shared settings are never modified, so concurrent summarizers cannot affect each other.
        if chunk_duration is not None and (not isinstance(chunk_duration, (int, float)) or chunk_duration <= 0):
            raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error_message=f"Summarization failed!",
                        details=f"Invalid chunk_duration is specified: ({chunk_duration})"
                    ).model_dump()
                )
        self.uniform_config = settings.UNIFORM_CHUNK_CONFIG.model_copy(
            update=_not_none(chunk_duration=chunk_duration))
        self.pelt_config = settings.PELT_CHUNK_CONFIG.model_copy(
            update=_not_none(initial_pen=initial_pen, max_iteration=max_iteration, max_frame_size=max_frame_size,
                             sample_fps=sample_fps, min_avg_duration=min_avg_duration,
                             max_avg_duration=max_avg_duration, min_chunk_duration=min_chunk_duration))

        # Parse subtitles (if has)
        if video_subtitles is not None:
            logger.debug("Received video subtitles from request")
            try:
                # size guard
                max_bytes = settings.MAX_SUBTITLE_BYTES
                self.subtitles = load_subtitles(video_subtitles, max_bytes)
            except HTTPException:
                raise
            except Exception as e:
                logger.exception("Failed to load subtitles")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error_message="Summarization failed!",
                        details=f"Invalid subtitles input: {e}"
                    ).model_dump()
                )

        # Detect caption-only mode: no video file but subtitles provided
        self.caption_only = ((video_path is None or str(video_path).lower() == "none") and
                            video_subtitles is not None and self.subtitles is not None)

        # Validate process_fps (relaxed validation for caption-only mode)
        if not self.caption_only:
            # Normal video mode: process_fps must be positive
            if not isinstance(self.process_fps, (int, float)) or self.process_fps <= 0:
                raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=ErrorResponse(
                            error_message=f"Summarization failed!",
                            details=f"Invalid process_fps is specified: ({self.process_fps}) "
                        ).model_dump()
                    )
        else:
            # Caption-only mode: process_fps not used, set to dummy value
            if self.process_fps <= 0:
                logger.debug("Caption-only mode ignores process FPS")
                self.process_fps = 1.0  # Dummy value

        # Summarization method
        self.method = method
        self.use_t_minus_1_for_vlm = ((self.method == SUMMARIZATION_METHOD_TYPE.USE_ALL_T_1.value) or \
                                      (self.method == SUMMARIZATION_METHOD_TYPE.USE_VLM_T_1.value))
        self.use_t_minus_1_for_llm = ((self.method == SUMMARIZATION_METHOD_TYPE.USE_ALL_T_1.value) or \
                                      (self.method == SUMMARIZATION_METHOD_TYPE.USE_LLM_T_1.value))

        # Create a semaphore to limit concurrent requests
        ## use_concurrent: Whether to use concurrent processing for remote requests
        ## max_concurrent: Maximum number of concurrent requests (default: from config)
        self.max_concurrent = settings.MAX_CONCURRENT_REQUESTS
        self.use_concurrent = (self.max_concurrent > 1)
        self._semaphore = asyncio.Semaphore(self.max_concurrent)

        # Thread lock for video reader access to prevent concurrent access issues
        self.vr_lock = threading.RLock()

        # Initialize video reader or use caption-only mode
        if not self.caption_only:
            # Normal video mode: open video file
            with self.vr_lock:
                self.vr = robust_video_reader(self.video_path)
                self.origin_fps = round(self.vr.get_avg_fps())
                self.numFrame = len(self.vr)
                self.length = self.numFrame / self.origin_fps
        else:
            # Caption-only mode: estimate duration from subtitles
            logger.info("Running in caption-only mode (no video file)")
            self.vr = None
            self.origin_fps = 1.0  # Default value
            self.numFrame = 0
            # Estimate duration from last subtitle timestamp
            if self.subtitles:
                self.length = max(sub['end'] for sub in self.subtitles) if self.subtitles else 60.0
            else:
                self.length = 60.0  # Default 1 minute if no subtitles
            logger.info("Estimated duration from subtitles")
            
        if self.total_levels == 1:
            logger.warning("Received only 1 level in configuration, will be degraded to a generic single level video summarization method that only"
                        "uses extracted frames to summarize over the overall video contents...")
            level_sizes = self.level_sizes = [-1] # single group for the only level
            
        if not self.auto_levels and level_sizes[0] == -1:
            # Reset chunk duration to cover the full video
            self.uniform_config.chunk_duration = self.length + 1
            self.chunking_method = UniformChunking.METHOD_NAME
            
        self.chunk_dict: Dict[Tuple[int, int], ChunkMeta] = {}
        self.chunklist_dict: Dict[int, List[ChunkMeta]] = {}
        
        # Configure module log levels
        # TODO: not effective
        logging.getLogger("video_chunking.pelt_chunk").setLevel(logger.level)
        logging.getLogger("video_chunking.uniform_chunk").setLevel(logger.level)
        
        # Log key parameters
        logger.info("Video input validated")
        logger.debug("Video metadata loaded")
        logger.debug("Model serving configuration loaded")
        logger.debug("Summarization configuration loaded")
        
        # Initialize video chunking method (skip in caption-only mode)
        if not self.caption_only:
            if self.chunking_method == PeltChunking.METHOD_NAME:
                logger.debug(f"Average duration for video chunks: "
                             f"[{self.pelt_config.min_avg_duration}, {self.pelt_config.max_avg_duration}], "
                             f"Minimum duration for each chunk: {self.pelt_config.min_chunk_duration}")
                if self.pelt_config.sample_fps < 0:
                    # -1: use video's original fps
                    self.pelt_config.sample_fps = self.origin_fps
                logger.debug(f"Video chunk sample FPS: {self.pelt_config.sample_fps}")
                self.video_chunker = PeltChunking(**(self.pelt_config.model_dump()))

            elif self.chunking_method == UniformChunking.METHOD_NAME:
                logger.debug(f"Video chunk duration: {self.uniform_config.chunk_duration}")
                self.video_chunker = UniformChunking(**(self.uniform_config.model_dump()))

            else:
                raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=ErrorResponse(
                            error_message=f"Summarization failed!",
                            details=f"Unsupported video chunking method: {self.chunking_method}, "
                                    f"choices:[{PeltChunking.METHOD_NAME}, {UniformChunking.METHOD_NAME}]"
                        ).model_dump()
                    )

            logger.info(f"Video chunking method: {self.video_chunker.METHOD_NAME}")
        else:
            # Caption-only mode: no video chunker needed
            self.video_chunker = None
            logger.info("Caption-only mode: skipping video chunker initialization")
        
        # Initialize LLM and VLM model serving for inference
        self.llm = LLM(
            model_name=llm_model_name,
            api_key=llm_api_key,
            base_url=llm_base_url,
            remove_thinking=settings.LLM_REMOVE_THINKING
        )
        self.vlm = VLM(
            model_name=vlm_model_name,
            api_key=vlm_api_key,
            base_url=vlm_base_url,
            remove_thinking=settings.VLM_REMOVE_THINKING
        )
        try:
            # a wrong model name fails here, before any work, with the names the server does serve
            self.llm.check_served()
            if not self.caption_only:
                self.vlm.check_served()
            if self.auto_levels:
                self.context_len, source = self.llm.context_len()
                logger.info(f"Auto levels: model context {self.context_len} tokens ({source})")
        except ModelNotServed as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(error_message="Model not available", details=str(e)).model_dump()
            )

        # Create chunks from the video
        self.chunking()

    def chunking(self) -> None:
        """
        Create hierarchical chunks from the video. With auto levels only level 0 is created here,
        the upper levels follow from the chunk captions (see `_summarize_auto`).
        """
        self._build_level0()

        if self.auto_levels:
            if len(self.chunklist_dict[0]) <= 1 and not self.caption_only:
                # The video fits in one chunk: a single inference (caption-only chunks are no inference)
                self.total_levels, self.level_sizes, self.rootLevel = 1, [-1], 0
            else:
                self.total_levels, self.level_sizes, self.rootLevel = None, [1], None
            logger.debug("Chunking complete")
            return

        # Create macro chunks by grouping every N micro chunks
        level = 1
        while level < (self.total_levels - 1):
            self._build_macro_level(level, self.level_sizes[level])
            level += 1

        if self.total_levels > 1:
            self._build_root(level)
            if not self.global_with_subtitles:
                self._levels_without_subtitles.add(level)
        else:
            # only single level
            self.rootLevel = 0
        logger.debug("Chunking complete")

    def _build_level0(self) -> None:
        """Create micro chunks based on segments or subtitles (caption-only mode)."""
        if self.caption_only:
            # Caption-only mode: create chunks from subtitle timestamps
            logger.info("Creating chunks from subtitles (caption-only mode)")
            listMicroChunk = []
            for i, subtitle in enumerate(self.subtitles):
                micro_chunk = MicroChunkMeta()
                micro_chunk.id = i
                micro_chunk.level = 0
                micro_chunk.time_st = subtitle['start']
                micro_chunk.time_end = subtitle['end']
                micro_chunk.fps = 1.0  # No video FPS in caption-only mode
                micro_chunk.desc = ""
                listMicroChunk.append(micro_chunk)
                self.chunk_dict[(micro_chunk.level, micro_chunk.id)] = micro_chunk
            logger.info("Created chunks from subtitles")
            self.chunk_level0_fps = 1.0
        else:
            # Normal video mode: use video chunker
            listMicroChunk = []
            for i, micro_chunk in enumerate(self.video_chunker.chunk(video_input=self.video_path)):
                # for sanity
                if micro_chunk.time_end > self.length:
                    logger.warning(f"The end time of chunk-{i} exceeds the length of video, "
                                        f"cut end_time to: {self.length}")
                    micro_chunk.time_end = self.length
                    if micro_chunk.time_st >= micro_chunk.time_end:
                        # only trailing chunks can start past the end, so the ids stay contiguous
                        logger.warning(f"Invalid chunk at chunk-{i}: start_time = {micro_chunk.time_st}, "
                                            f"end_time = {micro_chunk.time_end}, drop it.")
                        continue
                listMicroChunk.append(micro_chunk)
                self.chunk_dict[(micro_chunk.level, micro_chunk.id)] = micro_chunk
            self.chunk_level0_fps = listMicroChunk[0].fps if listMicroChunk else 1.0

        self.chunklist_dict[0] = listMicroChunk

    def _build_macro_level(self, level: int, num_subchunk: int) -> None:
        """Create the chunks of `level` by grouping every `num_subchunk` chunks of the level below."""
        listPreChunk = self.chunklist_dict[level - 1]
        numMacroChunk = math.ceil(len(listPreChunk) / num_subchunk)
        listMacroChunk = []
        for i in range(numMacroChunk):
            chunk = MacroChunkMeta()
            chunk.fps = self.chunk_level0_fps
            chunk.time_st = listPreChunk[i * num_subchunk].time_st
            chunk.time_end = listPreChunk[min((i + 1) * num_subchunk, len(listPreChunk)) - 1].time_end
            chunk.desc = ""
            chunk.num_subchunk = num_subchunk
            chunk.chunk_list = listPreChunk[i * num_subchunk: min((i + 1) * num_subchunk, len(listPreChunk))]
            chunk.id = i
            chunk.level = level
            self.chunk_dict[(chunk.level, chunk.id)] = chunk
            listMacroChunk.append(chunk)

        self.chunklist_dict[level] = listMacroChunk

    def _build_root(self, level: int) -> None:
        """Create the root chunk at `level`, containing all chunks of the level below."""
        chunk = MacroChunkMeta()
        chunk.fps = self.chunk_level0_fps
        chunk.time_st = 0
        chunk.time_end = self.chunklist_dict[level - 1][-1].time_end
        chunk.desc = ""
        chunk.num_subchunk = len(self.chunklist_dict[level - 1])
        chunk.chunk_list = self.chunklist_dict[level - 1]
        chunk.id = 0
        chunk.level = level
        self.chunk_dict[(chunk.level, chunk.id)] = chunk
        self.chunklist_dict[level] = [chunk]
        self.rootChunk = chunk
        self.rootLevel = level

    def _drop_level(self, level: int) -> None:
        for chunk in self.chunklist_dict.pop(level, []):
            self.chunk_dict.pop((chunk.level, chunk.id), None)

    @property
    def chunking_params(self) -> Dict[str, Any]:
        """The chunking parameters actually used for this video."""
        if self.caption_only:
            return {"chunking_method": "subtitles"}
        cfg = self.pelt_config if self.chunking_method == PeltChunking.METHOD_NAME else self.uniform_config
        return {"chunking_method": self.chunking_method, "process_fps": self.process_fps, **cfg.model_dump()}

    def apply_prefilled_captions(self, captions: Dict[int, Dict[str, Any]], tolerance_s: float = 0.5) -> int:
        """
        Reuse micro chunk captions from an earlier, interrupted run.

        Args:
            captions: chunk id -> {"start": float, "end": float, "text": str}
            tolerance_s: a caption is reused only if its time span matches the chunk's within this tolerance

        Returns:
            Number of level-0 chunks filled; these are not sent to the VLM again.
        """
        filled = 0
        for chunk in self.chunklist_dict.get(0, []):
            cap = captions.get(chunk.id)
            if not cap or not cap.get("text") or str(cap["text"]).startswith("Error"):
                continue
            if abs(cap["start"] - chunk.time_st) > tolerance_s or abs(cap["end"] - chunk.time_end) > tolerance_s:
                continue
            chunk.desc = cap["text"]
            self._prefilled_ids.add(chunk.id)
            filled += 1
        return filled

    async def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            await self.on_event(event_type, data)
        except Exception as e:
            logger.warning(f"Event callback failed for {event_type}: {e}")

    async def _caption_micro_chunk(self, chunk: MicroChunkMeta) -> None:
        await self.summarize_micro_chunk(chunk)
        self.captions_done += 1
        await self._emit("chunk_caption", {"chunk_id": chunk.id, "start": chunk.time_st,
                                           "end": chunk.time_end, "text": chunk.desc})

    async def _summarize_macro(self, chunk: MacroChunkMeta) -> None:
        await self.summarize_macro_chunk(chunk)
        await self._emit("macro_summary", {"level": chunk.level, "chunk_id": chunk.id, "start": chunk.time_st,
                                           "end": chunk.time_end, "text": chunk.desc,
                                           "is_global": chunk.level == self.rootLevel})

    async def caption_micro_chunks(self) -> None:
        """Describe every level-0 chunk with the VLM (the first stage of `summarize`).
        Used alone by memory construction, which needs only the chunk captions."""
        chunk_list = self.chunklist_dict[0]
        await self._emit("stage_started", {"stage": "caption", "total": len(chunk_list),
                                           "prefilled": len(self._prefilled_ids)})
        # Chunks with a caption reused from an interrupted run are skipped
        pending_chunks = [chunk for chunk in chunk_list if chunk.id not in self._prefilled_ids]
        if self.use_concurrent and not self.use_t_minus_1_for_vlm:
            logger.debug("[Micro level-0] Using concurrent processing")

            # Create a coroutine object for each piece of data
            async_tasks = [self._caption_micro_chunk(chunk) for chunk in pending_chunks]

            # TODO: pipeline style with LLM?
            # Execute in parallel and wait for all to complete
            await asyncio.gather(*async_tasks, return_exceptions=False)
        else:
            logger.debug("[Micro level-0] Using sequential processing")
            for chunk in pending_chunks:
                await self._caption_micro_chunk(chunk)
        await self._emit("stage_finished", {"stage": "caption"})

    async def summarize(self) -> Tuple[str, Dict[str, str]]:
        """
        Summarize the entire video.

        Returns:
            Tuple containing the job ID and final video summary results dict.
        """
        logger.info("Starting summarization")
        
        try:
            job_id = str(uuid.uuid4())[-8:]
            logger.debug(f"Generated job ID: {job_id}")
            
            # total_levels = 1, degrading as a generic VLM summarization method
            if self.rootLevel == 0:
                if len(self.chunklist_dict[0]) > 1:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=ErrorResponse(
                            error_message="Summarization failed",
                            details="Specify total levels = 1, but got several chunks in level-0, this is not allowed!"
                        ).model_dump()
                    )
                await self._emit("stage_started", {"stage": "caption", "total": 1,
                                                   "prefilled": len(self._prefilled_ids)})
                if 0 not in self._prefilled_ids:
                    await self._caption_micro_chunk(self.chunklist_dict[0][0])
                await self._emit("stage_finished", {"stage": "caption"})
                logger.debug("Return summarization with single level and single inference!!")

                single_summary = self.chunklist_dict[0][0].desc
                # Check for errors in single-level result
                if single_summary.startswith("Error:"):
                    logger.error("Single-level summarization failed")
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail=ErrorResponse(
                            error_message="Summarization failed",
                            details=single_summary
                        ).model_dump()
                    )

                # 收集 token 统计 - 合并 VLM 和 LLM 的统计
                vlm_usage = self.vlm.get_token_usage()
                llm_usage = self.llm.get_token_usage()
                token_usage = {
                    "prompt_tokens": vlm_usage.get("prompt_tokens", 0) + llm_usage.get("prompt_tokens", 0),
                    "image_tokens": vlm_usage.get("image_tokens", 0) + llm_usage.get("image_tokens", 0),
                    "completion_tokens": vlm_usage.get("completion_tokens", 0) + llm_usage.get("completion_tokens", 0),
                    "total_tokens": vlm_usage.get("total_tokens", 0) + llm_usage.get("total_tokens", 0),
                }

                # Directly return the description of the single level summarization result
                response = {
                    "summary": single_summary,
                    "video_duration": self.length,
                    "usage": token_usage,
                    "levels": 1,
                    "level_sizes": [-1],
                }
                return job_id, response
            
            if self.auto_levels:
                # Before any inference: the budgets, and whether the subtitles fit at all
                await self._plan_auto_budgets()

            # Process micro chunks (level 0)
            logger.debug("Processing level 0 (micro chunks)")
            await self.caption_micro_chunks()
            self._raise_if_rejected(self.chunklist_dict[0], "chunk caption")

            if self.auto_levels:
                # Macro levels and the global summary, planned from the captions
                await self._summarize_auto()
            else:
                # Process macro chunks (level > 0)
                if self.rootLevel > 1:
                    await self._emit("stage_started", {"stage": "macro", "total": sum(
                        len(self.chunklist_dict[level]) for level in range(1, self.rootLevel))})
                for level in range(1, self.rootLevel):
                    logger.debug(f"Processing level {level} (macro chunks)")
                    await self._summarize_level(level)
                    self._raise_if_rejected(self.chunklist_dict[level], f"level-{level} summary")
                if self.rootLevel > 1:
                    await self._emit("stage_finished", {"stage": "macro"})

                # Process root chunks (top level)
                logger.debug(f"Processing level {self.rootLevel} (top level)")
                await self._emit("stage_started", {"stage": "global", "total": 1})
                await self._summarize_macro(self.rootChunk)
                await self._emit("stage_finished", {"stage": "global"})

            # Get the final summary of this video
            summary = self.rootChunk.desc
            # Check for errors — propagate as HTTP 500 so callers can retry or mark as failed
            if summary.startswith("Error:"):
                logger.error("Summarization failed due to a model error")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=ErrorResponse(
                        error_message="Summarization failed",
                        details=summary
                    ).model_dump()
                )
            else:
                logger.info(f"Summarization completed successfully")

            # 收集 token 统计 - 合并 VLM 和 LLM 的统计
            vlm_usage = self.vlm.get_token_usage()
            llm_usage = self.llm.get_token_usage()
            token_usage = {
                "prompt_tokens": vlm_usage.get("prompt_tokens", 0) + llm_usage.get("prompt_tokens", 0),
                "image_tokens": vlm_usage.get("image_tokens", 0) + llm_usage.get("image_tokens", 0),
                "completion_tokens": vlm_usage.get("completion_tokens", 0) + llm_usage.get("completion_tokens", 0),
                "total_tokens": vlm_usage.get("total_tokens", 0) + llm_usage.get("total_tokens", 0),
            }

            response = {
                "summary": summary,
                "video_duration": self.length,
                "usage": token_usage,
                "levels": self.rootLevel + 1,
                "level_sizes": list(self.level_sizes),
            }

            return job_id, response
        
        except HTTPException:
            # Re-raise HTTPException as-is (already has proper status code)
            raise
        except Exception as e:
            logger.exception("Summarization failed")

            # Provide detailed error response based on exception type
            error_details = str(e)
            error_traceback = traceback.format_exc()

            # Detect specific error types and provide helpful messages
            if "video_reader_backend" in error_details or "decord error" in error_details:
                error_message = "Video decoding failed"
                details = (
                    f"The video file appears to be corrupted or in an unsupported format. "
                    f"Common causes:\n"
                    f"  1. Video clip starts from a non-keyframe (damaged header)\n"
                    f"  2. Incomplete video file (still being written)\n"
                    f"  3. Unsupported codec or format\n\n"
                    f"Error: {error_details}\n\n"
                    f"Suggestion: Ensure video clips are properly extracted with keyframes, "
                    f"or try re-encoding the video with: ffmpeg -i input.mp4 -c:v libx264 -crf 23 output.mp4"
                )
            elif "No such file" in error_details or "FileNotFoundError" in error_details:
                error_message = "Video file not found"
                details = f"The specified video file could not be accessed: {error_details}"
            elif "timeout" in error_details.lower() or "timed out" in error_details.lower():
                error_message = "Request timeout"
                details = f"The summarization request took too long to complete: {error_details}"
            elif "OutOfMemoryError" in error_details or "CUDA out of memory" in error_details:
                error_message = "Out of memory"
                details = f"Insufficient memory to process the video: {error_details}"
            else:
                error_message = "Summarization failed"
                details = f"An unexpected error occurred during summarization:\n{error_details}"

            # Include last 3 lines of traceback for debugging
            traceback_lines = error_traceback.split('\n')
            relevant_traceback = '\n'.join([line for line in traceback_lines[-10:] if line.strip()])

            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error_message=error_message,
                    details=f"{details}\n\nDebug traceback:\n{relevant_traceback}"
                ).model_dump()
            )

    @staticmethod
    def _too_long(desc: str) -> bool:
        return desc.startswith(REJECTED_PREFIX) and CONTEXT_EXCEEDED in desc

    @staticmethod
    def _raise_if_rejected(chunks: List[ChunkMeta], what: str) -> None:
        """A request the model server rejected (4xx: wrong parameters, prompt too long...) fails the
        summary with the server's reason, instead of summarizing the error text further up."""
        for chunk in chunks:
            if chunk.desc.startswith(REJECTED_PREFIX):
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=ErrorResponse(error_message="Summarization failed",
                                         details=f"{what} {chunk.id}: {chunk.desc}").model_dump()
                )

    async def _summarize_level(self, level: int) -> None:
        """Summarize the macro chunks of one level."""
        chunk_list = self.chunklist_dict[level]
        if self.use_concurrent and not self.use_t_minus_1_for_llm:
            logger.debug(f"[Macro level-{level}] Using concurrent processing")
            async_tasks = [self._summarize_macro(chunk) for chunk in chunk_list]
            await asyncio.gather(*async_tasks, return_exceptions=False)
        else:
            logger.debug(f"[Macro level-{level}] Using sequential processing")
            for chunk in chunk_list:
                await self._summarize_macro(chunk)

    async def _plan_auto_budgets(self) -> None:
        """Token budgets of the macro and global prompts, and the subtitle tokens of each level-0 chunk.
        With global_with_subtitles, the global prompt carries the subtitles of the whole video next to the
        summaries: subtitles taking too much of the model context are rejected before any inference."""
        max_tokens = settings.DEFAULT_MAX_TOKENS
        global_template = await self.llm.count_tokens(
            assign_global_prompt(task=self.task, question=self.user_prompt, chunk_subtitle=None))
        macro_template = await self.llm.count_tokens(
            assign_macro_prompt(task=self.task, st_tm=0, end_tm=0, question=self.user_prompt, chunk_subtitle=None))
        if self.use_t_minus_1_for_llm:
            # the previous summary of the level is not written yet when the level is planned
            macro_template += max_tokens + await self.llm.count_tokens(
                assign_t_minus_prompt(task=self.task, dur=0, past_summary="", st_tm=0, end_tm=0))
        budgets = {
            "global": self.context_len - max_tokens - global_template - AUTO_LEVELS_MARGIN_TOKENS,
            "macro": self.context_len - max_tokens - macro_template - AUTO_LEVELS_MARGIN_TOKENS,
        }
        # Subtitles of each level-0 chunk; a macro prompt carries the subtitles of its whole span
        subtitles = [await self._get_subtitle(chunk) or "" for chunk in self.chunklist_dict[0]]
        subtitle_costs = await self.llm.count_tokens_many(subtitles) if any(subtitles) else [0] * len(subtitles)
        # a summary is at most max_tokens, plus its timestamp header
        total = sum(subtitle_costs) if any(subtitles) else 0
        # room for at least two summaries (each at most max_tokens, plus its timestamp header)
        if self.global_with_subtitles and (total > AUTO_LEVELS_MAX_SUBTITLE_RATIO * self.context_len or
                                           total + 2 * (max_tokens + AUTO_LEVELS_HEADER_TOKENS) > budgets["global"]):
            self._subtitles_too_long(f"The subtitles (about {total} tokens) are too long for the global summary: "
                                     f"over {AUTO_LEVELS_MAX_SUBTITLE_RATIO:.0%} of the model context "
                                     f"({self.context_len} tokens)")
        self._auto_budgets, self._subtitle_costs = budgets, subtitle_costs

    def _subtitles_too_long(self, reason: str) -> None:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=ErrorResponse(
                error_message="Summarization failed",
                details=f"{reason}. Set processor_kwargs.global_with_subtitles to false to summarize the whole "
                        f"video from the chunk summaries without the subtitles, or use a model with a larger context"
            ).model_dump()
        )

    async def _summarize_auto(self) -> None:
        """
        Build and summarize the levels above level 0 from the captions: the summaries of a level go
        to the global summary once they all fit in the model context, otherwise into the fewest
        groups of equal count that fit, which become the next level.
        """
        budgets, subtitle_costs = dict(self._auto_budgets), self._subtitle_costs
        sep = await self.llm.count_tokens(MACRO_SEPARATOR)

        level, retries = 0, 0
        while True:
            items = self.chunklist_dict[level]
            texts = [chunk.get_timestamp_desc() + '\n' + chunk.desc for chunk in items]
            base_costs = [c + sep for c in await self.llm.count_tokens_many(texts)]
            costs = [c + sub for c, sub in zip(base_costs, subtitle_costs)]
            global_costs = costs if self.global_with_subtitles else base_costs
            if sum(global_costs) <= budgets["global"]:
                if not self.global_with_subtitles:
                    self._levels_without_subtitles.add(level + 1)
                costs = global_costs
                self._build_root(level + 1)
                self.level_sizes = self.level_sizes[:level + 1] + [-1]
                logger.info(f"Auto levels: level={level} items={len(items)} tokens={sum(costs)} "
                            f"budget={budgets['global']} -> global")
                await self._emit("stage_started", {"stage": "global", "total": 1})
                await self._summarize_macro(self.rootChunk)
                await self._emit("stage_finished", {"stage": "global"})
                if self._too_long(self.rootChunk.desc) and retries < AUTO_LEVELS_MAX_RETRIES:
                    retries += 1
                    budgets["global"] = min(budgets["global"], sum(costs)) * 3 // 4
                    budgets["macro"] = min(budgets["macro"], budgets["global"])
                    logger.warning(f"Auto levels: global summary too long for the model, "
                                   f"retrying with budget {budgets['global']}")
                    self._drop_level(level + 1)
                    self._levels_without_subtitles.discard(level + 1)
                    continue
                break

            group_size = plan_group_size(costs, budgets["macro"])
            if group_size is None and any(subtitle_costs) and plan_group_size(base_costs, budgets["macro"]):
                if self.global_with_subtitles:
                    self._subtitles_too_long(f"The subtitles at level {level + 1} do not fit in the model "
                                             f"context ({self.context_len} tokens)")
                # the groups do not fit with their subtitles: summarize this level without them
                group_size, costs = plan_group_size(base_costs, budgets["macro"]), base_costs
                self._levels_without_subtitles.add(level + 1)
                logger.warning(f"Auto levels: the subtitles do not fit at level {level + 1}, "
                               f"its summaries are made without them")
            if group_size is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error_message="Summarization failed",
                        details=f"The model context ({self.context_len} tokens) is too small for the "
                                f"summaries at level {level}"
                    ).model_dump()
                )
            self._build_macro_level(level + 1, group_size)
            self.rootLevel = level + 2      # at least: the level being built is below the root
            logger.info(f"Auto levels: level={level} items={len(items)} tokens={sum(costs)} "
                        f"budget={budgets['macro']} -> group size {group_size}")
            await self._emit("stage_started", {"stage": "macro", "level": level + 1,
                                               "total": len(self.chunklist_dict[level + 1])})
            await self._summarize_level(level + 1)
            await self._emit("stage_finished", {"stage": "macro", "level": level + 1})
            if (any(self._too_long(chunk.desc) for chunk in self.chunklist_dict[level + 1])
                    and retries < AUTO_LEVELS_MAX_RETRIES):
                retries += 1
                largest = max(sum(costs[i:i + group_size]) for i in range(0, len(costs), group_size))
                budgets["macro"] = min(budgets["macro"], largest) * 3 // 4
                logger.warning(f"Auto levels: macro summaries too long for the model, "
                               f"retrying with budget {budgets['macro']}")
                self._drop_level(level + 1)
                self._levels_without_subtitles.discard(level + 1)
                continue
            self._raise_if_rejected(self.chunklist_dict[level + 1], f"level-{level + 1} summary")
            self.level_sizes = self.level_sizes[:level + 1] + [group_size]
            subtitle_costs = [sum(subtitle_costs[i:i + group_size]) for i in range(0, len(items), group_size)]
            level += 1
        logger.info(f"Auto levels: levels={self.rootLevel + 1}, level_sizes={self.level_sizes}")

    async def summarize_micro_chunk(self, chunk: MicroChunkMeta) -> None:
        """
        Summarize a micro chunk using vision-language model or subtitle text (caption-only mode).

        Args:
            chunk: Micro chunk to summarize
        """

        # Use semaphore to limit concurrent requests
        async with self._semaphore:
            # Caption-only mode: use subtitle text directly, skip VLM
            if self.caption_only:
                subtitle = await self._get_subtitle(chunk)
                if subtitle and subtitle.strip():
                    chunk.desc = subtitle.strip()
                else:
                    chunk.desc = "无事件描述"
                logger.debug(f"Caption-only mode: using subtitle text for chunk {chunk.id}")
                logger.debug("Subtitle content assigned to micro chunk")
                return

            # Normal video mode: extract frames and use VLM
            frames = await self.encode_chunk(chunk)
            subtitle = await self._get_subtitle(chunk)

            # If frames extraction failed, handle the error
            if not frames:
                logger.error(f"Failed to extract frames for micro chunk {chunk.id}")
                chunk.desc = "Error occurred during frame extraction."
                return

            # Prepare question/prompt
            question = assign_local_prompt(task=self.task,
                                           st_tm=round(chunk.time_st),
                                           end_tm=round(chunk.time_end),
                                           question=self.user_prompt,
                                           chunk_subtitle=subtitle)

            # Add previous chunk context if available and enabled
            if self.use_t_minus_1_for_vlm and chunk.id > 0:
                t_minus_1_chunk = self.chunk_dict[(chunk.level, chunk.id - 1)]
                question = assign_t_minus_prompt(
                    task=self.task,
                    dur=round(t_minus_1_chunk.time_end-t_minus_1_chunk.time_st),
                    past_summary=t_minus_1_chunk.desc,
                    st_tm=round(t_minus_1_chunk.time_st),
                    end_tm=round(t_minus_1_chunk.time_end)
                ) + '\n' + question

            # Log input prompt
            logger.debug("<#####> micro chunk input")
            logger.debug("Micro chunk prompt prepared")

            # Run inference
            answer = await self.vlm.async_infer(frames=frames, content=question)

            # Check for errors
            if chunk.desc.startswith("Error:"):
                logger.error("Model response reported an error")
            else:
                logger.debug("Model response received for micro chunk")
            chunk.desc = remove_brackets(answer)

            # Log output
            logger.debug("<#####> micro chunk output")
            logger.debug(chunk.get_timestamp_desc())
            logger.debug("Micro chunk description generated")

            # Check for empty descriptions
            if not chunk.desc or chunk.desc.isspace():
                logger.debug(f"WARNING: Empty chunk description for chunk {chunk.id} at level {chunk.level}")
            else:
                logger.debug(f"Successfully generated description for chunk {chunk.id} at level {chunk.level}")

    async def summarize_macro_chunk(self, chunk: MacroChunkMeta) -> None:
        """
        Summarize a macro chunk using its sub-chunks.

        Args:
            chunk: Macro chunk to summarize
        """
        subtitle = None if chunk.level in self._levels_without_subtitles else await self._get_subtitle(chunk)
        
        # Use semaphore to limit concurrent requests
        async with self._semaphore:
            subchunk_summaries = []
            for subchunk in chunk.chunk_list:
                subchunk_summaries.append(subchunk.get_timestamp_desc() + '\n' + subchunk.desc)

            prompt = await self._build_macro_prompt(chunk=chunk, subtitle=subtitle, subchunk_summaries=subchunk_summaries)

            # Log input prompt
            logger.debug("<#####> macro chunk input")
            logger.debug("Macro chunk prompt prepared")

            # Run inference
            answer = await self.llm.async_infer(prompt)

            # Check for errors
            if chunk.desc.startswith("Error:"):
                logger.error("Model response reported an error")
            else:
                logger.debug("Model response received for macro chunk")
            chunk.desc = remove_brackets(answer)

            # Log output
            logger.debug("<#####> macro chunk output")
            logger.debug(chunk.get_timestamp_desc())
            if self.rootLevel == chunk.level:
                logger.debug("Final summary:\n")
            logger.debug("Macro chunk description generated")
          
    async def encode_chunk(self, chunk: ChunkMeta) -> List[Image.Image]:
        """
        Encode a chunk into a list of frames.

        Args:
            chunk: Chunk to encode (must be level 0)

        Returns:
            List of PIL Image frames
        """
        if not chunk.level == 0:
            raise RuntimeError(f"Only level-0 chunks need to be encoded from video, you are trying to encode a chunk at level {chunk.level}")
        start_frame_index = int(chunk.time_st * self.origin_fps)
        end_frame_index = int(chunk.time_end * self.origin_fps)
        # Clamp to valid range
        last_valid_index = self.numFrame - 1
        start_frame_index = max(0, min(start_frame_index, last_valid_index))
        end_frame_index = max(0, min(end_frame_index, last_valid_index))

        frame_idx = [i for i in range(start_frame_index, end_frame_index, int(self.origin_fps / self.process_fps))]

        # Always include first and last frame for better action recognition
        if start_frame_index not in frame_idx:
            frame_idx.insert(0, start_frame_index)
        if end_frame_index not in frame_idx:
            frame_idx.append(end_frame_index)

        if len(frame_idx) > settings.MAX_NUM_FRAMES_PER_CHUNK:
            logger.warning(f"Too many frames, reducing the number of frames to the allowed max frames: {settings.MAX_NUM_FRAMES_PER_CHUNK}")
            # Reserve 2 slots for first and last frame, sample the rest from middle
            if settings.MAX_NUM_FRAMES_PER_CHUNK > 2:
                middle_frames = uniform_sample(frame_idx[1:-1], settings.MAX_NUM_FRAMES_PER_CHUNK - 2)
                frame_idx = [frame_idx[0]] + middle_frames + [frame_idx[-1]]
            else:
                frame_idx = [frame_idx[0], frame_idx[-1]]

        # Decode in a worker thread so the event loop (and the API sharing it) is not blocked
        try:
            frames = await asyncio.to_thread(self._read_frames, frame_idx)
            logger.debug(f"Successfully extracted {len(frames)} frames for chunk {chunk.id}")
        except Exception as e:
            logger.error(f"Failed to extract frames for chunk {chunk.id}: {e}")
            # Return empty list in case of error
            return []

        # # Debug: save sampled frames to disk
        # try:
        #     video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        #     debug_dir = f"/tmp/video-summary-debug/{video_name}/chunk-{chunk.id}"
        #     os.makedirs(debug_dir, exist_ok=True)
        #     for i, (idx, raw_img, resized_img) in enumerate(zip(frame_idx, raw_images, frames)):
        #         resized_img.save(os.path.join(debug_dir, f"frame_{i:02d}_idx{idx}_resized.jpg"))
        #     logger.info(f"Debug frames saved to {debug_dir} ({len(frames)} frames, indices: {frame_idx})")
        # except Exception as e:
        #     logger.warning(f"Failed to save debug frames: {e}")

        return frames
    
    def _read_frames(self, frame_idx: List[int]) -> List[Image.Image]:
        # Use lock to prevent concurrent access to video reader
        with self.vr_lock:
            try:
                raw_frames = self.vr.get_batch(frame_idx).asnumpy()
            finally:
                # decord 0.6 keeps decoding ahead after a random-access read and buffers every
                # frame (~1 GB/s for 720p) until the next read; seeking to 0 stops it.
                self.vr.seek(0)
        raw_images = [Image.fromarray(v.astype('uint8')) for v in raw_frames]
        return [img.resize((settings.VIDEO_FRAME_WIDTH, settings.VIDEO_FRAME_HEIGHT)) for img in raw_images]

    async def _get_subtitle(self, chunk: ChunkMeta) -> str | None:
        if self.subtitles is None:
            return None
        
        if len(self.subtitles) == 0:
            return None
        
        # Extract corresponding subtitles
        chunk_subtitles = extract_subtitles_for_chunk(chunk, self.subtitles, overlap_threshold=0.5)
        
        return chunk_subtitles['full_text']

    async def _build_macro_prompt(self, chunk, subtitle: Optional[str], subchunk_summaries: List[str]) -> str:
        """
        Build the macro/global prompt for a chunk, support optional user prompt and subtitles.
        """
        # Case switch dimensions:
        # is_global_level: bool
        is_global_level = (self.rootLevel == chunk.level)

        if is_global_level:
            full_summ_prompt = assign_global_prompt(
                task=self.task,
                question=self.user_prompt,
                chunk_subtitle=subtitle,
            )
        else:
            full_summ_prompt = assign_macro_prompt(
                task=self.task,
                st_tm=round(chunk.time_st),
                end_tm=round(chunk.time_end),
                question=self.user_prompt,
                chunk_subtitle=subtitle,
            )

        # Attach subchunk summaries
        full_summ_prompt += '\n\n>|<\n{}\n>|<'
        prompt = full_summ_prompt.format(MACRO_SEPARATOR.join(subchunk_summaries))

        # Optional T-1 context for LLM (non-global levels)
        if self.use_t_minus_1_for_llm and (chunk.level < self.rootLevel) and (chunk.id > 0):
            t_minus_1_macro_chunk = self.chunk_dict[(chunk.level, chunk.id - 1)]
            prompt = assign_t_minus_prompt(
                dur=round(t_minus_1_macro_chunk.time_end - t_minus_1_macro_chunk.time_st),
                past_summary=t_minus_1_macro_chunk.desc,
                st_tm=round(t_minus_1_macro_chunk.time_st),
                end_tm=round(t_minus_1_macro_chunk.time_end)
            ) + '\n' + prompt

        return prompt

def plan_group_size(costs: List[int], budget: int) -> Optional[int]:
    """
    Group size for consecutive items of the given token costs: the fewest groups (at least 2) of equal
    count (the last one may be smaller) in which every group fits in `budget`. None if no group of
    two items fits.
    """
    n = len(costs)
    prefix = [0]
    for c in costs:
        prefix.append(prefix[-1] + c)
    for k in range(max(2, math.ceil(prefix[-1] / budget)) if budget > 0 else n, n):
        g = math.ceil(n / k)
        if g < 2:
            break
        if all(prefix[min(i + g, n)] - prefix[i] <= budget for i in range(0, n, g)):
            return g
    return None


def _not_none(**kwargs: Any) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def model_settings() -> Dict[str, str]:
    """Model endpoints from the environment. Each LLM_* setting defaults to its VLM_* one: a single
    multimodal model usually serves both roles."""
    vlm = {"MODEL_NAME": os.getenv("VLM_MODEL_NAME"),
           "BASE_URL": os.getenv("VLM_BASE_URL") or "http://0.0.0.0:41091/v1",
           "API_KEY": os.getenv("VLM_API_KEY") or "EMPTY"}
    return {**{f"VLM_{k}": v for k, v in vlm.items()},
            **{f"LLM_{k}": os.getenv(f"LLM_{k}") or v for k, v in vlm.items()}}


class ModelConfig:
    """Model configuration class, ensures information is printed only once"""
    
    _instance = None
    _printed = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize configuration"""
        for key, value in model_settings().items():
            setattr(self, key, value)
        
        self._print_info()
    
    def _print_info(self):
        """Print model information (executes only once)"""
        if not self._printed:
            logger.info(f"[Model Info] VLM: {self.VLM_MODEL_NAME} from endpoint: {self.VLM_BASE_URL}")
            logger.info(f"[Model Info] LLM: {self.LLM_MODEL_NAME} from endpoint: {self.LLM_BASE_URL}")
            self.__class__._printed = True
    
    def refresh(self):
        """Reprint information (for debugging purposes)"""
        self.__class__._printed = False
        self._print_info()
