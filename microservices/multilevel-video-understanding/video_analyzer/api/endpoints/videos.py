# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Uploaded videos: upload, list, keep (persist) or delete. The returned ``video`` path is used as
the ``video`` of POST /v1/summary(/jobs) and POST /v1/memory."""

import asyncio
import shutil
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, Path, UploadFile, status
from pydantic import BaseModel, Field

from video_analyzer.core.settings import settings
from video_analyzer.schemas.summarization import ErrorResponse
from video_analyzer.utils.video_assets import ASSET_ID_PATTERN, AssetError, AssetStore

router = APIRouter(tags=["Videos API"])

AssetIdPath = Path(..., pattern=ASSET_ID_PATTERN.pattern, description="Asset id returned by the upload")


class VideoAsset(BaseModel):
    asset_id: str
    video: str = Field(..., description="Service-side path: pass it as `video` to /v1/summary or /v1/memory")
    filename: str
    size_bytes: int
    persist: bool = Field(..., description="false: deleted once a job using it completed")
    created_at: float


class VideoAssetList(BaseModel):
    videos: List[VideoAsset]


class VideoPatchRequest(BaseModel):
    persist: bool


def _error(code: int, message: str, details: str) -> HTTPException:
    return HTTPException(status_code=code, detail=ErrorResponse(error_message=message, details=details).model_dump())


@router.post("/videos", response_model=VideoAsset, status_code=status.HTTP_201_CREATED,
             responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 507: {"model": ErrorResponse}},
             summary="Upload a video")
async def upload_video(file: UploadFile = File(...),
                       persist: bool = Form(False, description="Keep the video after use (default: deleted once a job using it completed)")) -> VideoAsset:
    store = AssetStore()
    if shutil.disk_usage(store.root).free / 1024 ** 3 < settings.MEMORY_MIN_FREE_GB:
        raise _error(status.HTTP_507_INSUFFICIENT_STORAGE, "Not enough disk space",
                     f"Less than {settings.MEMORY_MIN_FREE_GB} GB free")
    try:
        info = await asyncio.to_thread(store.save, file.file, file.filename, persist, settings.VIDEO_UPLOAD_MAX_MB * 1024 * 1024)
    except AssetError as e:
        code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE if "larger than" in str(e) else status.HTTP_400_BAD_REQUEST
        raise _error(code, "Upload rejected", str(e))
    return VideoAsset(**info)


@router.get("/videos", response_model=VideoAssetList, summary="List uploaded videos")
async def list_videos() -> VideoAssetList:
    return VideoAssetList(videos=[VideoAsset(**a) for a in AssetStore().list()])


@router.get("/videos/{asset_id}", response_model=VideoAsset, responses={404: {"model": ErrorResponse}},
            summary="An uploaded video")
async def get_video(asset_id: str = AssetIdPath) -> VideoAsset:
    info = AssetStore().get(asset_id)
    if info is None:
        raise _error(status.HTTP_404_NOT_FOUND, "Video not found", f"No uploaded video {asset_id}")
    return VideoAsset(**info)


@router.patch("/videos/{asset_id}", response_model=VideoAsset, responses={404: {"model": ErrorResponse}},
              summary="Keep (persist) an uploaded video, or let it be deleted after use")
async def patch_video(request: VideoPatchRequest, asset_id: str = AssetIdPath) -> VideoAsset:
    info = AssetStore().update(asset_id, request.persist)
    if info is None:
        raise _error(status.HTTP_404_NOT_FOUND, "Video not found", f"No uploaded video {asset_id}")
    return VideoAsset(**info)


@router.delete("/videos/{asset_id}", status_code=status.HTTP_204_NO_CONTENT, responses={404: {"model": ErrorResponse}},
               summary="Delete an uploaded video")
async def delete_video(asset_id: str = AssetIdPath) -> None:
    if not AssetStore().delete(asset_id):
        raise _error(status.HTTP_404_NOT_FOUND, "Video not found", f"No uploaded video {asset_id}")
