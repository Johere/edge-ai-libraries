# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Indexing a question against a memory. The service never embeds and never answers: a client scores
units with its own embedder, chooses clips and asks its own vision model
(examples/memory_mcqa_client.py + examples/memory_answer.py are the reference client).

  index      GET  /memory/{id}/index               the query index (units, events, entities, captions)
  units      GET  /memory/{id}/units               what to embed per 20 s unit (text, frame times)
  contract   POST /memory/{id}/query/contract      evidence contract, texts to embed, graph operators
  graph-ops  POST /memory/{id}/query/graph-ops     evaluate typed graph operators on the memory
"""

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Path, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from video_analyzer.core.settings import settings
from video_analyzer.core.summarizer import ModelConfig
from video_analyzer.memory import fingerprint as F
from video_analyzer.memory.construct import memory_store
from video_analyzer.memory.okf.client import OkfClient
from video_analyzer.memory.query import contract as C
from video_analyzer.memory.query.graph_ops import RESIDENT_MEMORY_CHARS, OpError, evaluate, score_units, suggested_ops
from video_analyzer.memory.query.qindex import QIndex, span_times, split_stem, unit_text
from video_analyzer.schemas.summarization import ErrorResponse

router = APIRouter(tags=["Memory Query API"])

MemoryIdPath = Path(..., pattern=F.MEMORY_ID_PATTERN.pattern)


def _error(code: int, message: str, details: str) -> HTTPException:
    return HTTPException(status_code=code, detail=ErrorResponse(error_message=message, details=details).model_dump())


@lru_cache(maxsize=16)
def _load_qindex(path: str, mtime: float) -> QIndex:
    return QIndex.load(path)


def _memory(memory_id: str) -> Tuple[dict, QIndex]:
    store = memory_store()
    manifest = store.manifest(memory_id)
    if manifest is None:
        raise _error(status.HTTP_404_NOT_FOUND, "Memory not found", f"No memory with id {memory_id}")
    if not manifest.get("complete"):
        raise _error(status.HTTP_409_CONFLICT, "Memory not ready", f"Memory {memory_id} is still being built")
    path = store.path(memory_id) / "okf" / ".okf_query_index.json"
    store.touch(memory_id)
    return manifest, _load_qindex(str(path), path.stat().st_mtime)


def _has_video(manifest: dict) -> bool:
    """Text-only memories (subtitle builds, imports without a video) have no frames to look at."""
    return bool(manifest.get("video")) and manifest["video"] != "none"


@lru_cache(maxsize=4)
def _client(base_url: str, model: str, api_key: str) -> OkfClient:
    return OkfClient(base_url, model, api_key=api_key, timeout=float(settings.MODEL_REQUEST_TIMEOUT),
                     max_retries=max(1, settings.MODEL_MAX_RETRIES), max_concurrency=settings.MAX_CONCURRENT_REQUESTS)


def _text_client() -> OkfClient:
    cfg = ModelConfig()
    return _client(cfg.LLM_BASE_URL, cfg.LLM_MODEL_NAME, cfg.LLM_API_KEY)



# --------------------------------------------------------------------------- schemas
class Unit(BaseModel):
    unit_id: str
    span: List[float]
    text: str = Field(..., description="Text to embed: the unit's memory events (or its caption when it has none)")
    frame_times: List[float] = Field(..., description="Frame times (s) to embed for the unit's video vector; empty for a text-only memory")


class UnitsResponse(BaseModel):
    memory_id: str
    duration: float
    units: List[Unit]


class QuestionRequest(BaseModel):
    question: str
    options: Optional[List[str]] = Field(None, description="Multiple-choice options (A, B, ... in order); omit for open questions")


class ContractResponse(BaseModel):
    question: str = Field(..., description="The question as posed to the models (with lettered options)")
    contract: Optional[Dict[str, Any]] = Field(None, description="target, anchors, constraint, n, scope, sub_queries")
    contract_error: str = ""
    times: List[List[float]] = Field(default_factory=list, description="Explicit time windows in the question stem")
    embed: Dict[str, Any] = Field(..., description="Texts to embed: base (question + options), subs, anchor")
    ops: List[Dict[str, Any]] = Field(default_factory=list, description="Graph operators that follow from the contract alone")


class GraphOpsRequest(BaseModel):
    ops: List[Dict[str, Any]] = Field(..., description="Typed graph operators, each {id?, op, weight?, ...}; see the API reference")
    weights: Optional[Dict[str, float]] = Field(None, description="Weight per operator kind for `scores` (defaults: "
                                                "time_window 10, entity 0.3, ocr 1, occurrence 2, stretch 2, order 0.5, intersect 0.3)")


class GraphOpsResponse(BaseModel):
    results: Dict[str, Dict[str, Any]] = Field(..., description="op id (or its index) -> {units, ...}")
    scores: Dict[str, float] = Field(default_factory=dict, description="unit id -> weighted sum of the operators selecting it "
                                     "(units not listed score 0); a client may add its own embedding scores")
    resident_memory: str = Field("", description="The memory map an answer prompt carries for every question: "
                                 "overview, scene timeline and cast")


# --------------------------------------------------------------------------- endpoints
@router.get("/memory/{memory_id}/index", summary="The query index of a memory (units, events, entities, captions)")
async def get_index(memory_id: str = MemoryIdPath) -> FileResponse:
    """What a client needs to choose clips and build the answer prompt (examples/memory_answer.py)."""
    _memory(memory_id)
    return FileResponse(memory_store().path(memory_id) / "okf" / ".okf_query_index.json", media_type="application/json")


@router.get("/memory/{memory_id}/units", response_model=UnitsResponse, summary="Units to embed (client-side retrieval)")
async def get_units(memory_id: str = MemoryIdPath) -> UnitsResponse:
    manifest, q = _memory(memory_id)
    has_video = _has_video(manifest)
    units = [Unit(unit_id=u["id"], span=u["span"], text=unit_text(q, i) or "video",
                  frame_times=span_times([u["span"]]) if has_video else []) for i, u in enumerate(q.units)]
    return UnitsResponse(memory_id=memory_id, duration=q.duration, units=units)


@router.post("/memory/{memory_id}/query/contract", response_model=ContractResponse,
             summary="Evidence contract of a question, the texts to embed and the operators it implies")
async def query_contract(request: QuestionRequest, memory_id: str = MemoryIdPath) -> ContractResponse:
    _, q = _memory(memory_id)
    posed = C.format_question(request.question, request.options)
    contract, err = await C.contract(_text_client(), q, posed)
    times = C.explicit_times(q, posed)
    ops = suggested_ops(q, contract, times, split_stem(posed), list(request.options or []))
    return ContractResponse(question=posed, contract=contract, contract_error=err, times=[list(t) for t in times],
                            embed=C.embed_queries(posed, contract), ops=ops)


@router.post("/memory/{memory_id}/query/graph-ops", response_model=GraphOpsResponse,
             summary="Evaluate typed graph operators (entity, ocr, time_window, occurrence, stretch, order, intersect)")
async def query_graph_ops(request: GraphOpsRequest, memory_id: str = MemoryIdPath) -> GraphOpsResponse:
    _, q = _memory(memory_id)
    results = {}
    for i, op in enumerate(request.ops):
        try:
            results[str(op.get("id", i))] = evaluate(q, op)
        except (OpError, KeyError, TypeError, ValueError) as e:
            raise _error(status.HTTP_400_BAD_REQUEST, "Invalid operator", f"op {op.get('id', i)}: {e}")
    return GraphOpsResponse(results=results, scores=score_units(request.ops, results, request.weights),
                            resident_memory=q.map_text(RESIDENT_MEMORY_CHARS))
