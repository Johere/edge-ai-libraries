# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reference client: multiple-choice QA over long-video memories.

The service builds, stores and indexes memories; it never embeds and never answers. This client owns
the embedder and the unit vectors, fuses its similarity scores with the service's graph operators,
chooses the clips and asks its own vision model (the validated recipe: 256 frames, reasoning +
ledger; clip choice and answer in examples/memory_answer.py):

  POST /v1/memory                        construct (or reuse) the memory, follow the job
  GET  /v1/memory/{id}/units             units to embed -> local vector store (text + video)
  GET  /v1/memory/{id}/index             the query index (units, events, entities, captions)
  per question:
    POST .../query/contract              contract, texts to embed, contract-only graph operators
    (client) embed texts, z-score per channel, fuse with the operators  -> unit scores
    POST .../query/graph-ops             graph operators that need the client's anchor units
    (client) select: clips and frame times under the frame budget
    (client) answer: memory map + clips + frames -> the VLM -> answer (+ ledger)

Benchmark mode (VideoOdyssey-style annotation json: [{video_id, video_path, questions: [...]}]):

    python examples/memory_mcqa_client.py --server http://localhost:8192 \
        --annotations ~/datasets/VideoOdyssey/VideoOdyssey_V.json --root-dir /data/VideoOdyssey \
        --sample-percent 10 --embedder cosmos --device cuda:0 \
        --vlm-url http://localhost:41091/v1 --vlm-model Qwen/Qwen3.6-35B-A3B --out ./mcqa_run

With ViCLIP-B on the CPU instead of Cosmos on a GPU (an OpenVINO package, see ViClipEmbedder):

    python examples/memory_mcqa_client.py ... --embedder viclip --device CPU \
        --embedder-model /models/viclip-b-fp16

Needs ``requests``, ``numpy``, ``opencv-python`` and ``Pillow``; the Cosmos embedder also needs ``torch`` and
``transformers``, the ViCLIP embedder ``openvino``, ``transformers`` and ``ftfy``
(see examples/requirements.txt).
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import requests

import memory_answer as MA            # examples/memory_answer.py: clip selection and the answer

# ---------------------------------------------------------------------------------------------
# fusion weights of the validated configuration (256 frames, reasoning answer)
# ---------------------------------------------------------------------------------------------
W_BASE, W_SUB, W_ENTITY, W_INTERSECT = 1.0, 0.5, 0.3, 0.3
W_OCR, W_TIME, W_OCC, W_REL, REL_WINDOW = 1.0, 10.0, 2.0, 0.5, 180.0
CHANNELS = ("text", "video")
# the graph part, scored by the service (POST .../query/graph-ops) with these weights per operator kind
GRAPH_WEIGHTS = {"entity": W_ENTITY, "ocr": W_OCR, "time_window": W_TIME, "occurrence": W_OCC, "stretch": W_OCC,
                 "order": W_REL}


# ---------------------------------------------------------------------------------------------
# embedders
# ---------------------------------------------------------------------------------------------
class CosmosEmbedder:
    """nvidia/Cosmos-Embed1-224p: text and 8-frame clip towers in one 256-d space."""

    name = "cosmos-embed1-224p"
    resolution = 224

    def __init__(self, device: str = "cuda:0", model: str = "nvidia/Cosmos-Embed1-224p"):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch, self.device = torch, device
        self.model = AutoModel.from_pretrained(model, trust_remote_code=True).to(device, dtype=torch.bfloat16).eval()
        self.pre = AutoProcessor.from_pretrained(model, trust_remote_code=True)

    def embed_texts(self, texts: Sequence[str], bs: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                inp = self.pre(text=list(texts[i:i + bs])).to(self.device, dtype=self.torch.bfloat16)
                z = self.model.get_text_embeddings(**inp).text_proj.float()
                out.append(self.torch.nn.functional.normalize(z, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 256), np.float32)

    def embed_clips(self, clips: Sequence[np.ndarray], bs: int = 16) -> np.ndarray:
        """clips: uint8 [8, H, W, 3] each."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(clips), bs):
                batch = np.stack(clips[i:i + bs]).transpose(0, 1, 4, 2, 3)  # B T C H W
                inp = self.pre(videos=batch).to(self.device, dtype=self.torch.bfloat16)
                z = self.model.get_video_embeddings(**inp).visual_proj.float()
                out.append(self.torch.nn.functional.normalize(z, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 256), np.float32)


class ViClipEmbedder:
    """OpenGVLab ViCLIP-B-16 as an OpenVINO package (e.g. ``viclip-b-fp16``, the layout
    data-intelligence-engine's scripts/prepare-models.sh writes): text and 8-frame clip towers in
    one 512-d space. A small local fallback: no torch, runs on CPU or an Intel GPU."""

    name = "viclip-b"
    resolution = 224
    _MEAN = np.array([.485, .456, .406], dtype=np.float32)[None, :, None, None]
    _STD = np.array([.229, .224, .225], dtype=np.float32)[None, :, None, None]

    def __init__(self, device: str = "CPU", model: str = "viclip-b-fp16"):
        import openvino as ov
        from transformers import AutoTokenizer
        meta = json.load(open(os.path.join(model, "video_embedding.json")))
        if meta.get("name") != "viclip-b" or (meta.get("frames"), meta.get("image_size")) != (8, 224):
            raise ValueError(f"{model} is not a ViCLIP-B 8x224 package")
        self.context_length = meta["context_length"]
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=False)
        core, hint = ov.Core(), "f16" if meta["precision"] == "fp16" else "f32"
        device = "CPU" if device.startswith("cuda") else device.upper()
        self.video = core.compile_model(os.path.join(model, "video_encoder.xml"), device,
                                        {"INFERENCE_PRECISION_HINT": hint})
        self.text = core.compile_model(os.path.join(model, "text_encoder.xml"), device,
                                       {"INFERENCE_PRECISION_HINT": hint})

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    def embed_texts(self, texts: Sequence[str], bs: int = 64) -> np.ndarray:
        import html
        import ftfy
        texts = [html.unescape(html.unescape(ftfy.fix_text(t))).strip() for t in texts]   # as upstream ViCLIP
        out = []
        for i in range(0, len(texts), bs):
            ids = self.tokenizer(texts[i:i + bs], padding="max_length", max_length=self.context_length,
                                 truncation=True, return_tensors="np")["input_ids"].astype(np.int64)
            out.append(self._normalize(self.text({"input_ids": ids})[self.text.output(0)]))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def embed_clips(self, clips: Sequence[np.ndarray], bs: int = 1) -> np.ndarray:
        """clips: uint8 [8, 224, 224, 3] each (the compiled video tower takes one clip per call)."""
        out = []
        for clip in clips:
            x = (clip.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - self._MEAN) / self._STD
            out.append(self._normalize(self.video({"pixel_values": np.ascontiguousarray(x[None])})[self.video.output(0)]))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


EMBEDDERS = {"cosmos": CosmosEmbedder, "viclip": ViClipEmbedder}


def read_frames(video_path: str, times: Sequence[float], size: int) -> Optional[np.ndarray]:
    """RGB frames at `times`, square-resized (same rule as the dev repo's unit store)."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    for t in times:
        idx = int(round(t * fps))
        if total:
            idx = max(0, min(idx, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            cap.release()
            return None
        frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (size, size)))
    cap.release()
    return np.stack(frames)


def z(x: np.ndarray) -> np.ndarray:
    sd = float(x.std())
    return (x - float(x.mean())) / sd if sd > 1e-9 else np.zeros_like(x)


class UnitStore:
    """The client's vectors of one memory's units (cached as <dir>/<memory_id>.<embedder>.npz)."""

    def __init__(self, ids: List[str], text: np.ndarray, video: np.ndarray, has_video: np.ndarray):
        self.ids, self.text, self.video, self.has_video = ids, text, video, has_video

    @classmethod
    def build(cls, units: List[Dict], video_path: str, embedder, cache_path: str, workers: int = 8) -> "UnitStore":
        if os.path.exists(cache_path):
            d = np.load(cache_path, allow_pickle=False)
            if list(d["ids"]) == [u["unit_id"] for u in units]:
                return cls(list(d["ids"]), d["text"], d["video"], d["has_video"])
        text = embedder.embed_texts([u["text"] for u in units])
        with ThreadPoolExecutor(workers) as ex:
            # a text-only memory (subtitle build) has no frame times: text vectors only
            frames = list(ex.map(lambda u: read_frames(video_path, u["frame_times"], embedder.resolution)
                                 if u["frame_times"] else None, units))
        video = np.zeros_like(text)
        has = np.zeros(len(units), dtype=bool)
        idx = [i for i, f in enumerate(frames) if f is not None]
        if idx:
            v = embedder.embed_clips([frames[i] for i in idx])
            for k, i in enumerate(idx):
                video[i], has[i] = v[k], True
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, ids=np.array([u["unit_id"] for u in units]), text=text, video=video, has_video=has)
        return cls([u["unit_id"] for u in units], text, video, has)

    def scores(self, qvec: np.ndarray, channels=CHANNELS) -> np.ndarray:
        """Per channel z-scored over the video's units, then averaged (units without a clip: text only)."""
        parts = []
        if "text" in channels:
            parts.append(z(self.text @ qvec))
        if "video" in channels:
            v = self.video @ qvec
            zv = np.zeros_like(v)
            if self.has_video.any():
                zv[self.has_video] = z(v[self.has_video])
            parts.append(zv)
        return np.mean(parts, axis=0)


# ---------------------------------------------------------------------------------------------
# service calls
# ---------------------------------------------------------------------------------------------
class MemoryService:
    def __init__(self, server: str, timeout: float = 3600):
        self.base = server.rstrip("/") + "/v1"
        self.timeout = timeout
        self.http = requests.Session()

    def _call(self, method: str, path: str, **kw) -> Dict:
        r = self.http.request(method, self.base + path, timeout=self.timeout, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:500]}")
        return r.json() if r.content else {}

    def construct(self, video: str, chunking: Optional[Dict] = None, poll_s: float = 10.0, log=print) -> str:
        """Construct (or reuse) the memory of `video`; block until it is ready. -> memory_id."""
        resp = self._call("POST", "/memory", json={"video": video, "processor_kwargs": chunking or {}})
        if resp["status"] == "ready":
            return resp["memory_id"]
        job_id, last = resp["job_id"], None
        while True:
            job = self._call("GET", f"/jobs/{job_id}")
            p = job["progress"]
            line = f"{job['stage']} {p['overall_pct']:.0f}% captions {p['captions_done']}/{p['captions_total']}"
            if line != last:
                log(f"  [{os.path.basename(video)}] {job['status']} {line}")
                last = line
            if job["status"] == "completed":
                return job["result"]["memory_id"]
            if job["status"] in ("failed", "cancelled"):
                raise RuntimeError(f"memory job {job_id} {job['status']}: {job.get('error')}")
            time.sleep(poll_s)

    def memory(self, memory_id: str) -> Dict:
        return self._call("GET", f"/memory/{memory_id}")

    def units(self, memory_id: str) -> List[Dict]:
        return self._call("GET", f"/memory/{memory_id}/units")["units"]

    def contract(self, memory_id: str, question: str, options: List[str]) -> Dict:
        return self._call("POST", f"/memory/{memory_id}/query/contract", json={"question": question, "options": options})

    def graph_ops(self, memory_id: str, ops: List[Dict]) -> Dict[str, Any]:
        """{results: {op id: {units, ...}}, scores: {unit: weighted sum}, resident_memory}"""
        if not ops:
            return {"results": {}, "scores": {}}
        return self._call("POST", f"/memory/{memory_id}/query/graph-ops", json={"ops": ops, "weights": GRAPH_WEIGHTS})

    def index(self, memory_id: str) -> "MA.QIndex":
        return MA.QIndex(self._call("GET", f"/memory/{memory_id}/index"))



# ---------------------------------------------------------------------------------------------
# one question
# ---------------------------------------------------------------------------------------------
def fuse(svc: MemoryService, memory_id: str, store: UnitStore, embedder, c: Dict) -> Dict[str, Any]:
    """Unit scores = embedding similarity (question+options, sub-queries; this client) + the graph
    operators' scores (the service) + entity-anchor intersection (needs the anchor embedding: this client).
    -> {"scores": {unit_id: score}, "ops": [...]}"""
    n = len(store.ids)
    pos = {u: i for i, u in enumerate(store.ids)}
    contract, emb = c.get("contract") or {}, c["embed"]
    texts = [emb["base"]] + emb["subs"] + ([emb["anchor"]] if emb.get("anchor") else [])
    vecs = embedder.embed_texts(texts)
    s_base = store.scores(vecs[0])
    s_subs = [store.scores(v) for v in vecs[1:1 + len(emb["subs"])]]
    s_anchor = store.scores(vecs[-1]) if emb.get("anchor") else None

    def mask(units: List[str]) -> np.ndarray:
        m = np.zeros(n)
        m[[pos[u] for u in units if u in pos]] = 1
        return m

    def graph(scores: Dict[str, float]) -> np.ndarray:
        v = np.zeros(n)
        for u, x in scores.items():
            if u in pos:
                v[pos[u]] = x
        return v

    first = svc.graph_ops(memory_id, c["ops"])
    res = first["results"]
    applied: List[Dict] = [{"op": k, "units": len(v["units"])} for k, v in res.items()]
    score = W_BASE * s_base + graph(first["scores"])
    if s_subs:
        score += W_SUB * np.max(np.stack(s_subs), axis=0)
    ent_ids = list(dict.fromkeys(a.get("entity") for a in contract.get("anchors", []) if f"entity:{a.get('entity')}" in res))
    ent_masks = {eid: mask(res[f"entity:{eid}"]["units"]) for eid in ent_ids}
    if s_anchor is not None:
        for eid in ent_ids:                               # anchored entity where the anchor event also matches
            score += W_INTERSECT * ent_masks[eid] * (s_anchor > 1.0)

    # constraints relative to the anchor (need the client's anchor scores)
    cons = contract.get("constraint", "none")
    anchor_units: List[str] = []
    if s_anchor is not None:
        any_ent = np.max(np.stack(list(ent_masks.values())), axis=0) if ent_masks else 0
        a_score = s_anchor + (W_ENTITY * any_ent if ent_ids else 0)
        anchor_units = [store.ids[i] for i in np.argsort(-a_score)[:20] if a_score[i] > 1.0]
    second = []
    if cons in ("first", "last", "nth"):
        k = {"first": 0, "last": -1}.get(cons, max(0, int(contract.get("n") or 1) - 1))
        if ent_ids and not anchor_units:
            second.append({"id": "constraint", "op": "occurrence", "entity_id": ent_ids[0], "k": k})
        elif anchor_units:
            second.append({"id": "constraint", "op": "stretch", "anchor_units": anchor_units, "k": k})
    elif cons in ("before", "after") and anchor_units:
        second.append({"id": "constraint", "op": "order", "anchor_unit": anchor_units[0], "relation": cons,
                       "window_s": REL_WINDOW})
    if second:
        r2 = svc.graph_ops(memory_id, second)
        score += graph(r2["scores"])
        applied.append({"op": second[0]["op"], "constraint": cons, "units": r2["results"]["constraint"]["units"][:6]})
    return {"scores": {u: float(s) for u, s in zip(store.ids, score)}, "ops": applied}


def answer_question(svc: MemoryService, memory_id: str, store: UnitStore, embedder, question: str,
                    options: List[str], frame_budget, answer_mode: str, q_index: "MA.QIndex", vlm: "MA.VLM",
                    video_path: str) -> Dict[str, Any]:
    t0 = time.time()
    c = svc.contract(memory_id, question, options)
    fused = fuse(svc, memory_id, store, embedder, c)
    plan = MA.select(q_index, fused["scores"], c.get("contract"), [tuple(t) for t in c["times"]],
                     frame_budget=frame_budget, frames_per_clip=8)
    # text-only memory (no unit has a clip vector): answer from the memory map alone
    clips = plan["clips"] if store.has_video.any() else None
    ans = MA.answer(vlm, q_index, video_path if clips else None, question, options, clips,
                    mode=plan["mode"], answer_mode=answer_mode)
    return {"contract": c.get("contract"), "contract_error": c.get("contract_error"), "times": c["times"],
            "ops": fused["ops"], "mode": plan["mode"], "frames": plan["frames"],
            "clips": [{"eid": cl["eid"], "span": cl["span"], "units": cl["unit_ids"]} for cl in plan["clips"]],
            "answer": ans["answer"], "reasoning": ans["reasoning"], "ledger": ans["ledger"],
            "stop_reason": ans["stop_reason"], "usage": ans["usage"], "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------
# benchmark driver
# ---------------------------------------------------------------------------------------------
def load_annotations(path: str, root_dir: str, sample_percent: float, videos: str) -> List[Dict]:
    data = json.load(open(os.path.expanduser(path), encoding="utf-8"))
    data = sorted(data, key=lambda d: d["video_id"])
    if videos:
        keep = set(videos.split(","))
        data = [d for d in data if d["video_id"] in keep]
    elif sample_percent < 100:
        stride = max(1, round(100 / sample_percent))
        data = data[::stride]                         # deterministic: every k-th video by id
    for d in data:
        d["video_file"] = os.path.join(os.path.expanduser(root_dir), d["video_path"])
    return data


def question_fields(q: Dict) -> Dict[str, Any]:
    """Question text, options and answer letter of one annotation entry (VideoOdyssey fields: options
    ship letter-prefixed, "A. 5", and the service re-adds the letters, so the prefix is stripped)."""
    options = [re.sub(r"^\s*[A-Za-z][.)]\s*", "", str(o)) for o in q.get("options", [])]
    task = q.get("question_type") or q.get("task") or ""
    return {"qid": str(q["question_id"]), "question": q["question"], "options": options,
            "gt": str(q.get("answer", "")).strip().upper()[:1], "task": task[0] if isinstance(task, list) else task}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://localhost:8192")
    p.add_argument("--annotations", required=True)
    p.add_argument("--root-dir", required=True, help="Directory the annotation video paths are relative to (as the service sees it)")
    p.add_argument("--local-root-dir", default="", help="Same directory as this client sees it, for unit frames (default: --root-dir)")
    p.add_argument("--sample-percent", type=float, default=100)
    p.add_argument("--videos", default="", help="Comma-separated video ids (overrides --sample-percent)")
    p.add_argument("--embedder", choices=sorted(EMBEDDERS), default="cosmos")
    p.add_argument("--device", default="cuda:0", help="cuda:N for cosmos; CPU or GPU (OpenVINO) for viclip")
    p.add_argument("--embedder-model", default="", help="Model id or path (default: nvidia/Cosmos-Embed1-224p; "
                   "for viclip the path of a viclip-b-fp16 OpenVINO package)")
    p.add_argument("--frame-budget", default="256", help="Total frames per question, or 'auto' (clips and frames per clip follow the question's contract)")
    p.add_argument("--answer-mode", choices=["reasoning", "direct"], default="reasoning")
    p.add_argument("--vlm-url", default=os.environ.get("VLM_BASE_URL", "http://localhost:41091/v1"),
                   help="OpenAI-compatible endpoint of the vision model that answers")
    p.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL_NAME", "Qwen/Qwen3.6-35B-A3B"))
    p.add_argument("--vlm-api-key", default=os.environ.get("VLM_API_KEY", "EMPTY"))
    p.add_argument("--build-concurrency", type=int, default=4, help="Memories constructed at the same time")
    p.add_argument("--concurrency", type=int, default=8, help="Questions answered at the same time")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    frame_budget = args.frame_budget if args.frame_budget == "auto" else int(args.frame_budget)
    os.makedirs(os.path.join(args.out, "ledger"), exist_ok=True)
    log_f = open(os.path.join(args.out, "run.log"), "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    svc = MemoryService(args.server)
    entries = load_annotations(args.annotations, args.root_dir, args.sample_percent, args.videos)
    n_q = sum(len(d["questions"]) for d in entries)
    log(f"{len(entries)} videos, {n_q} questions -> {args.out}  (frame_budget={frame_budget}, "
        f"answer_mode={args.answer_mode}, embedder={args.embedder})")
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    # 1. memories (in parallel; each call blocks until its memory is ready)
    memory_ids: Dict[str, str] = {}
    with ThreadPoolExecutor(args.build_concurrency) as ex:
        futs = {d["video_id"]: ex.submit(svc.construct, d["video_file"], None, 15.0, log) for d in entries}
        for vid, f in futs.items():
            try:
                memory_ids[vid] = f.result()
                log(f"memory ready: {vid} -> {memory_ids[vid]}")
            except Exception as e:  # noqa: BLE001
                log(f"memory FAILED: {vid}: {e}")

    # 2. questions
    embedder = EMBEDDERS[args.embedder](device=args.device, **({"model": args.embedder_model} if args.embedder_model else {}))
    results_path = os.path.join(args.out, "results.jsonl")
    done = set()
    if os.path.exists(results_path):
        done = {(r["video_id"], r["qid"]) for r in map(json.loads, open(results_path)) if r.get("pred")}
    out_f = open(results_path, "a", encoding="utf-8")
    local_root = args.local_root_dir or args.root_dir
    vlm = MA.VLM(args.vlm_url, args.vlm_model, args.vlm_api_key)
    for d in entries:
        vid = d["video_id"]
        if vid not in memory_ids:
            continue
        mid = memory_ids[vid]
        local_video = os.path.join(os.path.expanduser(local_root), d["video_path"])
        store = UnitStore.build(svc.units(mid), local_video, embedder,
                                os.path.join(args.out, "units", f"{mid}.{args.embedder}.npz"))
        q_index = svc.index(mid)
        qs = [question_fields(q) for q in d["questions"]]
        qs = [q for q in qs if (vid, q["qid"]) not in done]

        def run(q):
            try:
                return q, answer_question(svc, mid, store, embedder, q["question"], q["options"],
                                          frame_budget, args.answer_mode, q_index, vlm, local_video), None
            except Exception as e:  # noqa: BLE001
                return q, None, str(e)

        with ThreadPoolExecutor(args.concurrency) as ex:
            for q, r, err in ex.map(run, qs):
                rec = {"video_id": vid, "memory_id": mid, "qid": q["qid"], "task": q["task"], "gt": q["gt"],
                       "pred": (r or {}).get("answer"), "correct": bool(r and r["answer"] == q["gt"]),
                       "frames": (r or {}).get("frames"), "mode": (r or {}).get("mode"),
                       "stop_reason": (r or {}).get("stop_reason") or err, "seconds": (r or {}).get("seconds")}
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                if r:
                    json.dump({**rec, **r, "question": q["question"], "options": q["options"]},
                              open(os.path.join(args.out, "ledger", f"{vid}__{q['qid']}.json"), "w"),
                              ensure_ascii=False, indent=1)
                log(f"{vid} q{q['qid']}: pred={rec['pred']} gt={q['gt']} {'OK' if rec['correct'] else 'X'}"
                    + (f" ERROR {err}" if err else ""))

    # 3. summary
    rows = [json.loads(l) for l in open(results_path)]
    by_task: Dict[str, List[bool]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r["correct"])
    summary = {"questions": len(rows), "answered": sum(1 for r in rows if r["pred"]),
               "accuracy": round(100 * sum(r["correct"] for r in rows) / max(1, len(rows)), 2),
               "by_task": {t: {"n": len(v), "acc": round(100 * sum(v) / len(v), 2)} for t, v in sorted(by_task.items())},
               "stop_reasons": dict(Counter(r["stop_reason"] for r in rows if r["stop_reason"] != "answered"))}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    log(f"accuracy {summary['accuracy']}% ({sum(r['correct'] for r in rows)}/{len(rows)})")


if __name__ == "__main__":
    main()
