# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""The evidence contract of a question: what it asks, what locates the moment, the texts to embed.
Answering moved to the client (examples/memory_answer.py)."""

from typing import Any, Dict, List, Optional, Tuple

from video_analyzer.memory.okf.client import OkfClient
from video_analyzer.memory.query.qindex import QIndex, parse_times, split_stem
from video_analyzer.prompts import prompt_query_contract as QP

CONTRACT_MAX_TOKENS = 1024


def format_question(question: str, options: Optional[List[str]]) -> str:
    """The question as the dev repo poses it (run_mcqa.format_mc_user_prompt)."""
    if not options:
        return question
    opts = "\n".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options))
    return f"{question}\n\nOptions:\n{opts}"


# --------------------------------------------------------------------------- contract
async def contract(client: OkfClient, q: QIndex, question: str) -> Tuple[Optional[Dict], str]:
    """-> (contract, error). A failed parse returns (None, error); callers fall back to no anchors."""
    roster, ids = q.roster()
    try:
        out = await client.json(
            [{"role": "system", "content": QP.CONTRACT_SYSTEM},
             {"role": "user", "content": QP.CONTRACT_USER.format(roster=roster, question=question)}],
            QP.contract_schema(ids), max_tokens=CONTRACT_MAX_TOKENS, label="contract")
        return out, ""
    except Exception as e:  # noqa: BLE001
        return None, f"contract failed: {e}"


def explicit_times(q: QIndex, question: str) -> List[Tuple[float, float]]:
    """Time windows named in the question stem (not the options)."""
    return parse_times(split_stem(question), q.duration)


def embed_queries(question: str, contract: Optional[Dict]) -> Dict[str, Any]:
    """Texts a client embeds to score units: the question with its options, up to 4 sub-queries,
    and the anchor events (joined) when the contract names any."""
    c = contract or {}
    anchor_desc = [a["desc"] for a in c.get("anchors", []) if a.get("type") == "event" and a.get("desc")]
    return {"base": question,
            "subs": [s for s in c.get("sub_queries", []) if s.strip()][:4],
            "anchor": " ".join(anchor_desc) if anchor_desc else None}
