# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from the dev repo; see dev-docs/porting-map.md.
"""Tool-calling / guided-JSON client for the memory build.

`openai_llm.async_infer` is single-turn, has no `tools=` and returns an
"Error: ..." string on failure; the agent needs multi-turn history, tool calls
and exceptions it can count, so this is a thin AsyncOpenAI wrapper instead.
The served model has no reasoning parser, so guided-JSON calls run with
thinking off (the grammar would otherwise forbid the <think> block) and any
<think>...</think> that leaks into free text is stripped.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncOpenAI

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


COMPACT = "Output compact minified JSON on a single line: no indentation, no newlines."


def usage_since(client, before: Dict[str, int]) -> Dict:
    """Difference of per-client snapshots, including unknown-cache responses.

    Never subtract shared-client counters to account for a video: other videos
    may be using it concurrently. Snapshot the VideoClient instead.
    """
    after = client.usage_snapshot()
    result = {k: after[k] - before[k] for k in ("tok_in", "tok_out", "llm_calls")}
    result["tok_cached"] = (None if after["cache_unknown_calls"] > before["cache_unknown_calls"]
                            else after["tok_cached"] - before["tok_cached"])
    result["cached_percent"] = (100 * result["tok_cached"] / result["tok_in"]
                                if result["tok_cached"] is not None and result["tok_in"] else None)
    return result


class LLMError(RuntimeError):
    def __init__(self, msg: str = "", partial: Optional[Dict] = None):
        super().__init__(msg)
        self.partial = partial               # best-effort parse of a truncated JSON output


def salvage_json(text: str) -> Optional[Dict]:
    """Parse a truncated JSON object: cut after the last closed container that leaves a
    parseable prefix and close the containers still open. None if nothing parses."""
    stack: List[str] = []
    cuts: List[tuple] = []                   # (end index, open containers after the close)
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
            cuts.append((i + 1, "".join(reversed(stack))))
    for end, closers in reversed(cuts[-200:]):
        try:
            out = json.loads(text[:end] + closers)
        except json.JSONDecodeError:
            continue
        return out if isinstance(out, dict) else None
    return None


RETRY_TEMPERATURE = 0.5
RETRY_REPETITION_PENALTY = 1.05


class OkfClient:
    def __init__(self, base_url: str, model: str, *, temperature: float = 0.0,
                 timeout: float = 3600.0, max_retries: int = 3, thinking: bool = False,
                 max_concurrency: int = 32, api_key: str = "EMPTY"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking = thinking
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=api_key or "EMPTY", timeout=timeout)
        self.sem = asyncio.Semaphore(max_concurrency)
        self.tok_in = self.tok_out = self.calls = 0
        self.tok_cached = self.cache_unknown_calls = 0
        self.bad_outputs: List[Dict] = []        # unparseable guided-JSON outputs (debug)

    def usage(self) -> Dict[str, int]:
        return {"tok_in": self.tok_in, "tok_out": self.tok_out, "llm_calls": self.calls}

    def usage_snapshot(self) -> Dict[str, int]:
        """Raw counters for usage_since(); usage() retains its legacy API."""
        return self.usage() | {"tok_cached": self.tok_cached,
                               "cache_unknown_calls": self.cache_unknown_calls}

    async def chat(self, messages: List[Dict[str, Any]], *, tools: Optional[List[Dict]] = None,
                   schema: Optional[Dict] = None, max_tokens: int = 8192,
                   thinking: Optional[bool] = None, label: str = "", log_from: int = 0,
                   temperature: Optional[float] = None,
                   repetition_penalty: Optional[float] = None) -> Dict[str, Any]:
        """One completion. Returns {"content", "tool_calls", "finish_reason",
        "prompt_tokens", "completion_tokens", "message"}; `message` is ready to
        append to history. Raises LLMError after `max_retries` failures.
        `label` / `log_from` are only used by VideoClient's call log."""
        think = (self.thinking if thinking is None else thinking) and schema is None
        kw: Dict[str, Any] = {"extra_body": {"chat_template_kwargs": {"enable_thinking": think}}}
        if repetition_penalty:
            kw["extra_body"]["repetition_penalty"] = repetition_penalty
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = "auto"
        if schema:
            kw["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "video_memory", "schema": schema, "strict": True}}
        last = None
        for attempt in range(self.max_retries):
            try:
                async with self.sem:
                    r = await self.client.chat.completions.create(
                        model=self.model, messages=messages,
                        temperature=self.temperature if temperature is None else temperature,
                        max_tokens=max_tokens, **kw)
                break
            except Exception as e:  # noqa: BLE001 - retried, then surfaced
                last = e
                await asyncio.sleep(2 * (attempt + 1))
        else:
            raise LLMError(f"{self.base_url}: {last}")
        self.calls += 1
        if r.usage:
            self.tok_in += r.usage.prompt_tokens
            self.tok_out += r.usage.completion_tokens
        details = getattr(r.usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None)
        if cached is None:
            self.cache_unknown_calls += 1
        else:
            self.tok_cached += cached
        ch = r.choices[0]
        content = _THINK.sub("", ch.message.content or "").strip()
        calls = []
        for tc in ch.message.tool_calls or []:
            calls.append({"id": tc.id, "name": tc.function.name,
                          "arguments": tc.function.arguments or "{}"})
        msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in calls]
        return {"content": content, "tool_calls": calls, "finish_reason": ch.finish_reason,
                "prompt_tokens": r.usage.prompt_tokens if r.usage else 0,
                "cached_tokens": cached,
                "completion_tokens": r.usage.completion_tokens if r.usage else 0, "message": msg}

    async def json(self, messages: List[Dict[str, Any]], schema: Dict, *,
                   max_tokens: int = 16384, label: str = "") -> Dict:
        """Guided-JSON call; one re-ask if the output does not parse (truncation).

        The grammar allows any whitespace and the model pretty-prints by default;
        asking for minified JSON cuts output tokens ~2.6x (the server-side
        disable_any_whitespace option is not honored by this vLLM build)."""
        messages = list(messages)
        last = dict(messages[-1])
        if isinstance(last["content"], list):       # multimodal (Phase 3 looks): add a text part
            last["content"] = last["content"] + [{"type": "text", "text": COMPACT}]
        else:
            last["content"] = str(last["content"]) + "\n\n" + COMPACT
        messages[-1] = last
        texts: List[str] = []
        for attempt in range(2):
            # greedy decoding can fall into a repetition loop (an entity or descriptor repeated
            # until max_tokens) and a greedy retry loops identically: retry with sampling + a
            # mild repetition penalty
            r = await self.chat(messages, schema=schema, max_tokens=max_tokens,
                                label=label + (f" (retry {attempt})" if attempt else ""),
                                temperature=RETRY_TEMPERATURE if attempt else None,
                                repetition_penalty=RETRY_REPETITION_PENALTY if attempt else None)
            try:
                return json.loads(r["content"])
            except json.JSONDecodeError as e:
                texts.append(r["content"])
                err = f"{e} (finish_reason={r['finish_reason']}, {len(r['content'])} chars)"
                self.bad_outputs.append({"error": err, "head": r["content"][:3000],
                                         "tail": r["content"][-3000:]})
                if attempt == 0:
                    messages = messages + [{"role": "user", "content":
                        "Your previous output was not valid JSON or was cut off. "
                        "Answer again, more compactly."}]
        salvaged = [d for d in map(salvage_json, texts) if d]
        raise LLMError(f"unparseable JSON: {err}",
                       partial=max(salvaged, key=lambda d: len(json.dumps(d))) if salvaged else None)

    async def count_tokens(self, text: str) -> int:
        """vLLM /tokenize (served tokenizer); falls back to chars/4."""
        url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            async with httpx.AsyncClient(timeout=60) as c:
                r = await c.post(f"{url}/tokenize", json={"model": self.model, "prompt": text})
                r.raise_for_status()
                return int(r.json()["count"])
        except Exception:  # noqa: BLE001
            return len(text) // 4

    async def max_model_len(self) -> Optional[int]:
        """Context window of the served model (vLLM /v1/models `max_model_len`); None if unknown."""
        try:
            async with httpx.AsyncClient(timeout=30) as c:
                r = await c.get(f"{self.base_url}/models",
                                headers={"Authorization": f"Bearer {self.client.api_key}"})
                r.raise_for_status()
                models = r.json().get("data", [])
        except Exception:  # noqa: BLE001
            return None
        for m in models:
            if m.get("id") == self.model and m.get("max_model_len"):
                return int(m["max_model_len"])
        return None


# ---------------------------------------------------------------------------
# Per-video call log (same layout as run_mcqa's per-question logs)
# ---------------------------------------------------------------------------


def _render_messages(messages: List[Dict[str, Any]]) -> str:
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):                  # multimodal: keep text, mark images
            c = "".join(p.get("text", "") + "\n" if p.get("type") == "text" else "<image>\n" for p in c)
        head = f"<{m['role']}" + (f" tool_call_id={m['tool_call_id']}" if m.get("tool_call_id") else "") + ">"
        body = c or ""
        if m.get("tool_calls"):
            body += "".join(f"\n[tool_call] {t['function']['name']}({t['function']['arguments']})"
                            for t in m["tool_calls"])
        out.append(f"{head}\n{body}")
    return "\n\n".join(out)


class VideoClient:
    """Wraps a shared OkfClient for one video: logs every call (prompt,
    response, tokens, seconds) to a readable file and counts this video's
    usage. A "[started]" line is written when a request is sent, so a call
    that hangs is visible while it runs."""

    def __init__(self, base: OkfClient, log_path, header: str = ""):
        self.base = base
        self.path = log_path
        self.tok_in = self.tok_out = self.calls = 0
        self.tok_cached = self.cache_unknown_calls = 0
        self.bad_outputs = base.bad_outputs
        self.n = 0
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(header + "\n" if header else "")

    def usage(self) -> Dict[str, int]:
        return {"tok_in": self.tok_in, "tok_out": self.tok_out, "llm_calls": self.calls}

    usage_snapshot = OkfClient.usage_snapshot

    def note(self, text: str) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")

    async def count_tokens(self, text: str) -> int:
        return await self.base.count_tokens(text)

    async def chat(self, messages, *, label: str = "", log_from: int = 0, **kw):
        import time
        self.n += 1
        n = self.n
        t0 = time.time()
        self.note(f"[started] #{n} {label} at {time.strftime('%H:%M:%S')}")
        try:
            r = await self.base.chat(messages, **kw)
        except Exception as e:
            self.note(f"[failed] #{n} {label} after {time.time() - t0:.0f}s: {e}")
            raise
        self.calls += 1
        self.tok_in += r["prompt_tokens"]
        self.tok_out += r["completion_tokens"]
        cached = r.get("cached_tokens")
        if cached is None:
            self.cache_unknown_calls += 1
        else:
            self.tok_cached += cached
        resp = r["content"] + "".join(f"\n[tool_call] {c['name']}({c['arguments']})" for c in r["tool_calls"])
        shown = messages[log_from:]
        self.note("\n" + "-" * 60 + f"\n--- #{n} {label} ---\n"
                  + (f"(messages {log_from}..{len(messages) - 1} of {len(messages)}; earlier ones logged above)\n"
                     if log_from else "")
                  + "[Prompt]\n" + _render_messages(shown) + "\n\n[Response]\n" + resp
                  + f"\n\n[Stats] prompt_tokens={r['prompt_tokens']} completion_tokens={r['completion_tokens']} "
                  f"cached_tokens={cached if cached is not None else 'null'} "
                  f"finish={r['finish_reason']} seconds={time.time() - t0:.1f}")
        return r

    json = OkfClient.json
