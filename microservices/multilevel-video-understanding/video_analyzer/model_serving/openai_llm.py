# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import asyncio
import re
from typing import List, Dict, Any, Optional, Tuple
import httpx
from openai import OpenAI, AsyncOpenAI

from video_analyzer.core.settings import settings
from video_analyzer.utils.logger import logger



REJECTED_PREFIX = "Error: request rejected by the model server"
CONTEXT_EXCEEDED = "the prompt is longer than the model context"
ASSUMED_CONTEXT_LEN = 32768      # used when the context window is neither configured nor reported by the server
_TOO_LONG = re.compile(r"context length|maximum context|too long|max_model_len|exceeds? the (max|context)", re.I)

_context_len_cache: Dict[Tuple[str, str], Tuple[int, str]] = {}
_served_ok: set = set()          # (base_url, model) found in the server's model list
_no_tokenize: set = set()        # servers without a working /tokenize, not asked again


def _rejected(e: Exception) -> bool:
    """A 4xx answer (but timeout, conflict, rate limit) rejects the request itself: retrying cannot help."""
    code = getattr(e, "status_code", None)
    return isinstance(code, int) and 400 <= code < 500 and code not in (408, 409, 429)


def _rejection(e: Exception) -> str:
    """Error text of a rejected request: its status and the server's reason (never the request content)."""
    body = getattr(e, "body", None)
    reason = ""
    if isinstance(body, dict):
        reason = body.get("message") or (body.get("error") or {}).get("message") or ""
    reason = str(reason or getattr(e, "message", "") or "")
    reason = CONTEXT_EXCEEDED if _TOO_LONG.search(reason) else reason[:200]
    return f"{REJECTED_PREFIX} (HTTP {e.status_code})" + (f": {reason}" if reason else "")


class ModelNotServed(Exception):
    """The model server lists its models, and the configured one is not among them."""

class LLM:
    """
    Language model for text processing with concurrent processing support.
    
    This class provides an interface to interact with OpenAI API-compatible
    language models, supporting concurrent requests and configurable parameters.
    
    Args:
        model_name: Name of the language model to use
        api_key: API key for authentication (optional if set in environment)
        base_url: Base URL for the API endpoint (optional for OpenAI-compatible APIs)
        remove_thinking: Whether to remove thinking patterns from responses (optional)
    """
    
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        remove_thinking: Optional[bool] = False,
    ):
        self.model_name = model_name

        # Use default values from config if parameters are None
        self.api_key = api_key
        self.base_url = base_url
        self.remove_thinking = remove_thinking
        logger.debug(f"Remove thinking: {'Enabled' if self.remove_thinking else 'Disabled'}")

        # Concurrency settings
        self.timeout = settings.MODEL_REQUEST_TIMEOUT
        self.max_retries = settings.MODEL_MAX_RETRIES
        self.temperature = settings.DEFAULT_TEMPERATURE
        self.max_tokens = settings.DEFAULT_MAX_TOKENS
        self.enable_thinking = settings.ENABLE_THINKING
        
        # Use remote inference
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

        # Token usage tracking (累加每次 vllm-ipex-serving 调用)
        self.total_prompt_tokens = 0  # Text tokens from vllm-ipex-serving (accumulated)
        self.total_completion_tokens = 0  # Completion tokens (accumulated)
        self.total_image_tokens = 0  # Image tokens calculated internally (accumulated)

        logger.debug("Configured remote inference serving")
    
    def infer(self, content: str|List[Dict[str, Any]]) -> str:
        """
        Run inference on a text prompt, in sync mode

        Args:
            content: 
                Option1. Text prompt to process
                Option2. List of contents with user's prompts to process

        Returns:
            Model's response
        """
        
        # Construct messages for the API
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content}
        ]
        response = self._remote_infer(msgs)
        
        if self.remove_thinking:
            response = self.remove_think_in_response(response)
            
        return response
    
    async def async_infer(self, content: str|List[Dict[str, Any]]) -> str:
        """
        Run inference on a text prompt, in async mode

        Args:
            content: 
                Option1. Text prompt to process
                Option2. List of contents with user's prompts to process

        Returns:
            Model's response
        """
        
        # Construct messages for the API
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content}
        ]
        
        response = await self._async_remote_infer(msgs)
        
        if self.remove_thinking:
            response = self.remove_think_in_response(response)
            
        return response
    
    def _remote_infer(self, messages: List[Dict[str, Any]]) -> str:
        """
        Run remote inference using OpenAI API.

        Args:
            messages: messages with user's prompts to process

        Returns:
            Model's response
        """
        retry_count = 0

        while retry_count < self.max_retries:
            try:
                logger.debug(f"Sending request to remote LLM: {self.model_name} (attempt {retry_count+1}/{self.max_retries})")
                logger.debug(f"API base URL: {self.base_url}")

                # Call the API
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    timeout=self.timeout,
                    max_tokens=self.max_tokens,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": self.enable_thinking
                        }
                    },
                )
                logger.debug("API call successful")

                # Extract and accumulate token usage from vllm-ipex-serving
                if hasattr(response, 'usage') and response.usage:
                    self.total_prompt_tokens += response.usage.prompt_tokens
                    self.total_completion_tokens += response.usage.completion_tokens
                    logger.debug(f"Token usage this call: {response.usage.prompt_tokens} input, "
                                f"{response.usage.completion_tokens} output")

                content = response.choices[0].message.content.strip()
                logger.debug(f"Successfully received response from remote LLM")
                return content

            except Exception as e:
                # type and HTTP status only: the error body can echo the request (frames)
                logger.warning("API call failed (attempt %s): %s %s", retry_count + 1,
                               type(e).__name__, getattr(e, "status_code", ""))
                if _rejected(e):
                    return _rejection(e)
                retry_count += 1
                if retry_count >= self.max_retries:
                    error_msg = "Error: API call failed after configured retries."
                    logger.error("API call failed after configured retries")
                    return error_msg
                
    async def _async_remote_infer(self, messages: List[Dict[str, Any]]) -> str:
        """
        Run remote inference asynchronously using OpenAI API.

        Args:
            messages: messages with user's prompts to process

        Returns:
            Model's response
        """
        retry_count = 0

        while retry_count < self.max_retries:
            try:
                logger.debug("Sending async request to remote LLM")

                # Call the API
                response = await self.async_client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    timeout=self.timeout,
                    max_tokens=self.max_tokens,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": self.enable_thinking
                        }
                    },
                )
                logger.debug("API call successful")

                # Extract and accumulate token usage from vllm-ipex-serving
                if hasattr(response, 'usage') and response.usage:
                    self.total_prompt_tokens += response.usage.prompt_tokens
                    self.total_completion_tokens += response.usage.completion_tokens
                    logger.debug("Recorded token usage for async request")

                content = response.choices[0].message.content.strip()
                logger.debug("Successfully received async response from remote LLM")
                return content

            except Exception as e:
                logger.warning("Async API call failed (attempt %s): %s %s", retry_count + 1,
                               type(e).__name__, getattr(e, "status_code", ""))
                if _rejected(e):
                    return _rejection(e)
                retry_count += 1
                if retry_count >= self.max_retries:
                    error_msg = "Error: API call failed after configured retries."
                    logger.error("Async API call failed after configured retries")
                    return error_msg
                # Wait before retrying
                await asyncio.sleep(1)

    def context_len(self) -> Tuple[int, str]:
        """
        Context window of the served model and where it came from: "env" (MODEL_SERVING_CONTEXT_LEN),
        "server" (max_model_len of /v1/models, vLLM-style servers) or "assumed" (ASSUMED_CONTEXT_LEN).
        """
        if settings.MODEL_SERVING_CONTEXT_LEN > 0:
            return settings.MODEL_SERVING_CONTEXT_LEN, "env"
        key = (str(self.base_url), self.model_name)
        if key not in _context_len_cache:
            entry = (self._served_models() or {}).get(self.model_name)
            if entry is not None and getattr(entry, "max_model_len", None):
                _context_len_cache[key] = (int(entry.max_model_len), "server")
            else:
                # not cached: the server may tell next time
                logger.warning(f"Model context window unknown, assuming {ASSUMED_CONTEXT_LEN} tokens "
                               "(set MODEL_SERVING_CONTEXT_LEN to the served context length)")
                return ASSUMED_CONTEXT_LEN, "assumed"
        return _context_len_cache[key]

    def _served_models(self) -> Optional[Dict[str, Any]]:
        """Models of the server's /v1/models by id; raises ModelNotServed if the configured model is not
        listed. None if the server cannot list its models."""
        try:
            models = {m.id: m for m in self.client.models.list(timeout=30).data}
        except Exception as e:
            logger.warning("Could not list the models of %s: %s", self.base_url, type(e).__name__)
            return None
        if self.model_name not in models:
            raise ModelNotServed(f"Model '{self.model_name}' is not served at {self.base_url} "
                                 f"(served: {', '.join(sorted(models)) or 'none'})")
        _served_ok.add((str(self.base_url), self.model_name))
        return models

    def check_served(self) -> None:
        """Raise ModelNotServed early if the server lists its models and the configured one is not there."""
        if (str(self.base_url), self.model_name) not in _served_ok:
            self._served_models()

    async def count_tokens(self, text: str) -> int:
        """Token count by the server's /tokenize (vLLM); a conservative estimate if not available."""
        url = str(self.base_url).rstrip("/")
        url = url[:-3] if url.endswith("/v1") else url
        if url not in _no_tokenize:
            try:
                async with httpx.AsyncClient(timeout=30) as c:
                    r = await c.post(f"{url}/tokenize", json={"model": self.model_name, "prompt": text})
                    r.raise_for_status()
                    return int(r.json()["count"])
            except Exception as e:
                logger.warning("Token counting by /tokenize unavailable (%s), using an estimate", type(e).__name__)
                _no_tokenize.add(url)
        # >= the real count for both English (~4 bytes/token) and CJK (3 bytes/char)
        return len(text.encode("utf-8")) // 3 + 1

    async def count_tokens_many(self, texts: List[str]) -> List[int]:
        """Token counts of many texts with one count: the total, shared out by UTF-8 length."""
        total = await self.count_tokens("\n".join(texts))
        sizes = [len(t.encode("utf-8")) + 1 for t in texts]
        return [-(-total * n // sum(sizes)) for n in sizes]

    @staticmethod
    def remove_think_in_response(response: str) -> str:
        index = response.rfind("</think>")
        if index > 0:
            response = response[index:]
            response = response.replace("</think>\n\n", "").replace("</think>", "")
        return response

    def get_token_usage(self) -> Dict[str, int]:
        """返回累计的 token 使用统计 (所有 vllm-ipex-serving 调用的总和 + image tokens)"""
        total = self.total_prompt_tokens + self.total_image_tokens + self.total_completion_tokens
        return {
            "prompt_tokens": self.total_prompt_tokens,  # Text prompt tokens only
            "image_tokens": self.total_image_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": total,  # Sum of all tokens
        }

    def reset_token_usage(self):
        """重置 token 计数器 (用于处理新请求时)"""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_image_tokens = 0