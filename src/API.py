#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Centralized API invocation utilities.

This module wraps model API calls (e.g., OpenAI Chat Completions) and returns
parsed JSON objects. Retries and simple backoff are handled here.
"""

from typing import Any, Dict, List, Optional, Union
import time
import random
import threading

from openai import OpenAI

from utils import safe_extract_json


class APIClient:
    """Lightweight API client that wraps chat completion calls.

    Initialize once per API key and reuse across calls.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        max_retries: int = 6,
        temperature: float = 0.0,
        timeout: float = 30.0,
        extra_create_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.extra_create_kwargs = extra_create_kwargs or {}
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.last_error: Optional[str] = None

        # instance-level usage tracking
        self._usage_lock = threading.Lock()
        self._usage_prompt_tokens: int = 0
        self._usage_completion_tokens: int = 0
        self._usage_total_tokens: int = 0

    def _accumulate_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        with self._usage_lock:
            self._usage_prompt_tokens += int(prompt_tokens or 0)
            self._usage_completion_tokens += int(completion_tokens or 0)
            self._usage_total_tokens += int(total_tokens or 0)

    def get_usage(self) -> Dict[str, int]:
        """Return accumulated token usage for this instance."""
        with self._usage_lock:
            return {
                "prompt_tokens": self._usage_prompt_tokens,
                "completion_tokens": self._usage_completion_tokens,
                "total_tokens": self._usage_total_tokens,
            }

    def snapshot_and_reset_usage(self) -> Dict[str, int]:
        """Return current usage and reset counters to zero (thread-safe)."""
        with self._usage_lock:
            usage = {
                "prompt_tokens": self._usage_prompt_tokens,
                "completion_tokens": self._usage_completion_tokens,
                "total_tokens": self._usage_total_tokens,
            }
            self._usage_prompt_tokens = 0
            self._usage_completion_tokens = 0
            self._usage_total_tokens = 0
            return usage

    def call_chat_json(self, *, prompt: str, max_tokens: int = 8192) -> Optional[Union[Dict[str, Any], List[Any], Any]]:
        """Send a user-only prompt and parse JSON response.

        Returns parsed JSON (dict, list, or other JSON-serializable type), or None on failure after retries.
        """
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                    **self.extra_create_kwargs,
                )
                # accumulate usage if present
                usage_obj = getattr(resp, "usage", None)
                if usage_obj is None and isinstance(resp, dict):
                    usage_obj = resp.get("usage")
                if usage_obj is not None:
                    # support both attribute and dict access patterns
                    p = getattr(usage_obj, "prompt_tokens", None)
                    if p is None and isinstance(usage_obj, dict):
                        p = usage_obj.get("prompt_tokens")
                    c = getattr(usage_obj, "completion_tokens", None)
                    if c is None and isinstance(usage_obj, dict):
                        c = usage_obj.get("completion_tokens")
                    t = getattr(usage_obj, "total_tokens", None)
                    if t is None and isinstance(usage_obj, dict):
                        t = usage_obj.get("total_tokens")
                    self._accumulate_usage(
                        prompt_tokens=int(p or 0),
                        completion_tokens=int(c or 0),
                        total_tokens=int(t or 0),
                    )

                content = resp.choices[0].message.content
                # remove the think part
                if '</think>' in content:
                    # print(content)

                    content = content.split('</think>')[-1].strip()
                # print(attempt)
                # print('====================')
                # print(f'API calling internal response: \n \n {content}')
                # print('====================')

                parsed = safe_extract_json(content)
                if parsed is not None:
                    self.last_error = None
                    return parsed
                raise ValueError("Invalid JSON content returned by model")
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    print(f"  WARNING: [call_chat_json] retry {attempt}/{self.max_retries}, error: {exc}")
                    time.sleep(2 * attempt + random.uniform(0, 2))
                else:
                    print(f"  WARNING: [call_chat_json] all {self.max_retries} retries failed, last error: {exc}")
                    self.last_error = str(exc)
                    return [str(exc)]
        return [None]
    def call_chat_json_with_tool(self, *, prompt: str) -> Optional[Union[Dict[str, Any], List[Any], Any]]:
        """Send a user-only prompt and parse JSON response.

        Returns parsed JSON (dict, list, or other JSON-serializable type), or None on failure after retries.
        
        支持解析以下格式：
        - JSON 对象（dict）
        - JSON 数组（list）
        - JSONL 格式（每行一个 JSON 对象）
        - 其他 JSON 可序列化类型
        """
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.responses.create(
                model=self.model,
                input=[{
                    "role": "user",
                    "content": prompt}],
                tools=[{"type": "web_search"}],
                tool_choice="auto",
                max_output_tokens=8192,
                    )
                # accumulate usage if present
                # print(resp)
                usage_obj = getattr(resp, "usage", None)
                if usage_obj is None and isinstance(resp, dict):
                    usage_obj = resp.get("usage")
                if usage_obj is not None:
                    # support both attribute and dict access patterns
                    p = getattr(usage_obj, "prompt_tokens", None)
                    if p is None and isinstance(usage_obj, dict):
                        p = usage_obj.get("prompt_tokens")
                    c = getattr(usage_obj, "completion_tokens", None)
                    if c is None and isinstance(usage_obj, dict):
                        c = usage_obj.get("completion_tokens")
                    t = getattr(usage_obj, "total_tokens", None)
                    if t is None and isinstance(usage_obj, dict):
                        t = usage_obj.get("total_tokens")
                    self._accumulate_usage(
                        prompt_tokens=int(p or 0),
                        completion_tokens=int(c or 0),
                        total_tokens=int(t or 0),
                    )
                # response format
                # print(resp)
                content = resp.output_text
                parsed = safe_extract_json(content)
                if parsed is not None:
                    self.last_error = None
                    return parsed
                raise ValueError("Invalid JSON content returned by model")
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    print(f"  WARNING: [call_chat_json_with_tool] retry {attempt}/{self.max_retries}, error: {exc}")
                    time.sleep(2 ** attempt + random.uniform(0, 2))
                else:
                    print(f"  WARNING: [call_chat_json_with_tool] all {self.max_retries} retries failed, last error: {exc}")
                    self.last_error = str(exc)
                    return [str(exc)]
        return [None]
        #       tools=[{"type": "web_search"}],   # 启用联网检索
#   tool_choice="auto",               # 允许模型自行调用检索

    def call_chat_text(
        self,
        *,
        prompt: str,
        max_tokens: int = 4096,
    ) -> Optional[str]:
        """Call chat completion API and return raw text (no JSON parsing)."""
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                )
                # accumulate usage if present
                usage_obj = getattr(resp, "usage", None)
                if usage_obj is None and isinstance(resp, dict):
                    usage_obj = resp.get("usage")
                if usage_obj is not None:
                    p = getattr(usage_obj, "prompt_tokens", None)
                    if p is None and isinstance(usage_obj, dict):
                        p = usage_obj.get("prompt_tokens")
                    c = getattr(usage_obj, "completion_tokens", None)
                    if c is None and isinstance(usage_obj, dict):
                        c = usage_obj.get("completion_tokens")
                    t = getattr(usage_obj, "total_tokens", None)
                    if t is None and isinstance(usage_obj, dict):
                        t = usage_obj.get("total_tokens")
                    self._accumulate_usage(
                        prompt_tokens=int(p or 0),
                        completion_tokens=int(c or 0),
                        total_tokens=int(t or 0),
                    )

                return resp.choices[0].message.content
            except Exception as exc:
                if attempt < self.max_retries:
                    print(f"  WARNING: [call_chat_text] retry {attempt}/{self.max_retries}, error: {exc}")
                    time.sleep(2 ** attempt + random.uniform(0, 2))
                else:
                    print(f"  WARNING: [call_chat_text] all {self.max_retries} retries failed, last error: {exc}")
                    self.last_error = str(exc)
                    return None
        return None




def call_chat_json(
    *,
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    max_retries: int = 6,
    temperature: float = 0.0,
) -> Optional[Union[Dict[str, Any], List[Any], Any]]:
    """Function wrapper kept for backward compatibility."""
    client = APIClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_retries=max_retries,
        temperature=temperature,
    )
    return client.call_chat_json(prompt=prompt)


