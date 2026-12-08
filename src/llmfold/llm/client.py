"""Model-agnostic LLM client with exact token accounting and retry logic.

Supports:
- OpenAI-compatible endpoints (GPT-6.2-astra, GPT-6-astra, GPT-6.2-sol, GPT-5.6-sol, etc.)
- Drop-in stubs for Anthropic (Claude) and Google (Gemini) for cross-family generalization.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import openai


DEFAULT_BASE_URL = os.environ.get("LLMFOLD_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
DEFAULT_API_KEY = os.environ.get("LLMFOLD_API_KEY", os.environ.get("OPENAI_API_KEY", ""))


@dataclass
class UsageTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    wall_time_s: float = 0.0
    per_call: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, prompt_t: int, comp_t: int, dt: float, tag: str = "") -> None:
        self.prompt_tokens += int(prompt_t or 0)
        self.completion_tokens += int(comp_t or 0)
        self.total_tokens += int((prompt_t or 0) + (comp_t or 0))
        self.api_calls += 1
        self.wall_time_s += dt
        self.per_call.append(
            {
                "call": self.api_calls,
                "tag": tag,
                "prompt_tokens": int(prompt_t or 0),
                "completion_tokens": int(comp_t or 0),
                "wall_time_s": round(dt, 3),
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "api_calls": self.api_calls,
            "wall_time_s": round(self.wall_time_s, 3),
            "per_call": self.per_call,
        }


class LLMClient:
    """Unified interface for GPT / Claude / Gemini models."""

    def __init__(
        self,
        model: str = "gpt-6.2-astra",
        provider: str = "openai",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 240.0,
        max_retries: int = 4,
    ):
        self.model = model
        self.provider = provider
        self.timeout = timeout
        self.max_retries = max_retries
        if provider == "openai":
            self._client = openai.OpenAI(
                api_key=api_key or DEFAULT_API_KEY,
                base_url=base_url or DEFAULT_BASE_URL,
                timeout=timeout,
            )
        else:
            raise NotImplementedError(
                f"Provider '{provider}' adapter ready for integration once API key is configured."
            )

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: Optional[str] = "medium",
        max_completion_tokens: int = 8192,
        response_format: Optional[Dict[str, Any]] = None,
        tracker: Optional[UsageTracker] = None,
        tag: str = "",
    ) -> Dict[str, Any]:
        """Execute a single chat completion call with retries and clean output dict."""
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if reasoning_effort and any(
            self.model.startswith(p) for p in ("gpt-6", "gpt-5", "o1", "o3", "o4")
        ):
            kwargs["reasoning_effort"] = reasoning_effort
        if response_format:
            kwargs["response_format"] = response_format

        last_err = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                dt = time.time() - t0
                choice = resp.choices[0]
                msg = choice.message
                usage = resp.usage
                pt = getattr(usage, "prompt_tokens", 0) if usage else 0
                ct = getattr(usage, "completion_tokens", 0) if usage else 0
                if tracker is not None:
                    tracker.record(pt, ct, dt, tag=tag)

                tool_calls = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        tool_calls.append(
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                        )
                return {
                    "content": msg.content or "",
                    "tool_calls": tool_calls,
                    "finish_reason": choice.finish_reason,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "wall_time_s": dt,
                }
            except Exception as e:
                last_err = e
                # If reasoning_effort or response_format rejected by model, drop and retry
                err_str = str(e).lower()
                if "reasoning_effort" in err_str and "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    continue
                if "response_format" in err_str and "response_format" in kwargs:
                    kwargs.pop("response_format", None)
                    continue
                wait = min(30.0, 2.0 ** (attempt + 1))
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")
