"""LLM access through any OpenAI-compatible chat API.

OpenRouter, OpenAI, Ollama, LM Studio, vLLM and most hosted providers speak
the same chat-completions protocol, so one client covers all of them. Pick
one with three settings:

==================  =========================================  ===========================
setting             environment variable                       default
==================  =========================================  ===========================
base URL            ``MIDHRA_BASE_URL``                        ``https://openrouter.ai/api/v1``
API key             ``MIDHRA_API_KEY`` (or ``OPENROUTER_API_KEY``,
                    ``OPENAI_API_KEY``)                        none; not needed for Ollama
model               ``MIDHRA_MODEL``                           none; required
reasoning           ``MIDHRA_REASONING`` (off/low/medium/high)  the model's default
==================  =========================================  ===========================

Thinking models write a hidden reasoning trace before every answer, which makes
each call many times slower. Describing and judging a function rarely needs it,
so ``reasoning = "off"`` is usually the fastest setting that still works.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class LLM(Protocol):
    """What Midhra needs from a model: one prompt in, text out."""

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str: ...


class LLMError(RuntimeError):
    pass


@dataclass
class LLMSettings:
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    timeout: float = 120.0
    max_retries: int = 6
    requests_per_minute: float | None = None
    """Client-side rate limit, for free tiers (OpenRouter ``:free`` models allow ~20/min)."""
    reasoning: str | None = None
    """``off``, ``low``, ``medium`` or ``high``; None keeps the model's default."""
    max_concurrency: int | None = None
    """Calls in flight at once. Halved on each rate limit, then grown back."""

    @classmethod
    def from_env(cls, **overrides: Any) -> LLMSettings:
        env = os.environ
        rpm = env.get("MIDHRA_RPM")
        settings = cls(
            model=env.get("MIDHRA_MODEL"),
            base_url=env.get("MIDHRA_BASE_URL") or DEFAULT_BASE_URL,
            api_key=env.get("MIDHRA_API_KEY")
            or env.get("OPENROUTER_API_KEY")
            or env.get("OPENAI_API_KEY"),
            requests_per_minute=float(rpm) if rpm else None,
            reasoning=env.get("MIDHRA_REASONING") or None,
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(settings, key, value)
        return settings


REASONING_LEVELS = ("off", "low", "medium", "high")


def request_extras(settings: LLMSettings) -> dict[str, Any]:
    """Provider-specific fields for the request body."""
    extra: dict[str, Any] = {}
    openrouter = "openrouter.ai" in (settings.base_url or DEFAULT_BASE_URL)
    if openrouter:
        extra["usage"] = {"include": True}  # OpenRouter then reports the cost
    level = (settings.reasoning or "").strip().lower()
    if level:
        if level not in REASONING_LEVELS:
            raise LLMError(f"reasoning must be one of {', '.join(REASONING_LEVELS)}, not {level!r}")
        if openrouter:
            extra["reasoning"] = {"enabled": False} if level == "off" else {"effort": level}
        elif level != "off":
            extra["reasoning_effort"] = level  # OpenAI and most compatible servers
    return extra


class AdaptiveGate:
    """A semaphore whose size halves on rate limits and creeps back up on success.

    Lets Midhra start with as many parallel calls as asked for and settle at
    whatever the provider actually allows, instead of guessing a safe number.
    """

    def __init__(self, limit: int | None) -> None:
        self.max = limit
        self.limit = limit
        self._active = 0
        self._wins = 0
        self._cond = threading.Condition()

    def __enter__(self) -> AdaptiveGate:
        if self.max is None:
            return self
        with self._cond:
            while self._active >= (self.limit or 1):
                self._cond.wait()
            self._active += 1
        return self

    def __exit__(self, *exc: object) -> None:
        if self.max is None:
            return
        with self._cond:
            self._active -= 1
            self._cond.notify_all()

    def shrink(self) -> None:
        if self.max is None:
            return
        with self._cond:
            self.limit = max(1, (self.limit or 1) // 2)
            self._wins = 0

    def grow(self) -> None:
        if self.max is None:
            return
        with self._cond:
            self._wins += 1
            if self._wins >= (self.limit or 1) and (self.limit or 1) < self.max:
                self.limit = (self.limit or 1) + 1
                self._wins = 0
                self._cond.notify_all()


class OpenAICompatibleLLM:
    """Chat-completions client. Thread-safe; share one across worker threads."""

    def __init__(self, settings: LLMSettings) -> None:
        if not settings.model:
            raise LLMError(
                "No model set. Set MIDHRA_MODEL (or pass --model), e.g. "
                "'qwen/qwen-2.5-coder-32b-instruct' on OpenRouter or 'qwen2.5-coder:7b' on Ollama."
            )
        from openai import OpenAI  # imported here so scanning never needs it

        self.settings = settings
        self._client = OpenAI(
            base_url=settings.base_url or DEFAULT_BASE_URL,
            # Local servers such as Ollama accept any key.
            api_key=settings.api_key or "not-needed",
            timeout=settings.timeout,
            max_retries=settings.max_retries,
        )
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self._gate = AdaptiveGate(settings.max_concurrency)
        self.notes: list[str] = []
        """Things worth telling the user once, such as a setting the model refused."""
        self.usage: dict[str, float] = {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0
        }

    def _throttle(self) -> None:
        rpm = self.settings.requests_per_minute
        if not rpm:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + 60.0 / rpm
        if wait > 0:
            time.sleep(wait)

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        from openai import BadRequestError, RateLimitError

        extra = request_extras(self.settings)
        for attempt in range(8):
            self._throttle()
            with self._gate:
                try:
                    response = self._client.chat.completions.create(
                        model=self.settings.model,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": user}],
                        temperature=self.settings.temperature,
                        max_tokens=max_tokens,
                        extra_body=extra or None,
                    )
                except BadRequestError as exc:
                    # Some models can't turn thinking off ("Reasoning is mandatory"):
                    # use the lowest level instead, once, for every later call too.
                    if self.settings.reasoning == "off" and "reason" in str(exc).lower():
                        with self._lock:
                            if self.settings.reasoning == "off":
                                self.settings.reasoning = "low"
                                self.notes.append(
                                    f"{self.settings.model} cannot turn reasoning off; "
                                    "using reasoning=low")
                        extra = request_extras(self.settings)
                        continue
                    raise
                except RateLimitError:
                    # The client already retried with backoff: fewer calls at once.
                    self._gate.shrink()
                    if attempt == 7:
                        raise
                    time.sleep(min(60.0, 2.0 ** attempt))
                    continue
            self._gate.grow()
            break
        u = getattr(response, "usage", None)
        with self._lock:
            self.usage["calls"] += 1
            if u is not None:
                self.usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                self.usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
                cost = getattr(u, "cost", None)
                if cost is None and getattr(u, "model_extra", None):
                    cost = u.model_extra.get("cost")
                self.usage["cost"] += float(cost or 0)
        if not response.choices:
            raise LLMError("empty response")
        return (response.choices[0].message.content or "").strip()


_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\n(.*?)\n?```\s*$", re.S)


def strip_fences(text: str) -> str:
    """Remove a Markdown code fence wrapped around a whole answer."""
    m = _FENCE.match(text.strip())
    return m.group(1) if m else text.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the JSON object in a model answer, tolerating fences and chatter."""
    text = strip_fences(text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"no JSON object in answer: {text[:200]!r}") from None
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"invalid JSON in answer: {exc}") from None
    if not isinstance(value, dict):
        raise LLMError("answer is not a JSON object")
    return value
