"""Judging pairs with a decisions model instead of a chat model.

OpenRouter's Decisions API (``POST /api/v1/decisions``) serves models that
answer typed questions directly: a choice among labels, with probabilities,
and no conversational text. They bill mostly for input tokens and answer in
one short call, so they are much cheaper and faster than asking a chat model
to think and write JSON. Examples: ``google/gemini-decision-2``,
``liquid/d1.3-ultra``.

A decisions model can say *whether* two functions are identical, fusable or
different, but it cannot write code. Identical pairs need no code: Midhra's
rewrite tool merges them. For the few pairs it calls fusable, the chat model
is asked for the fused version (and has the final word on that pair).
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any

from midhra.describe import MAX_CODE_CHARS
from midhra.index import Pair
from midhra.judge import DIFFERENT, FUSABLE, IDENTICAL, Judgment, _judge_once
from midhra.llm import DEFAULT_BASE_URL, AdaptiveGate, LLMSettings
from midhra.models import FunctionRecord

_DECISIONS_MODEL = re.compile(r"decision|^liquid/d\d", re.IGNORECASE)


def is_decisions_model(model: str | None) -> bool:
    """Whether a model id names a decisions model (no chat endpoint)."""
    return bool(model and _DECISIONS_MODEL.search(model))


VERDICT_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "function_A and function_B come from one codebase. Read the code itself; names and "
        "comments can mislead. Decide whether one can replace the other. When they are methods "
        "of two different classes, both methods stay and the kept body becomes one helper both "
        "call with their own self and arguments, so judge whether that body behaves the same "
        "for the other class too."
    ),
    "criteria": {
        IDENTICAL: (
            "Both compute the same result with the same side effects for every input and take "
            "the same parameters in the same order with the same meaning, so every call to the "
            "removed one works unchanged if only the function name changes."
        ),
        FUSABLE: (
            "Near-duplicates: one rewritten version of the kept function (typically with extra "
            "trailing optional parameters whose defaults keep the old behavior) can serve every "
            "existing call to both, unchanged except for the function name."
        ),
        DIFFERENT: (
            "Anything else, including when callers would have to change their arguments, or "
            "when it is not certain. A wrong merge breaks code; saying different costs nothing."
        ),
    },
}

KEEP_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": "If one of the two must survive, which one should it be?",
    "criteria": {
        "A": "function_A: clearer, more general, or better placed.",
        "B": "function_B: clearer, more general, or better placed.",
    },
}


QUESTIONS: dict[str, Any] = {"verdict": VERDICT_QUESTION, "keep": KEEP_QUESTION}


def _describe(fn: FunctionRecord) -> dict[str, str]:
    code = fn.code if len(fn.code) <= MAX_CODE_CHARS else fn.code[:MAX_CODE_CHARS] + "\n..."
    return {
        "name": fn.qualified_name,
        "kind": f"{fn.language} {fn.kind}",
        "location": f"{fn.path}:{fn.start_line}",
        "code": code,
    }


class DecisionsJudge:
    """Judges pairs through the Decisions API; asks ``chat`` for fused code."""

    def __init__(self, settings: LLMSettings, chat: Any | None = None) -> None:
        import httpx

        self.settings = settings
        self.chat = chat
        base = (settings.base_url or DEFAULT_BASE_URL).rstrip("/")
        self._url = f"{base}/decisions"
        self._http = httpx.Client(timeout=settings.timeout)
        self._gate = AdaptiveGate(settings.max_concurrency)
        self._lock = threading.Lock()
        self.usage: dict[str, float] = {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0
        }
        self.notes: list[str] = []

    def decide(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        """One Decisions request; returns its ``answers``. Retries rate limits and 5xx."""
        body = {"model": self.settings.model, "state": state, "questions": questions}
        key = self.settings.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        headers = {"Authorization": f"Bearer {key}"}
        last = ""
        for attempt in range(self.settings.max_retries + 1):
            with self._gate:
                resp = self._http.post(self._url, json=body, headers=headers)
            if resp.status_code == 200:
                self._gate.grow()
                data = resp.json()
                u = data.get("usage") or {}
                with self._lock:
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += u.get("input_tokens", 0) or 0
                    self.usage["completion_tokens"] += u.get("output_tokens", 0) or 0
                    self.usage["cost"] += float(u.get("cost") or 0)
                return data.get("answers") or {}
            last = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code == 429:
                self._gate.shrink()
            elif resp.status_code < 500:
                break  # bad request, auth, credits: retrying won't help
            time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(f"decisions request failed: {last}")

    def judge(self, pair: Pair) -> Judgment:
        try:
            answers = self.decide(pair_state(pair), QUESTIONS)
        except Exception as exc:
            return _failed(pair, exc)
        return self.to_judgment(pair, answers)

    def to_judgment(self, pair: Pair, answers: dict[str, Any]) -> Judgment:
        """A Judgment from the model's answers to :data:`QUESTIONS`."""
        try:
            verdict_answer = answers.get("verdict") or {}
            if verdict_answer.get("type") != "choice":
                raise RuntimeError("the model did not answer the verdict question")
            verdict = verdict_answer.get("choice")
            if verdict not in (IDENTICAL, FUSABLE, DIFFERENT):
                raise RuntimeError(f"unknown verdict {verdict!r}")
            keep_answer = answers.get("keep") or {}
            keep_label = keep_answer.get("choice") if keep_answer.get("type") == "choice" else "A"
            keep, remove = (pair.b, pair.a) if keep_label == "B" else (pair.a, pair.b)
            p = (verdict_answer.get("probabilities") or {}).get(verdict)
            reason = f"decision model: {verdict}" + (f" (p={p:.2f})" if p is not None else "")
            if verdict == FUSABLE:
                # Only a chat model can write the fused function; it decides this pair.
                if self.chat is None:
                    return Judgment(pair, DIFFERENT, keep, remove,
                                    reason + "; no chat model to write the fused code")
                return _judge_once(self.chat, pair)
            return Judgment(pair, verdict, keep, remove, reason)
        except Exception as exc:
            return _failed(pair, exc)


def _failed(pair: Pair, exc: Exception) -> Judgment:
    return Judgment(pair, DIFFERENT, pair.a, pair.b, "", None,
                    error=f"{type(exc).__name__}: {exc}")


def pair_state(pair: Pair) -> dict[str, Any]:
    return {"function_A": _describe(pair.a), "function_B": _describe(pair.b)}


class JudgeLanes:
    """Several decisions models sharing the pairs. Providers rate-limit each
    model on its own, so every lane adds throughput; each keeps its own
    adaptive gate. A failed call is retried on the next lane."""

    def __init__(self, lanes: list[Any]) -> None:
        if not lanes:
            raise ValueError("JudgeLanes needs at least one judge")
        self.lanes = lanes
        self._next = 0
        self._lock = threading.Lock()

    def _lane(self) -> Any:
        with self._lock:
            lane = self.lanes[self._next % len(self.lanes)]
            self._next += 1
        return lane

    def judge(self, pair: Pair) -> Judgment:
        return self._lane().judge(pair)

    @property
    def usage(self) -> dict[str, float]:
        total: dict[str, float] = {}
        for lane in self.lanes:
            for k, v in (getattr(lane, "usage", None) or {}).items():
                total[k] = total.get(k, 0) + v
        return total

    @property
    def notes(self) -> list[str]:
        return [n for lane in self.lanes for n in getattr(lane, "notes", ())]


LOCAL_PREFIX = "local:"


class LocalDecisionsJudge(DecisionsJudge):
    """An open-weight decisions model run on this machine, such as ``LiquidAI/d1-3B``.

    No API, no rate limit, no cost: pairs are scored in batches on the GPU
    (CUDA or Apple's MPS) or the CPU. The model ships its own inference code,
    so it is loaded with ``trust_remote_code``; only use models you trust.
    Select it with ``judge_model = "local:<Hugging Face id>"``.
    """

    def __init__(self, model_id: str, chat: Any | None = None, *, batch_size: int = 16,
                 device: str | None = None) -> None:
        self.model_id = model_id
        self.chat = chat
        self.batch_size = max(1, batch_size)
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        self.notes = []

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel

            device = self.device or ("cuda" if torch.cuda.is_available() else
                                     "mps" if torch.backends.mps.is_available() else "cpu")
            dtype = torch.float32 if device == "cpu" else torch.bfloat16
            model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True, dtype=dtype)
            self._model = model.to(device).eval()
        return self._model

    def _count(self, results: list[dict[str, Any]]) -> None:
        for r in results:
            u = r.get("usage") or {}
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += u.get("input_tokens", 0) or 0

    def decide(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        with self._lock:  # one model, one device: calls go one at a time
            result = self._load().system_one(state, questions)
            self._count([result])
        return result.get("answers") or {}

    def judge_many(self, pairs: list[Pair]) -> list[Judgment]:
        """Judge pairs in batches packed into one forward pass each."""
        out: list[Judgment] = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i : i + self.batch_size]
            try:
                with self._lock:
                    results = self._load().system_one_batch(
                        [(pair_state(p), QUESTIONS) for p in chunk])
                    self._count(results)
                out.extend(self.to_judgment(p, r.get("answers") or {})
                           for p, r in zip(chunk, results))
            except Exception as exc:
                out.extend(_failed(p, exc) for p in chunk)
        return out
