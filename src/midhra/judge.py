"""Step 4b: an LLM reads both functions of a candidate pair and decides."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from midhra.describe import MAX_CODE_CHARS
from midhra.index import Pair
from midhra.llm import LLM, LLMError, parse_json_object, strip_fences
from midhra.models import FunctionRecord

IDENTICAL = "identical"
FUSABLE = "fusable"
DIFFERENT = "different"

SYSTEM = """You review two functions from one codebase and decide whether one can replace the other.
Read the code itself; names, comments and descriptions can be misleading.

Answer with one JSON object and nothing else:
{"verdict": "identical" | "fusable" | "different",
 "keep": "A" | "B",
 "reason": "one sentence",
 "fused_code": "complete source of the kept function, only when verdict is fusable"}

- "identical": both compute the same result with the same side effects for every input, and both
  take the same parameters in the same order with the same meaning, so every existing call to the
  removed function works unchanged if only the function name in the call changes.
- "fusable": they are near-duplicates, and ONE rewritten version of the kept function can serve
  every existing call to both, unchanged except for the function name. Typically this means adding
  trailing optional parameters whose defaults keep the old behavior. Give that rewritten function
  in "fused_code": the complete definition, with the kept function's name, kind and placement
  (method stays a method), written in the same style and indentation as the original.
- "different": anything else, including when the merge would need callers to change their
  arguments, or when you are not sure. Being wrong here costs nothing; a wrong merge breaks code.

"keep" names the function that survives: prefer the clearer, more general, better placed one.

When A and B are methods of two different classes, neither is deleted: both classes keep their
method, and the body of "keep" becomes one shared helper that both methods call with their own
arguments (self included). So "identical" there means the kept body behaves exactly the same when
called with the other class's instance and arguments (check every attribute and method it uses on
self exists and means the same on both classes)."""


@dataclass(frozen=True)
class Judgment:
    pair: Pair
    verdict: str
    keep: FunctionRecord
    remove: FunctionRecord
    reason: str
    fused_code: str | None = None
    error: str | None = None


def _show(label: str, fn: FunctionRecord) -> str:
    code = fn.code if len(fn.code) <= MAX_CODE_CHARS else fn.code[:MAX_CODE_CHARS] + "\n..."
    return (
        f"### {label}: {fn.qualified_name} ({fn.language} {fn.kind}) in {fn.path}:{fn.start_line}\n"
        f"```\n{code}\n```"
    )


def judge_prompt(pair: Pair) -> str:
    return f"{_show('A', pair.a)}\n\n{_show('B', pair.b)}"


ATTEMPTS = 3


def judge_pair(llm: LLM, pair: Pair) -> Judgment:
    """Ask up to ``ATTEMPTS`` times; an unusable answer becomes an error judgment.

    A judge with its own ``judge(pair)`` method (a decisions model, see
    :mod:`midhra.decisions`) is used as is.
    """
    custom = getattr(llm, "judge", None)
    if callable(custom):
        result = custom(pair)
        for _ in range(ATTEMPTS - 1):
            if result.error is None:
                break
            result = custom(pair)
        return result
    result = _judge_once(llm, pair)
    for _ in range(ATTEMPTS - 1):
        if result.error is None:
            break
        result = _judge_once(llm, pair)
    return result


def _judge_once(llm: LLM, pair: Pair) -> Judgment:
    try:
        answer = parse_json_object(llm.complete(SYSTEM, judge_prompt(pair), max_tokens=4096))
        verdict = str(answer.get("verdict", "")).strip().lower()
        if verdict not in (IDENTICAL, FUSABLE, DIFFERENT):
            raise LLMError(f"unknown verdict {verdict!r}")
        keep_label = str(answer.get("keep", "A")).strip().upper()
        keep, remove = (pair.b, pair.a) if keep_label == "B" else (pair.a, pair.b)
        fused = answer.get("fused_code") if verdict == FUSABLE else None
        if verdict == FUSABLE:
            if not isinstance(fused, str) or not fused.strip():
                raise LLMError("fusable verdict without fused_code")
            fused = strip_fences(fused)
            if not re.search(rf"(?<![\w$]){re.escape(keep.name)}(?![\w$])", fused):
                raise LLMError(f"fused_code does not define {keep.name}")
        return Judgment(pair, verdict, keep, remove, str(answer.get("reason", "")), fused)
    except Exception as exc:
        return Judgment(
            pair, DIFFERENT, pair.a, pair.b, "", None, error=f"{type(exc).__name__}: {exc}"
        )


def judge_pairs(
    llm: LLM,
    pairs: Sequence[Pair],
    *,
    workers: int = 32,
    on_result: Callable[[Judgment], None] | None = None,
) -> list[Judgment]:
    """Judge pairs in parallel. Order of the result matches ``pairs``."""
    many = getattr(llm, "judge_many", None)
    if not callable(many):
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(lambda p: judge_pair(llm, p), pairs))
        if on_result:
            for j in results:
                on_result(j)
        return results
    # A local model scores whole batches at once; retry only what failed.
    # Work in slices so progress (and saved verdicts) keep flowing.
    results = []
    step = max(1, getattr(llm, "batch_size", 16)) * 8
    for i in range(0, len(pairs), step):
        part = many(list(pairs[i : i + step]))
        part = [judge_pair(llm, j.pair) if j.error else j for j in part]
        if on_result:
            for j in part:
                on_result(j)
        results.extend(part)
    return results
