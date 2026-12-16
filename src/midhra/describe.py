"""Step 2: an LLM reads each function and writes what it actually does."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from midhra.llm import LLM
from midhra.models import FunctionRecord
from midhra.store import FunctionStore

MAX_CODE_CHARS = 12_000
ATTEMPTS = 3
MIN_WORDS = 4

SYSTEM = """You document source code for a tool that finds functions with the same behavior.
Describe what the function actually does, judged from its code, not from its name or comments.
Write 1 to 3 plain sentences covering: what it takes, what it returns, and any side effects
(I/O, mutation, exceptions). Be concrete about the computation. Do not repeat the function's
name, do not mention the language, do not use Markdown. Answer with the description only."""


def describe_prompt(fn: FunctionRecord) -> str:
    code = fn.code
    if len(code) > MAX_CODE_CHARS:
        code = code[:MAX_CODE_CHARS] + "\n... (truncated)"
    where = f" in {fn.parent}" if fn.parent else ""
    return f"A {fn.language} {fn.kind}{where}, from {fn.path}:\n\n{code}"


@dataclass
class DescribeResult:
    described: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)


def describe_functions(
    store: FunctionStore,
    llm: LLM,
    *,
    workers: int = 32,
    limit: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> DescribeResult:
    """Describe every function in the store that has no description yet.

    Calls run in parallel; each result is saved as soon as it arrives, so an
    interrupted run loses nothing.
    """
    todo = store.find(described=False)
    if limit is not None:
        todo = todo[:limit]
    result = DescribeResult()
    if not todo:
        return result

    def work(fn: FunctionRecord) -> str:
        # Models sometimes answer with nothing or a cut-off fragment: ask again.
        text = ""
        for _ in range(ATTEMPTS):
            text = " ".join(llm.complete(SYSTEM, describe_prompt(fn), max_tokens=400).split())
            if len(text.split()) >= MIN_WORDS:
                return text
        raise ValueError(f"no usable description after {ATTEMPTS} tries (last: {text!r})")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(work, fn): fn for fn in todo}
        for done, future in enumerate(as_completed(futures), 1):
            fn = futures[future]
            try:
                store.set_description(fn.id, future.result())
                result.described += 1
            except Exception as exc:  # one failed call must not stop the batch
                result.failures.append((fn.id, f"{type(exc).__name__}: {exc}"))
            if on_progress:
                on_progress(done, len(todo))
    return result
