"""The loop, in three pieces the CLI drives:

- :func:`prepare`: scan, describe, embed (steps 1 to 3);
- :func:`find_duplicates`: candidate pairs and verdicts (step 4);
- :func:`fix`: merge accepted pairs, rescan, repeat until nothing is left (steps 5 and 6).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from midhra.describe import DescribeResult, describe_functions
from midhra.fuse import MergePlan, MergeRefused, merge, pair_blocker, plan_merge
from midhra.index import Pair, VectorIndex
from midhra.judge import DIFFERENT, Judgment, judge_pairs
from midhra.llm import LLM
from midhra.scanner import Scanner, ScanResult
from midhra.store import FunctionStore

PROPOSED = "proposed"


@dataclass
class Prepared:
    scan: ScanResult
    described: DescribeResult
    embedded: int


def prepare(
    store: FunctionStore,
    index: VectorIndex,
    llm: LLM,
    scanner: Scanner,
    *,
    workers: int = 8,
    on_describe: Callable[[int, int], None] | None = None,
) -> Prepared:
    """Bring the store and the index up to date with the code."""
    scan = scanner.scan(store)
    described = describe_functions(store, llm, workers=workers, on_progress=on_describe)
    embedded, _ = index.sync(store)
    return Prepared(scan, described, embedded)


@dataclass
class Findings:
    pairs: list[Pair] = field(default_factory=list)
    judgments: list[Judgment] = field(default_factory=list)
    """One per pair judged, in pair order (new and reused)."""
    skipped: int = 0
    """Pairs not sent to the model because the rewrite tool could never merge them."""

    @property
    def accepted(self) -> list[Judgment]:
        return [j for j in self.judgments if j.error is None and j.verdict != DIFFERENT]


def find_duplicates(
    store: FunctionStore,
    index: VectorIndex,
    llm: LLM,
    *,
    threshold: float = 0.85,
    batch_size: int = 50,
    max_pairs: int | None = None,
    workers: int = 8,
    on_judged: Callable[[Judgment], None] | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> Findings:
    """Judge every candidate pair above ``threshold``, most similar first.

    Pairs are sent to the model ``batch_size`` at a time until none is left;
    ``max_pairs`` optionally caps how many new pairs one call may judge (a
    budget guard). Verdicts are recorded, so a pair is judged once until one
    of its functions changes, and accepted verdicts are reused.
    ``on_batch(judged_so_far, still_to_judge)`` reports progress.
    """
    findings = Findings()
    tried: set[tuple[str, str]] = set()
    blocked: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    while True:
        pairs = index.candidate_pairs(store, threshold=threshold)
        fresh: list[Pair] = []
        for pair in pairs:
            key = (pair.a.id, pair.b.id)
            cached = store.judged(pair.a, pair.b)
            if cached is not None and cached["outcome"] == PROPOSED:
                if key not in seen:
                    seen.add(key)
                    j = _from_cache(pair, cached)
                    findings.pairs.append(pair)
                    findings.judgments.append(j)
                    if on_judged:
                        on_judged(j)
            elif key not in tried and key not in blocked:
                blocker = pair_blocker(store, pair.a, pair.b)
                if blocker is not None:
                    # The rewrite tool could never apply it: don't pay to judge it.
                    store.record_judgment(pair.a, pair.b, "unjudged", "unmergeable", blocker)
                    blocked.add(key)
                    findings.skipped += 1
                    continue
                fresh.append(pair)
        if max_pairs is not None:
            fresh = fresh[: max(0, max_pairs - len(tried))]
        if not fresh:
            return findings
        batch = fresh[:batch_size]
        if on_batch:
            on_batch(len(tried), len(fresh))
        for pair, j in zip(batch, judge_pairs(llm, batch, workers=workers)):
            key = (pair.a.id, pair.b.id)
            tried.add(key)
            seen.add(key)
            if j.error is None:
                if j.verdict == DIFFERENT:
                    store.record_judgment(pair.a, pair.b, j.verdict, "kept-apart", j.reason)
                else:
                    detail = {"keep": j.keep.id, "reason": j.reason, "fused_code": j.fused_code}
                    store.record_judgment(pair.a, pair.b, j.verdict, PROPOSED, json.dumps(detail))
            findings.pairs.append(pair)
            findings.judgments.append(j)
            if on_judged:
                on_judged(j)


def _from_cache(pair: Pair, cached: dict[str, str]) -> Judgment:
    detail = json.loads(cached["detail"])
    keep, remove = (pair.a, pair.b) if detail["keep"] == pair.a.id else (pair.b, pair.a)
    return Judgment(pair, cached["verdict"], keep, remove, detail["reason"], detail["fused_code"])


# What the confirm callback can answer.
YES, NO, ALL, QUIT = "yes", "no", "all", "quit"


@dataclass
class MergeEvent:
    judgment: Judgment
    outcome: str
    """merged, declined, refused, stale, syntax-error or tests-failed."""
    detail: str = ""
    files: list[str] = field(default_factory=list)


@dataclass
class FixReport:
    rounds: int = 0
    events: list[MergeEvent] = field(default_factory=list)
    stopped: bool = False

    @property
    def merged(self) -> int:
        return sum(1 for e in self.events if e.outcome == "merged")


def fix(
    root: str | Path,
    store: FunctionStore,
    index: VectorIndex,
    llm: LLM,
    scanner: Scanner,
    *,
    threshold: float = 0.85,
    test_command: str | None = None,
    max_rounds: int = 10,
    batch_size: int = 50,
    max_pairs: int | None = None,
    workers: int = 8,
    confirm: Callable[[Judgment, MergePlan], str] | None = None,
    on_event: Callable[[MergeEvent], None] | None = None,
    on_round: Callable[[int, Findings], None] | None = None,
) -> FixReport:
    """Judge every pair above the threshold, merge the accepted ones, and repeat
    on the changed code until a round merges nothing.

    ``confirm`` sees each merge before it happens and answers yes, no, all
    (yes to the rest) or quit. Without it every safe merge is applied.
    """
    report = FixReport()
    ask = confirm
    for number in range(1, max_rounds + 1):
        report.rounds = number
        prepare(store, index, llm, scanner, workers=workers)
        findings = find_duplicates(
            store, index, llm, threshold=threshold, batch_size=batch_size,
            max_pairs=max_pairs, workers=workers,
        )
        if on_round:
            on_round(number, findings)
        merged_this_round = 0
        for j in findings.accepted:
            # Earlier merges moved code around: work from fresh records.
            keep, remove = store.get(j.keep.id), store.get(j.remove.id)
            if (
                keep is None
                or remove is None
                or keep.content_hash != j.keep.content_hash
                or remove.content_hash != j.remove.content_hash
            ):
                continue  # paired again next round if still similar
            event = _merge_one(root, store, j, keep, remove, test_command, ask)
            if event.outcome == QUIT:
                report.stopped = True
                return report
            if event.outcome == ALL:
                ask = None
                event = _merge_one(root, store, j, keep, remove, test_command, None)
            report.events.append(event)
            if on_event:
                on_event(event)
            if event.outcome == "merged":
                merged_this_round += 1
                scanner.scan(store)
        if merged_this_round == 0:
            break
    return report


def _merge_one(root, store, j, keep, remove, test_command, ask) -> MergeEvent:
    if ask is not None:
        try:
            plan = plan_merge(root, store, keep, remove, j.fused_code)
        except MergeRefused as exc:
            store.record_judgment(keep, remove, j.verdict, "refused", str(exc))
            return MergeEvent(j, "refused", str(exc))
        answer = ask(j, plan)
        if answer == QUIT:
            return MergeEvent(j, QUIT)
        if answer == NO:
            store.record_judgment(keep, remove, j.verdict, "declined", "declined by user")
            return MergeEvent(j, "declined")
        if answer == ALL:
            return MergeEvent(j, ALL)
    outcome = merge(root, store, keep, remove, j.fused_code, test_command=test_command)
    store.record_judgment(keep, remove, j.verdict, outcome.outcome, outcome.detail)
    return MergeEvent(j, outcome.outcome, outcome.detail, outcome.files)
