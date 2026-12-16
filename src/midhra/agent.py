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
from midhra.fuse import (
    MergePlan,
    MergeRefused,
    is_shared_body,
    merge,
    pair_blocker,
    plan_join,
    plan_merge,
    restore,
    run_tests,
    shared_helper_of,
)
from midhra.index import Pair, VectorIndex
from midhra.judge import DIFFERENT, Judgment, judge_pairs
from midhra.llm import LLM
from midhra.prefilter import DEFAULT_CUTOFF, prefilter_reason
from midhra.scanner import Scanner, ScanResult
from midhra.store import FunctionStore
from midhra.testscope import TestMap, scoped_command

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
    workers: int = 32,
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
    filtered: int = 0
    """Pairs not sent to the model because their code is written too differently."""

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
    workers: int = 32,
    prefilter: float = DEFAULT_CUTOFF,
    on_judged: Callable[[Judgment], None] | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> Findings:
    """Judge every candidate pair above ``threshold``, most similar first.

    Pairs are sent to the model ``batch_size`` at a time until none is left;
    ``max_pairs`` optionally caps how many new pairs one call may judge (a
    budget guard). Pairs whose code shape similarity is below ``prefilter``
    are skipped for free (see :mod:`midhra.prefilter`). Verdicts are recorded, so a pair is judged once until one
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
                reason = prefilter_reason(pair.a, pair.b, prefilter)
                if reason is not None:
                    store.record_judgment(pair.a, pair.b, "unjudged", "filtered", reason)
                    blocked.add(key)
                    findings.filtered += 1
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
    test_runs: int = 0
    scoped_runs: int = 0
    """Test runs that ran only the tests covering the changed functions."""
    final_check: bool | None = None
    """Whether the full suite passed at the end of a scoped run (None: not run)."""

    @property
    def merged(self) -> int:
        return sum(1 for e in self.events if e.outcome == "merged")


@dataclass
class Tester:
    """Runs the tests for a batch: the scoped subset when a test map is given."""

    root: str | Path
    command: str | None
    store: FunctionStore | None = None
    test_map: TestMap | None = None
    template: str | None = None
    runs: int = 0
    scoped_runs: int = 0

    @property
    def scoped(self) -> bool:
        return bool(self.command and self.test_map and self.template)

    def run(self, touched: set[str], files: set[str]) -> tuple[bool, str]:
        if not self.command:
            return True, ""
        command = self.command
        if self.scoped:
            assert self.test_map is not None and self.template is not None
            scoped = scoped_command(self.test_map, self.template, touched, self.root)
            if scoped is None and self.store is not None:
                # No test runs the edited functions: take any test that runs code
                # in the edited files, so at least they are imported and exercised.
                wider = set(touched) | {f.id for p in files for f in self.store.find(path=p)}
                scoped = scoped_command(self.test_map, self.template, wider, self.root)
            if scoped:
                command = scoped
                self.scoped_runs += 1
            # None (nothing covers the files) or "" (too many tests): full suite.
        self.runs += 1
        return run_tests(self.root, command)

    def run_full(self) -> tuple[bool, str]:
        self.runs += 1
        return run_tests(self.root, self.command) if self.command else (True, "")


def fix(
    root: str | Path,
    store: FunctionStore,
    index: VectorIndex,
    llm: LLM,
    scanner: Scanner,
    *,
    threshold: float = 0.85,
    test_command: str | None = None,
    test_batch: int = 1,
    max_rounds: int = 10,
    batch_size: int = 50,
    max_pairs: int | None = None,
    workers: int = 32,
    confirm: Callable[[Judgment, MergePlan], str] | None = None,
    on_event: Callable[[MergeEvent], None] | None = None,
    on_round: Callable[[int, Findings], None] | None = None,
    judge_llm: LLM | None = None,
    test_map: TestMap | None = None,
    scoped_test_command: str | None = None,
    prefilter: float = DEFAULT_CUTOFF,
) -> FixReport:
    """Judge every pair above the threshold, merge the accepted ones, and repeat
    on the changed code until a round merges nothing.

    ``confirm`` sees each merge before it happens and answers yes, no, all
    (yes to the rest) or quit. Without it every safe merge is applied.

    ``test_batch`` merges that many pairs before running the tests once. When
    a batch fails, it is rolled back and split in half until each failing
    merge is found on its own, so every merge that stays has passed the tests
    together with the ones before it. 1 tests after every merge.

    ``llm`` describes functions; ``judge_llm`` (default: the same) gives the
    pair verdicts, so a fast decision model can judge.

    With ``test_map`` and ``scoped_test_command`` (the test command with
    ``{tests}`` for the labels) each batch runs only the tests that cover the
    functions it edited, and the full ``test_command`` runs once at the end. If
    that final run fails, every merge is undone and replayed with the full
    suite, so the end result is always verified by the whole suite.
    """
    report = FixReport()
    ask = confirm
    test_batch = max(1, test_batch)
    tester = Tester(root, test_command, store, test_map, scoped_test_command)
    kept: dict[str, bytes] = {}  # original contents of every file a kept merge changed

    def emit(event: MergeEvent) -> None:
        report.events.append(event)
        if on_event:
            on_event(event)

    for number in range(1, max_rounds + 1):
        report.rounds = number
        prepare(store, index, llm, scanner, workers=workers)
        findings = find_duplicates(
            store, index, judge_llm or llm, threshold=threshold, batch_size=batch_size,
            max_pairs=max_pairs, workers=workers, prefilter=prefilter,
        )
        if on_round:
            on_round(number, findings)
        before = report.merged
        pending: list[Judgment] = []
        for j in findings.accepted:
            if ask is not None:
                fresh = _fresh(store, j)
                target = _join_target(store, j) if fresh is None else None
                if fresh is None and target is None:
                    continue  # paired again next round if still similar
                try:
                    plan = plan_join(root, store, *target) if target else \
                        plan_merge(root, store, fresh[0], fresh[1], j.fused_code)
                except MergeRefused as exc:
                    store.record_judgment(j.keep, j.remove, j.verdict, "refused", str(exc))
                    emit(MergeEvent(j, "refused", str(exc)))
                    continue
                answer = ask(j, plan)
                if answer == QUIT:
                    _merge_batch(root, store, scanner, pending, tester, emit, kept)
                    report.stopped = True
                    return _finish(root, store, scanner, report, tester, kept, emit, test_batch)
                if answer == NO:
                    store.record_judgment(j.keep, j.remove, j.verdict, "declined", "declined by user")
                    emit(MergeEvent(j, "declined"))
                    continue
                if answer == ALL:
                    ask = None
            pending.append(j)
            if len(pending) >= test_batch:
                _merge_batch(root, store, scanner, pending, tester, emit, kept)
                pending = []
        _merge_batch(root, store, scanner, pending, tester, emit, kept)
        if report.merged == before:
            break
    return _finish(root, store, scanner, report, tester, kept, emit, test_batch)


def _finish(root, store, scanner, report, tester, kept, emit, test_batch) -> FixReport:
    """The full suite once, after a scoped run; replay with it if it fails."""
    if tester.scoped and report.merged:
        ok, output = tester.run_full()
        report.final_check = ok
        if not ok:
            merged = [e.judgment for e in report.events if e.outcome == "merged"]
            report.events = [e for e in report.events if e.outcome != "merged"]
            restore(root, kept)
            scanner.scan(store)
            full = Tester(root, tester.command)
            for i in range(0, len(merged), test_batch):
                _merge_batch(root, store, scanner, merged[i : i + test_batch], full, emit, {})
            tester.runs += full.runs
    report.test_runs, report.scoped_runs = tester.runs, tester.scoped_runs
    return report


def _fresh(store: FunctionStore, j: Judgment):
    """Current records for a judgment, or None when earlier merges changed them."""
    keep, remove = store.get(j.keep.id), store.get(j.remove.id)
    if (
        keep is None
        or remove is None
        or keep.content_hash != j.keep.content_hash
        or remove.content_hash != j.remove.content_hash
    ):
        return None
    return keep, remove


def _join_target(store: FunctionStore, j: Judgment):
    """(helper, method) when one side of an identical pair became a wrapper around a
    shared helper earlier in the run and the other side is unchanged."""
    if j.verdict != "identical" or not is_shared_body(j.keep, j.remove):
        return None
    keep, remove = store.get(j.keep.id), store.get(j.remove.id)
    if keep is None or remove is None:
        return None
    if remove.content_hash == j.remove.content_hash and keep.content_hash != j.keep.content_hash:
        wrapper, member = keep, remove
    elif keep.content_hash == j.keep.content_hash and remove.content_hash != j.remove.content_hash:
        wrapper, member = remove, keep
    else:
        return None
    helper = shared_helper_of(store, wrapper)
    return (helper, member) if helper is not None else None


def _merge_batch(root, store, scanner, batch, tester, emit, kept) -> None:
    """Apply ``batch`` untested, run the tests once, and bisect on failure."""
    if not batch:
        return
    snapshot: dict[str, bytes] = {}
    applied: list[tuple[Judgment, object, object, object]] = []
    for j in batch:
        fresh = _fresh(store, j)
        join = False
        if fresh is None:
            target = _join_target(store, j)
            if target is None:
                continue  # paired again next round if still similar
            # One side already shares a helper with a third method: join it.
            helper, member = target
            outcome = merge(root, store, helper, member, test_command=None, join=True)
            keep, remove, join = j.keep, j.remove, True
        else:
            keep, remove = fresh
            outcome = merge(root, store, keep, remove, j.fused_code, test_command=None)
        if not outcome.merged:
            store.record_judgment(keep, remove, j.verdict, outcome.outcome, outcome.detail)
            emit(MergeEvent(j, outcome.outcome, outcome.detail, outcome.files))
            continue
        for path, data in outcome.backups.items():
            snapshot.setdefault(path, data)
        applied.append((j, keep, remove, outcome))
        scanner.scan(store)
    if not applied:
        return
    touched = {fid for *_, o in applied for fid in o.touched}
    files = {path for *_, o in applied for path in o.files}
    ok, output = tester.run(touched, files)
    if ok:
        for path, data in snapshot.items():
            kept.setdefault(path, data)
        for j, keep, remove, outcome in applied:
            store.record_judgment(keep, remove, j.verdict, "merged", outcome.detail)
            emit(MergeEvent(j, "merged", outcome.detail, outcome.files))
        return
    restore(root, snapshot)
    scanner.scan(store)
    if len(applied) == 1:
        j, keep, remove, outcome = applied[0]
        store.record_judgment(keep, remove, j.verdict, "tests-failed", output)
        emit(MergeEvent(j, "tests-failed", output, outcome.files))
        return
    half = len(applied) // 2
    items = [a[0] for a in applied]
    _merge_batch(root, store, scanner, items[:half], tester, emit, kept)
    _merge_batch(root, store, scanner, items[half:], tester, emit, kept)
