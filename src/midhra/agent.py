"""Step 6: the loop. Scan, describe, embed, pair, judge, merge, repeat."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from midhra.describe import describe_functions
from midhra.fuse import merge
from midhra.index import Pair, VectorIndex
from midhra.judge import DIFFERENT, Judgment, judge_pairs
from midhra.llm import LLM
from midhra.scanner import Scanner
from midhra.store import FunctionStore


@dataclass
class RoundReport:
    number: int
    described: int = 0
    pairs: int = 0
    judgments: list[Judgment] = field(default_factory=list)
    merges: list[tuple[Judgment, str, str]] = field(default_factory=list)
    """(judgment, outcome, detail) for every merge attempted."""

    @property
    def merged(self) -> int:
        return sum(1 for _, outcome, _ in self.merges if outcome == "merged")


@dataclass
class RunReport:
    rounds: list[RoundReport] = field(default_factory=list)

    @property
    def merged(self) -> int:
        return sum(r.merged for r in self.rounds)


def run(
    root: str | Path,
    store: FunctionStore,
    index: VectorIndex,
    llm: LLM,
    *,
    scanner: Scanner | None = None,
    threshold: float = 0.85,
    apply: bool = False,
    test_command: str | None = None,
    max_rounds: int = 10,
    max_pairs: int = 50,
    workers: int = 8,
    log: Callable[[str], None] = lambda _msg: None,
) -> RunReport:
    """Run Midhra until no candidate pair above ``threshold`` is left.

    Without ``apply`` it stops after one round and only reports verdicts.
    With it, each accepted pair is merged by the rewrite tool, checked by
    ``test_command`` and rolled back if the tests fail. Every outcome is
    recorded in the store, so a pair is never judged twice unless one of its
    functions changes.
    """
    root = Path(root)
    scanner = scanner or Scanner(root)
    report = RunReport()

    for number in range(1, max_rounds + 1):
        rnd = RoundReport(number)
        report.rounds.append(rnd)

        scan = scanner.scan(store)
        log(f"round {number}: scanned {scan.files_scanned} changed files, {len(store)} functions")
        described = describe_functions(store, llm, workers=workers)
        rnd.described = described.described
        if described.described or described.failures:
            log(f"  described {described.described} functions, {len(described.failures)} failed")
        index.sync(store)

        pairs: list[Pair] = index.candidate_pairs(store, threshold=threshold)[:max_pairs]
        rnd.pairs = len(pairs)
        log(f"  {len(pairs)} candidate pairs at similarity >= {threshold}")
        if not pairs:
            break

        rnd.judgments = judge_pairs(llm, pairs, workers=workers)
        for j in rnd.judgments:
            a, b = j.pair.a, j.pair.b
            if j.error:
                log(f"  ? {a.qualified_name} / {b.qualified_name}: {j.error}")
                continue
            if j.verdict == DIFFERENT:
                store.record_judgment(a, b, j.verdict, "kept-apart", j.reason)
                continue
            log(
                f"  {j.verdict}: keep {j.keep.qualified_name} ({j.keep.path}), "
                f"remove {j.remove.qualified_name} ({j.remove.path}): {j.reason}"
            )
            if not apply:
                continue

            # Earlier merges this round moved code around: work from fresh records.
            keep, remove = store.get(j.keep.id), store.get(j.remove.id)
            if (
                keep is None
                or remove is None
                or keep.content_hash != j.keep.content_hash
                or remove.content_hash != j.remove.content_hash
            ):
                log("    skipped: one of them changed earlier this round")
                continue
            outcome = merge(
                root, store, keep, remove, j.fused_code, test_command=test_command
            )
            rnd.merges.append((j, outcome.outcome, outcome.detail))
            log(f"    {outcome.outcome}: {outcome.detail.splitlines()[-1] if outcome.detail else ''}")
            if outcome.merged:
                scanner.scan(store)
            else:
                store.record_judgment(keep, remove, j.verdict, outcome.outcome, outcome.detail)

        if not apply or rnd.merged == 0:
            break
    return report
