"""Before/after numbers for ``midhra report``.

Everything here is measured from the source with tree-sitter, the same way
for every supported language, so the numbers are comparable between runs:

- code lines: lines holding at least one token that is not a comment;
- functions, average function length;
- cyclomatic complexity: 1 + decision points (if, loops, case, catch,
  and/or, ternaries) per function, summed and averaged;
- duplicated code, measured like PMD CPD / jscpd: a run of at least
  ``MIN_TOKENS`` identical tokens that appears twice or more anywhere counts
  as duplicated, and every line it covers is a duplicated line;
- exact-duplicate functions: functions whose bodies are identical apart from
  comments and formatting (stubs excluded).
"""

from __future__ import annotations

import io
import subprocess
import tarfile
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from tree_sitter import Node

from midhra.languages import parser_for, spec_for_path
from midhra.scanner import Scanner, scan_source

MIN_TOKENS = 50

_DECISIONS = frozenset(
    {
        "if_statement", "elif_clause", "if_expression", "if_let_expression", "else_if_clause",
        "for_statement", "for_in_statement", "for_expression", "enhanced_for_statement",
        "foreach_statement", "while_statement", "while_expression", "do_statement",
        "loop_expression", "case_clause", "switch_case", "match_arm", "when_entry",
        "except_clause", "catch_clause", "rescue", "conditional_expression", "ternary_expression",
        "boolean_operator", "list_comprehension", "generator_expression", "guard",
    }
)
_LOGICAL_OPERATORS = frozenset({"&&", "||", "and", "or", "??"})


@dataclass
class CodeMetrics:
    files: int = 0
    functions: int = 0
    code_lines: int = 0
    function_lines: int = 0
    complexity_total: int = 0
    duplicated_lines: int = 0
    duplicate_blocks: int = 0
    exact_duplicate_functions: int = 0
    """Functions that have at least one textually identical twin."""

    @property
    def duplication_pct(self) -> float:
        return 100.0 * self.duplicated_lines / self.code_lines if self.code_lines else 0.0

    @property
    def avg_function_lines(self) -> float:
        return self.function_lines / self.functions if self.functions else 0.0

    @property
    def avg_complexity(self) -> float:
        return self.complexity_total / self.functions if self.functions else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            duplication_pct=round(self.duplication_pct, 2),
            avg_function_lines=round(self.avg_function_lines, 2),
            avg_complexity=round(self.avg_complexity, 2),
        )
        return d


def _leaves(node: Node):
    stack = [node]
    while stack:
        n = stack.pop()
        if n.child_count == 0:
            yield n
        else:
            stack.extend(reversed(n.children))


def _complexity(node: Node) -> int:
    score = 1
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type in _DECISIONS:
            score += 1
        elif n.type == "binary_expression":
            op = n.child_by_field_name("operator")
            if op is not None and op.type in _LOGICAL_OPERATORS:
                score += 1
        stack.extend(n.children)
    return score


def measure(root: str | Path, *, exclude: tuple[str, ...] = (), use_gitignore: bool = True,
            min_tokens: int = MIN_TOKENS) -> CodeMetrics:
    """Measure every supported source file under ``root``."""
    root = Path(root)
    scanner = Scanner(root, exclude=exclude, use_gitignore=use_gitignore)
    m = CodeMetrics()
    body_hashes: Counter[str] = Counter()
    vocab: dict[bytes, int] = {}
    # per file: (token ids, token lines)
    streams: list[tuple[list[int], list[int]]] = []

    for rel in scanner.iter_files():
        spec = spec_for_path(rel)
        assert spec is not None
        try:
            source = (root / rel).read_bytes()
        except OSError:
            continue
        tree = parser_for(spec).parse(source)
        m.files += 1
        lines: set[int] = set()
        ids: list[int] = []
        token_lines: list[int] = []
        for leaf in _leaves(tree.root_node):
            if "comment" in leaf.type:
                continue
            text = source[leaf.start_byte : leaf.end_byte]
            if not text.strip():
                continue
            lines.update(range(leaf.start_point[0], leaf.end_point[0] + 1))
            ids.append(vocab.setdefault(text, len(vocab)))
            token_lines.append(leaf.start_point[0])
        m.code_lines += len(lines)
        streams.append((ids, token_lines))

        scan = scan_source(source, spec, rel)
        for f in scan.functions:
            m.functions += 1
            m.function_lines += f.end_line - f.start_line + 1
            if not f.extra.get("trivial"):
                body_hashes[f.body_hash] += 1
        # complexity per function node, found again by range
        wanted = {(f.start_byte, f.end_byte) for f in scan.functions}
        stack = [tree.root_node]
        while stack:
            n = stack.pop()
            if (n.start_byte, n.end_byte) in wanted:
                m.complexity_total += _complexity(n)
                wanted.discard((n.start_byte, n.end_byte))
            stack.extend(n.children)
        m.complexity_total += len(wanted)  # nodes not found again count as 1

    m.exact_duplicate_functions = sum(n for n in body_hashes.values() if n > 1)
    m.duplicated_lines, m.duplicate_blocks = _duplication(streams, min_tokens)
    return m


def _duplication(streams: list[tuple[list[int], list[int]]], k: int) -> tuple[int, int]:
    """Lines covered by token windows of length k that occur at least twice."""
    mod = (1 << 61) - 1
    base = 1_000_003
    top = pow(base, k - 1, mod)
    counts: Counter[int] = Counter()
    hashes: list[list[int]] = []
    for ids, _ in streams:
        hs: list[int] = []
        if len(ids) >= k:
            h = 0
            for t in ids[:k]:
                h = (h * base + t + 1) % mod
            hs.append(h)
            for i in range(k, len(ids)):
                h = ((h - (ids[i - k] + 1) * top) * base + ids[i] + 1) % mod
                hs.append(h)
        hashes.append(hs)
        counts.update(hs)
    duplicated = 0
    blocks = sum(1 for c in counts.values() if c > 1)
    for (ids, token_lines), hs in zip(streams, hashes):
        covered = [False] * len(ids)
        run_end = -1
        for i, h in enumerate(hs):
            if counts[h] > 1:
                for j in range(max(i, run_end), i + k):
                    covered[j] = True
                run_end = i + k
        duplicated += len({token_lines[i] for i, c in enumerate(covered) if c})
    return duplicated, blocks


def snapshot(root: str | Path, ref: str) -> tempfile.TemporaryDirectory:
    """Extract the tree at git ``ref`` into a temporary folder."""
    data = subprocess.run(
        ["git", "archive", "--format=tar", ref], cwd=root, capture_output=True, check=True
    ).stdout
    tmp = tempfile.TemporaryDirectory(prefix="midhra-base-")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        try:
            tar.extractall(tmp.name, filter="data")
        except TypeError:  # Python without extraction filters
            tar.extractall(tmp.name)  # noqa: S202 - our own repo's archive
    return tmp
