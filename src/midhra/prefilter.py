"""A free structural check that drops clearly different pairs before judging.

Embeddings pair functions by what their descriptions say, so two functions
that *do* similar things but are written differently land together. On Django,
98% of judged pairs came back "different". Duplicates a merge can remove are
written alike, so comparing the code token by token (with identifiers and
literals abstracted, comments and the functions' own names ignored) separates
them for free. Pairs below the cut-off are recorded as skipped, never sent to
the model.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from midhra.models import FunctionRecord

DEFAULT_CUTOFF = 0.5
"""Shape similarity below which a pair is not judged. 0 turns the filter off."""

_TOKEN = re.compile(
    r"#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/"  # comments
    r'|"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\''  # docstrings
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`[^`]*`'  # strings
    r"|\d[\w.]*"  # numbers
    r"|[A-Za-z_$][\w$]*"  # words
    r"|\S"  # punctuation and operators, one char at a time
)
_KEYWORDS = frozenset(
    """and as assert async await break case catch class const continue def default
    defer del do elif else enum except export extends false final finally fn for
    func function go if impl import in interface is lambda let match mut new nil
    none not null or pass private protected public raise return self static struct
    super switch this throw throws true try type val var void while with yield
    None True False""".split()
)
_MAX_TOKENS = 1500


def tokens(fn: FunctionRecord, *, abstract: bool) -> list[str]:
    """The function's code as tokens, without comments or docstrings.

    The function's own name becomes ``NAME``. With ``abstract``, variable
    names are numbered in order of first use (``v0``, ``v1``...), strings
    become ``STR`` and numbers ``NUM``, so a copy with renamed variables
    matches exactly while unrelated code doesn't. Attribute names (after a
    dot), keywords and operators stay as written.
    """
    out: list[str] = []
    names: dict[str, str] = {}
    for tok in _TOKEN.findall(fn.code):
        if tok[:3] in ('"""', "'''") or tok[0] == "#" or tok[:2] in ("//", "/*"):
            continue
        if tok == fn.name:
            out.append("NAME")
        elif not abstract or tok in _KEYWORDS:
            out.append(tok)
        elif tok[0] in "\"'`":
            out.append("STR")
        elif tok[0].isdigit():
            out.append("NUM")
        elif (tok[0].isalpha() or tok[0] in "_$") and not (out and out[-1] in (".", "->")):
            out.append(names.setdefault(tok, f"v{len(names)}"))
        else:
            out.append(tok)
    return out[:_MAX_TOKENS]


def _ratio(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 1.0
    sm = SequenceMatcher(None, a, b, autojunk=False)
    # Cheap upper bounds first: most pairs are dropped without the full diff.
    if sm.real_quick_ratio() < 0.2 or sm.quick_ratio() < 0.2:
        return sm.quick_ratio()
    return sm.ratio()


def shape_similarity(a: FunctionRecord, b: FunctionRecord) -> float:
    """How alike two functions are written, from 0 to 1.

    The higher of the exact-token and the abstracted-token similarity, so both
    copy-pasted code and the same logic with renamed variables score high.
    """
    if a.body_hash and a.body_hash == b.body_hash:
        return 1.0
    exact = _ratio(tokens(a, abstract=False), tokens(b, abstract=False))
    if exact >= 0.9:
        return exact
    return max(exact, _ratio(tokens(a, abstract=True), tokens(b, abstract=True)))


def prefilter_reason(a: FunctionRecord, b: FunctionRecord, cutoff: float) -> str | None:
    """Why the pair isn't worth judging, or None to judge it."""
    if cutoff <= 0:
        return None
    score = shape_similarity(a, b)
    if score >= cutoff:
        return None
    return f"code too different to merge (shape similarity {score:.2f} < {cutoff:.2f})"
