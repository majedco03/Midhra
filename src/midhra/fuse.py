"""Step 5: the rewrite tool. Merges two functions without the LLM writing call sites.

Given a judgment (keep one function, remove the other, optionally replace the
kept one with a fused version), :func:`plan_merge` computes byte-level edits:

1. delete the removed function;
2. replace the kept function with the fused code, if there is any;
3. rename every reference to the removed function to the kept one;
4. in Python, repoint ``from x import removed`` imports at the kept function's module.

:func:`merge` applies the plan, checks the edited files still parse, runs the
project's tests, and restores every file if anything fails.

What can be rewritten safely is decided up front, and anything else is
refused with a reason rather than guessed at:

- references are found by name with tree-sitter, so the removed function's
  name must be unique among the functions of its language group;
- the kept function must be reachable wherever the removed one was: same
  file, same class, same Go package, or (Python) any module, with imports
  rewritten. Cross-module merges in other languages are refused for now.
"""

from __future__ import annotations

import hashlib
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from tree_sitter import Node

from midhra.languages import language_group, parser_for, spec_for_path
from midhra.models import FunctionRecord
from midhra.store import FunctionStore

_IDENTIFIER_TYPES = frozenset(
    {"identifier", "field_identifier", "property_identifier", "simple_identifier", "name"}
)
# Renaming these would also rename an object key or struct field.
_SHORTHAND_TYPES = frozenset(
    {
        "shorthand_property_identifier",
        "shorthand_property_identifier_pattern",
        "shorthand_field_identifier",
    }
)
_GROUP_LANGUAGES = {
    "js": {"javascript", "typescript", "tsx"},
    "c": {"c", "cpp"},
}


class MergeRefused(Exception):
    """The merge cannot be done safely; the message says why."""


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    text: bytes


@dataclass
class MergePlan:
    keep: FunctionRecord
    remove: FunctionRecord
    edits: dict[str, list[Edit]] = field(default_factory=dict)
    references: int = 0
    """How many references to the removed function were renamed or re-imported."""

    def add(self, path: str, edit: Edit) -> None:
        self.edits.setdefault(path, []).append(edit)


@dataclass
class MergeOutcome:
    merged: bool
    outcome: str
    """``merged``, ``refused``, ``stale``, ``syntax-error`` or ``tests-failed``."""
    detail: str = ""
    files: list[str] = field(default_factory=list)


# -- planning ---------------------------------------------------------------


def merge_blocker(store: FunctionStore, keep: FunctionRecord, remove: FunctionRecord) -> str | None:
    """Why :func:`plan_merge` would refuse this merge, judging from the store alone.

    Cheap (no file reads), so candidate pairs that could never be rewritten
    are dropped before anyone pays for a model call. ``None`` means it may work.
    """
    group = language_group(remove.language)
    if group != language_group(keep.language):
        return "the functions are in languages that cannot call each other"
    if (keep.parent is None) != (remove.parent is None) or keep.kind != remove.kind:
        return f"cannot merge a {remove.kind} into a {keep.kind}"
    languages = _GROUP_LANGUAGES.get(group, {remove.language})
    for lang in languages:
        for f in store.find(name=remove.name, language=lang):
            if f.name == remove.name and f.id not in (remove.id, keep.id):
                return f"other functions are also named {remove.name!r}"
    if keep.parent is not None:
        # Methods (and nested functions) are only reachable inside their own scope.
        if keep.parent == remove.parent:
            return None
        return f"{keep.qualified_name} and {remove.qualified_name} belong to different scopes"
    if keep.path == remove.path:
        return None
    if group == "go" and PurePosixPath(keep.path).parent == PurePosixPath(remove.path).parent:
        return None
    if group == "python" and keep.parent is None:
        return None
    return f"{keep.qualified_name} is not visible from where {remove.qualified_name} is used"


def pair_blocker(store: FunctionStore, a: FunctionRecord, b: FunctionRecord) -> str | None:
    """None if at least one merge direction may work, else the reason neither can."""
    first = merge_blocker(store, a, b)
    if first is None or merge_blocker(store, b, a) is None:
        return None
    return first



def plan_merge(
    root: str | Path,
    store: FunctionStore,
    keep: FunctionRecord,
    remove: FunctionRecord,
    fused_code: str | None = None,
) -> MergePlan:
    """Compute the edits for a merge. Raises :class:`MergeRefused` when unsafe."""
    root = Path(root)
    group = language_group(remove.language)
    if group != language_group(keep.language):
        raise MergeRefused("the functions are in languages that cannot call each other")
    languages = _GROUP_LANGUAGES.get(group, {remove.language})
    if (keep.parent is None) != (remove.parent is None) or keep.kind != remove.kind:
        raise MergeRefused(f"cannot merge a {remove.kind} into a {keep.kind}")

    known = store.file_hashes()
    sources: dict[str, bytes] = {}
    for path in store.files(languages):
        data = (root / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != known.get(path):
            if path in (keep.path, remove.path):
                raise MergeRefused(f"{path} changed since the last scan")
            continue  # an unrelated file changed; it is rescanned later anyway
        sources[path] = data
    for fn in (keep, remove):
        if sources[fn.path][fn.start_byte : fn.end_byte].decode("utf-8", "replace") != fn.code:
            raise MergeRefused(f"{fn.qualified_name} is not where the store says it is")

    rename = keep.name != remove.name
    namesakes = [
        f
        for lang in languages
        for f in store.find(name=remove.name, language=lang)
        if f.name == remove.name and f.id != remove.id and not (f.id == keep.id)
    ]
    if namesakes:
        raise MergeRefused(
            f"{len(namesakes)} other function(s) are also named {remove.name!r}, so references "
            "to it cannot be told apart"
        )

    cross_module = False
    if keep.parent is not None:
        # Same class (a C++ method defined out of line, a C# partial class...) or
        # same enclosing function; methods of two different classes never merge.
        if keep.parent != remove.parent:
            raise MergeRefused(
                f"{keep.qualified_name} and {remove.qualified_name} belong to different scopes"
            )
    elif keep.path == remove.path:
        pass
    elif group == "go" and PurePosixPath(keep.path).parent == PurePosixPath(remove.path).parent:
        pass  # same package
    elif group == "python" and keep.parent is None:
        cross_module = True
    else:
        raise MergeRefused(
            f"{keep.qualified_name} is not visible from where {remove.qualified_name} is used "
            f"(cross-module merges in {remove.language} are not supported yet)"
        )

    plan = MergePlan(keep, remove)
    reserved: dict[str, list[tuple[int, int]]] = {}

    # 1. delete the removed function
    src = sources[remove.path]
    start, end = _whole_lines(src, remove.start_byte, remove.end_byte)
    plan.add(remove.path, Edit(start, end, b""))
    reserved.setdefault(remove.path, []).append((start, end))

    # 2. replace the kept function with the fused version
    if fused_code is not None:
        ksrc = sources[keep.path]
        line_start = ksrc.rfind(b"\n", 0, keep.start_byte) + 1
        indent = ksrc[line_start : keep.start_byte].decode()
        if indent.strip():
            indent = ""
        plan.add(keep.path, Edit(keep.start_byte, keep.end_byte, _reindent(fused_code, indent)))
        reserved.setdefault(keep.path, []).append((keep.start_byte, keep.end_byte))

    # 3 and 4. references
    old, new = remove.name.encode(), keep.name.encode()
    for path, data in sources.items():
        if old not in data:
            continue
        spec = spec_for_path(path)
        assert spec is not None
        tree = parser_for(spec).parse(data)
        blocked = reserved.get(path, [])
        imports: list[Node] = []
        local_uses = 0
        for node in _walk(tree.root_node):
            if any(s <= node.start_byte < e for s, e in blocked):
                continue
            if node.type == "import_from_statement" and cross_module:
                imports.append(node)
                continue
            if data[node.start_byte : node.end_byte] != old:
                continue
            if node.type in _SHORTHAND_TYPES:
                raise MergeRefused(f"{path}:{node.start_point[0] + 1} uses {remove.name} as a "
                                   "shorthand object key, which a rename would change")
            if node.type not in _IDENTIFIER_TYPES:
                continue
            if _inside(node, "import_from_statement") and cross_module:
                continue
            if cross_module and _is_attribute_name(node):
                raise MergeRefused(f"{path}:{node.start_point[0] + 1} reaches {remove.name} "
                                   "through a module attribute; only from-imports are rewritten")
            if cross_module and path == remove.path:
                local_uses += 1
            if rename:
                plan.add(path, Edit(node.start_byte, node.end_byte, new))
                plan.references += 1
        if cross_module and path == remove.path and local_uses:
            # The removed function was used in its own module: import the keeper there.
            plan.add(path, _python_add_import(data, tree.root_node, path, keep))
        for stmt in imports:
            edit = _python_import_edit(data, stmt, path, keep, remove)
            if edit is not None:
                plan.add(path, edit)
                plan.references += 1

    for path, edits in plan.edits.items():
        edits.sort(key=lambda e: (e.start, e.end))
        for a, b in zip(edits, edits[1:]):
            if a.end > b.start:
                raise MergeRefused(f"overlapping edits in {path}")
    return plan


def _walk(root: Node):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def _inside(node: Node, type_: str) -> bool:
    p = node.parent
    while p is not None:
        if p.type == type_:
            return True
        p = p.parent
    return False


def _is_attribute_name(node: Node) -> bool:
    p = node.parent
    return p is not None and p.type == "attribute" and p.child_by_field_name("attribute") == node


def _whole_lines(src: bytes, start: int, end: int) -> tuple[int, int]:
    """Widen [start, end) to whole lines when nothing else shares them, and
    swallow the blank lines after it if a blank line already precedes it."""
    line_start = src.rfind(b"\n", 0, start) + 1
    if src[line_start:start].strip():
        return start, end
    nl = src.find(b"\n", end)
    line_end = len(src) if nl == -1 else nl + 1
    if src[end:line_end].strip():
        return start, end
    before = src[:line_start]
    if before.endswith(b"\n\n") or line_start == 0:
        while True:
            nl = src.find(b"\n", line_end)
            if nl == -1 or src[line_end:nl].strip():
                break
            line_end = nl + 1
    return line_start, line_end


def _reindent(code: str, indent: str) -> bytes:
    lines = textwrap.dedent(code.strip("\n")).splitlines()
    out = [lines[0]] + [(indent + line) if line.strip() else "" for line in lines[1:]]
    return "\n".join(out).encode()


def _module_parts(path: str) -> list[str]:
    p = PurePosixPath(path)
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return parts


def _python_import_edit(
    data: bytes, stmt: Node, path: str, keep: FunctionRecord, remove: FunctionRecord
) -> Edit | None:
    """Repoint ``from m import removed [as x]`` at the kept function."""
    module = stmt.child_by_field_name("module_name")
    names = stmt.children_by_field_name("name")
    target = None
    for n in names:
        name_node = n.child_by_field_name("name") if n.type == "aliased_import" else n
        if name_node is not None and data[name_node.start_byte : name_node.end_byte] == remove.name.encode():
            target = n
    if module is None or target is None:
        return None
    text = lambda n: data[n.start_byte : n.end_byte].decode()  # noqa: E731
    others = [text(n) for n in names if n != target]
    alias = target.child_by_field_name("alias") if target.type == "aliased_import" else None
    new_name = keep.name + (f" as {text(alias)}" if alias is not None else "")

    if path == keep.path:
        new_import = ""  # the kept function lives here already
    else:
        new_module = _new_module(text(module), path, keep.path, remove.path)
        new_import = f"from {new_module} import {new_name}"

    if others:
        rest = f"from {text(module)} import {', '.join(others)}"
        line_start = data.rfind(b"\n", 0, stmt.start_byte) + 1
        indent = data[line_start : stmt.start_byte].decode()
        replacement = rest + (f"\n{indent}{new_import}" if new_import else "")
        return Edit(stmt.start_byte, stmt.end_byte, replacement.encode())
    if new_import:
        return Edit(stmt.start_byte, stmt.end_byte, new_import.encode())
    start, end = _whole_lines(data, stmt.start_byte, stmt.end_byte)
    return Edit(start, end, b"")


def _python_add_import(data: bytes, module: Node, path: str, keep: FunctionRecord) -> Edit:
    """Insert ``from <keeper's module> import <keeper>`` after the file's imports."""
    here, there = PurePosixPath(path).parent, PurePosixPath(keep.path)
    if here == there.parent and (here.as_posix() not in ("", ".")):
        source = "." + there.stem  # sibling module in the same package
    else:
        parts = _module_parts(keep.path)
        source = ".".join(parts[1:] if parts and parts[0] == "src" else parts)
    line = f"from {source} import {keep.name}\n".encode()

    pos = 0
    for child in module.children:
        if child.type in ("import_statement", "import_from_statement", "future_import_statement"):
            pos = child.end_byte
        elif pos == 0 and child.type == "expression_statement" and child.named_children and \
                child.named_children[0].type == "string":
            pos = child.end_byte  # module docstring
        elif child.type != "comment":
            break
    if pos == 0:
        return Edit(0, 0, line + b"\n")
    nl = data.find(b"\n", pos)
    pos = len(data) if nl == -1 else nl + 1
    return Edit(pos, pos, line)


def _new_module(old_text: str, importer: str, keep_path: str, remove_path: str) -> str:
    keep_parts = _module_parts(keep_path)
    if old_text.startswith("."):
        here = list(PurePosixPath(importer).parent.parts)
        common = 0
        while common < min(len(here), len(keep_parts) - 1) and here[common] == keep_parts[common]:
            common += 1
        dots = 1 + len(here) - common
        return "." * dots + ".".join(keep_parts[common:])
    # Absolute import: the import root is whatever prefix of the removed
    # function's path the old import left out (e.g. "src/").
    old_parts = old_text.split(".")
    remove_parts = _module_parts(remove_path)
    drop = len(remove_parts) - len(old_parts)
    if drop >= 0 and remove_parts[drop:] == old_parts and keep_parts[:drop] == remove_parts[:drop]:
        return ".".join(keep_parts[drop:])
    return ".".join(keep_parts)


# -- applying ---------------------------------------------------------------


def apply_plan(root: str | Path, plan: MergePlan) -> dict[str, bytes]:
    """Write the edits. Returns the original contents, for :func:`restore`."""
    root = Path(root)
    backups: dict[str, bytes] = {}
    for path, edits in plan.edits.items():
        data = (root / path).read_bytes()
        backups[path] = data
        for e in sorted(edits, key=lambda e: (e.start, e.end), reverse=True):
            data = data[: e.start] + e.text + data[e.end :]
        (root / path).write_bytes(data)
    return backups


def preview(root: str | Path, plan: MergePlan) -> list[tuple[str, str, str]]:
    """(path, before, after) for every file the plan changes, without writing."""
    out = []
    for path, edits in sorted(plan.edits.items()):
        before = (Path(root) / path).read_bytes()
        after = before
        for e in sorted(edits, key=lambda e: (e.start, e.end), reverse=True):
            after = after[: e.start] + e.text + after[e.end :]
        out.append((path, before.decode("utf-8", "replace"), after.decode("utf-8", "replace")))
    return out


def restore(root: str | Path, backups: dict[str, bytes]) -> None:
    for path, data in backups.items():
        (Path(root) / path).write_bytes(data)


def run_tests(root: str | Path, command: str, timeout: float = 1800) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"tests timed out after {timeout:.0f}s"
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]


def merge(
    root: str | Path,
    store: FunctionStore,
    keep: FunctionRecord,
    remove: FunctionRecord,
    fused_code: str | None = None,
    *,
    test_command: str | None = None,
) -> MergeOutcome:
    """Plan, apply, verify. Leaves the code base unchanged unless everything passes."""
    try:
        plan = plan_merge(root, store, keep, remove, fused_code)
    except MergeRefused as exc:
        return MergeOutcome(False, "refused", str(exc))
    except (OSError, KeyError) as exc:
        return MergeOutcome(False, "stale", f"{type(exc).__name__}: {exc}")

    backups = apply_plan(root, plan)
    files = sorted(backups)
    for path in files:
        spec = spec_for_path(path)
        assert spec is not None
        before = parser_for(spec).parse(backups[path]).root_node.has_error
        after = parser_for(spec).parse((Path(root) / path).read_bytes())
        if after.root_node.has_error and not before:
            restore(root, backups)
            return MergeOutcome(False, "syntax-error", f"the merge left {path} unparsable", files)

    if test_command:
        ok, output = run_tests(root, test_command)
        if not ok:
            restore(root, backups)
            return MergeOutcome(False, "tests-failed", output, files)
    return MergeOutcome(
        True, "merged", f"{plan.references} reference(s) updated in {len(files)} file(s)", files
    )
