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
import re
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from tree_sitter import Node

from midhra.config import test_env
from midhra.languages import language_group, parser_for, spec_for_path
from midhra.models import FunctionRecord
from midhra.store import FunctionStore

_IDENTIFIER_TYPES = frozenset(
    {"identifier", "field_identifier", "property_identifier", "simple_identifier", "name"}
)
# The text inside a string literal, per grammar. A string that is exactly a
# function's name is usually a lookup by name: getattr(obj, "name"), a feature
# flag check, a URL or signal registry.
_STRING_TEXT_TYPES = frozenset({
    "string_content", "string_fragment", "string_literal_content",
    "interpreted_string_literal_content", "raw_string_literal_content",
})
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
    helper: str | None = None
    alias: str | None = None
    """The removed name, kept as an alias of the kept function (Python, same file)."""
    mode: str = "replace"
    """``replace`` (delete one, redirect callers) or ``shared-body`` (both stay as
    wrappers around one helper)."""

    def add(self, path: str, edit: Edit) -> None:
        self.edits.setdefault(path, []).append(edit)


@dataclass
class MergeOutcome:
    merged: bool
    outcome: str
    """``merged``, ``refused``, ``stale``, ``syntax-error`` or ``tests-failed``."""
    detail: str = ""
    files: list[str] = field(default_factory=list)
    backups: dict[str, bytes] = field(default_factory=dict, repr=False)
    """Original contents of the changed files, for :func:`restore`."""
    touched: list[str] = field(default_factory=list)
    """Ids of the functions the merge edited (before it), to pick the tests that cover them."""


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
    if _coincidental(keep, remove):
        return (f"{keep.name} and {remove.name} are different public names whose one-line "
                "bodies only agree today; merged, a change to one would change both")
    if is_shared_body(keep, remove):
        # Both methods stay; no call site changes, so names don't matter.
        return _shared_body_too_small(keep, remove)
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


def is_shared_body(keep: FunctionRecord, remove: FunctionRecord) -> bool:
    """Methods of two different classes: merged by sharing one body, not by deleting.

    Callers reach a method through an object of its own class, so neither
    method can go. Instead the body moves into one module-level helper and
    both methods become one-line wrappers around it. No call site changes.
    """
    return (
        keep.language == remove.language == "python"
        and keep.kind == remove.kind == "method"
        # A Python class lives in one file: two classes with the same name in
        # different modules (one DatabaseOperations per database backend) are
        # different classes.
        and (keep.parent != remove.parent or keep.path != remove.path)
    )


def _coincidental(keep: FunctionRecord, remove: FunctionRecord) -> bool:
    """Two public, differently named one-line methods that take no arguments,
    such as two feature flags that both ``return True`` or two getters that
    read the same attribute today.

    The names say they mean different things; tying them together would make a
    later change to one silently change the other.
    """
    return (
        keep.name != remove.name
        and _takes_nothing(keep)
        and _takes_nothing(remove)
        and not keep.name.startswith("_")
        and not remove.name.startswith("_")
        and _body_lines(keep) <= 1
        and _body_lines(remove) <= 1
    )


_NO_PARAMS = re.compile(r"\(\s*(?:(?:self|cls|this)\s*(?::[^,)]*)?)?\s*,?\s*\)")


def _takes_nothing(fn: FunctionRecord) -> bool:
    """A property, flag or getter: no parameters besides self/cls."""
    sig = " ".join(l for l in (fn.signature or "").splitlines()
                   if not l.lstrip().startswith("@"))
    return fn.kind == "method" and bool(_NO_PARAMS.search(sig))


def _body_lines(fn: FunctionRecord) -> int:
    """Non-blank lines of a function after its decorators and signature."""
    lines = [l for l in fn.code.splitlines() if l.strip()]
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    sig = [l for l in (fn.signature or "").splitlines() if l.strip()]
    header = max(1, sum(1 for l in sig if not l.lstrip().startswith("@")))
    return max(0, len(lines) - header)


def _shared_body_too_small(keep: FunctionRecord, remove: FunctionRecord) -> str | None:
    """Why sharing these bodies would not make the code smaller, or None.

    Sharing turns two bodies into one helper (its body plus a def line) and two
    one-line wrapper bodies, plus a call-time import when the classes live in
    different modules. Below about four lines a body costs more to share than
    to keep.
    """
    saved = _body_lines(keep) + _body_lines(remove) - (_body_lines(keep) + 1) - 2
    if keep.path != remove.path:
        saved -= 1
    if saved < 1:
        return (f"the bodies are too short to share: a helper and two wrappers would not "
                f"make the code smaller ({saved:+d} lines)")
    return None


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

    if is_shared_body(keep, remove):
        return _plan_shared_body(store, sources, keep, remove, fused_code)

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

    # 2b. keep the removed name as an alias of the kept one. Code can reach a
    # function by a name built at run time (getattr(self, f"completions_{cmd}"),
    # registries, plugin hooks) where no rewrite can see it; the alias keeps
    # those lookups working while the duplicate body is still gone.
    if group == "python" and keep.name != remove.name and keep.path == remove.path:
        ksrc = sources[keep.path]
        nl = ksrc.find(b"\n", keep.end_byte)
        kend = len(ksrc) if nl == -1 else nl + 1
        line_start = ksrc.rfind(b"\n", 0, keep.start_byte) + 1
        indent = ksrc[line_start : keep.start_byte].decode()
        if indent.strip():
            indent = ""
        alias = f"\n{indent}{remove.name} = {keep.name}\n".encode()
        if nl == -1:
            alias = b"\n" + alias
        plan.add(keep.path, Edit(kend, kend, alias))
        plan.alias = remove.name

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
            if rename and node.type in _STRING_TEXT_TYPES:
                raise MergeRefused(f"{path}:{node.start_point[0] + 1} names {remove.name} in a "
                                   "string (looked up by name, e.g. getattr), which a rename "
                                   "cannot follow")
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


# -- sharing one body between methods of different classes (Python) ----------

_PARAM_SPLATS = {"list_splat_pattern": "*", "dictionary_splat_pattern": "**"}


def _function_node(tree_root: Node, start: int) -> Node:
    """The function_definition a record points at (its range may include decorators)."""
    for node in _walk(tree_root):
        if node.start_byte == start and node.type in ("function_definition", "decorated_definition"):
            if node.type == "decorated_definition":
                return node.child_by_field_name("definition")
            return node
    raise MergeRefused("could not find the method in its file")


def _param_shape(params: Node, data: bytes) -> list[tuple[str, str]]:
    """[(kind, name)] where kind is positional, keyword, *, ** or a separator."""
    shape: list[tuple[str, str]] = []
    keyword_only = False
    for p in params.named_children:
        t = p.type
        if t == "keyword_separator":
            keyword_only = True
            shape.append(("sep", "*"))
            continue
        if t == "positional_separator":
            shape.append(("sep", "/"))
            continue
        if t in _PARAM_SPLATS:
            name = p.named_children[0] if p.named_children else None
            shape.append((_PARAM_SPLATS[t], data[name.start_byte : name.end_byte].decode()))
            if t == "list_splat_pattern":
                keyword_only = True
            continue
        name_node = p if t == "identifier" else (
            p.child_by_field_name("name") or (p.named_children[0] if p.named_children else None)
        )
        if name_node is None or name_node.type != "identifier":
            raise MergeRefused(f"unsupported parameter {data[p.start_byte:p.end_byte].decode()!r}")
        shape.append(("keyword" if keyword_only else "positional",
                      data[name_node.start_byte : name_node.end_byte].decode()))
    return shape


_ZERO_ARG_SUPER = r"\bsuper\(\s*\)|\b__class__\b"


def _forward(shape: list[tuple[str, str]]) -> str:
    args = []
    for kind, name in shape:
        if kind == "positional":
            args.append(name)
        elif kind == "keyword":
            args.append(f"{name}={name}")
        elif kind in ("*", "**"):
            args.append(f"{kind}{name}")
    return ", ".join(args)


def _shared_name(store: FunctionStore, keep: FunctionRecord) -> str:
    taken = {f.name for f in store.find(path=keep.path)}
    base = f"_shared_{keep.name.strip('_') or 'method'}"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    return name


def _plan_shared_body(
    store: FunctionStore,
    sources: dict[str, bytes],
    keep: FunctionRecord,
    remove: FunctionRecord,
    fused_code: str | None,
) -> MergePlan:
    from midhra.languages import spec_by_name

    parser = parser_for(spec_by_name("python"))
    kdata, rdata = sources[keep.path], sources[remove.path]
    ktree = parser.parse(kdata)
    rtree = ktree if remove.path == keep.path else parser.parse(rdata)
    kfn = _function_node(ktree.root_node, keep.start_byte)
    rfn = _function_node(rtree.root_node, remove.start_byte)

    kshape = _param_shape(kfn.child_by_field_name("parameters"), kdata)
    rshape = _param_shape(rfn.child_by_field_name("parameters"), rdata)
    if [k for k, _ in kshape] != [k for k, _ in rshape]:
        raise MergeRefused("the two methods take differently shaped parameters")
    if [n for k, n in kshape if k == "keyword"] != [n for k, n in rshape if k == "keyword"]:
        raise MergeRefused("the two methods take different keyword-only parameters")

    body_src = kdata[kfn.start_byte : kfn.end_byte].decode()
    # Zero-argument super() and __class__ only work inside a class body. The
    # helper gets the class as a parameter named __class__ instead (an ordinary
    # name outside a class), each wrapper passes its own, and super() becomes
    # super(__class__, self): the same lookup, made explicit.
    needs_class = False
    for data, fn in ((kdata, kfn), (rdata, rfn)):
        text = data[fn.start_byte : fn.end_byte].decode()
        if re.search(_ZERO_ARG_SUPER, text):
            needs_class = True
        if re.search(r"\.__[A-Za-z0-9]\w*(?<!__)\b", text):
            raise MergeRefused("the method uses name-mangled __private attributes")

    too_small = _shared_body_too_small(keep, remove)
    if too_small:
        raise MergeRefused(too_small)
    first = next((n for k, n in kshape if k == "positional"), None)
    if needs_class and first is None:
        raise MergeRefused("the method uses super() or __class__ but takes no self or cls")

    helper = _shared_name(store, keep)
    is_async = any(c.type == "async" for c in kfn.children)
    source = fused_code if fused_code is not None else body_src
    name_re = re.compile(rf"^(\s*(?:async\s+)?def\s+){re.escape(keep.name)}\b")
    if fused_code is None:
        # The first line was cut at the def keyword: restore its indentation so
        # dedent sees the block as written.
        def_line = kdata.rfind(b"\n", 0, kfn.start_byte) + 1
        source = kdata[def_line : kfn.start_byte].decode() + source
    lines = textwrap.dedent(source).strip("\n").splitlines()
    # Drop decorators of the original (they stay on the wrappers).
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    if not lines or not name_re.match(lines[0]):
        raise MergeRefused("could not turn the method into a helper function")
    lines[0] = name_re.sub(rf"\g<1>{helper}", lines[0], count=1)
    if needs_class:
        lines[0] = re.sub(rf"({re.escape(helper)}\s*\(\s*)", r"\g<1>__class__, ", lines[0], count=1)
        lines = [re.sub(r"\bsuper\(\s*\)", f"super(__class__, {first})", line) for line in lines]
    helper_code = "\n".join(lines) + "\n"

    plan = MergePlan(keep, remove)

    def wrapper(data: bytes, fn: Node, shape, local_import: str = "") -> bytes:
        return _wrapper(data, fn, shape, helper, is_async, needs_class, local_import)

    plan.add(keep.path, Edit(kfn.start_byte, kfn.end_byte, wrapper(kdata, kfn, kshape)))
    local_import = ""
    if remove.path != keep.path:
        local_import = f"from {_import_source(remove.path, keep.path)} import {helper}"
    plan.add(remove.path, Edit(rfn.start_byte, rfn.end_byte,
                               wrapper(rdata, rfn, rshape, local_import)))

    # The helper goes right after the top-level statement that holds the kept method.
    top = kfn
    while top.parent is not None and top.parent.type != "module":
        top = top.parent
    nl = kdata.find(b"\n", top.end_byte)
    at = len(kdata) if nl == -1 else nl + 1
    plan.add(keep.path, Edit(at, at, ("\n\n" + helper_code).encode()))
    plan.references = 2
    plan.mode = "shared-body"
    plan.helper = helper
    return plan


def _wrapper(data: bytes, fn: Node, shape, helper: str, is_async: bool, needs_class: bool,
             local_import: str = "") -> bytes:
    """The method ``fn`` rewritten as a one-line call to the shared ``helper``."""
    body = fn.child_by_field_name("body")
    colon = next(c for c in fn.children if c.type == ":")
    header = data[fn.start_byte : colon.end_byte].decode()
    line_start = data.rfind(b"\n", 0, body.start_byte) + 1
    indent = re.match(r"[ \t]*", data[line_start:].decode()).group(0)
    if body.start_point[0] == fn.start_point[0]:  # one-line def
        def_line_start = data.rfind(b"\n", 0, fn.start_byte) + 1
        indent = data[def_line_start : fn.start_byte].decode() + "    "
    args = _forward(shape)
    if needs_class:
        args = "__class__, " + args
    call = f"{helper}({args})"
    # A cross-module helper is imported inside the wrapper, at call time:
    # a top-level import could close an import cycle between the modules.
    lead = f"\n{indent}{local_import}" if local_import else ""
    return f"{header}{lead}\n{indent}return {'await ' if is_async else ''}{call}".encode()


_CALLS_HELPER = re.compile(r"return (?:await )?(_shared_\w+)\(")


def shared_helper_of(store: FunctionStore, wrapper: FunctionRecord) -> FunctionRecord | None:
    """The ``_shared_…`` helper a wrapper Midhra wrote delegates to, if it is one."""
    m = _CALLS_HELPER.search(wrapper.code)
    if not m or wrapper.extra.get("trivial") is not True:
        return None
    found = [f for f in store.find(name=m.group(1)) if f.name == m.group(1) and f.parent is None]
    if len(found) > 1:
        same = [f for f in found if f.path == wrapper.path]
        imported = re.search(rf"from ([\w.]+) import {re.escape(m.group(1))}\b", wrapper.code)
        if not same and imported:
            mod = imported.group(1).lstrip(".").replace(".", "/")
            same = [f for f in found if f.path.endswith(mod + ".py")]
        found = same
    return found[0] if len(found) == 1 else None


def plan_join(
    root: str | Path, store: FunctionStore, helper: FunctionRecord, member: FunctionRecord
) -> MergePlan:
    """Make ``member`` one more wrapper around an existing shared ``helper``.

    A group of identical methods (one ``as_oracle`` per expression class) is
    merged pair by pair. Once the first pair shares a helper, each further
    member joins that helper instead of starting a new one.
    """
    from midhra.languages import spec_by_name

    root = Path(root)
    if member.language != "python" or member.kind != "method":
        raise MergeRefused("only Python methods can join a shared helper")
    known = store.file_hashes()
    data = (root / member.path).read_bytes()
    hdata = (root / helper.path).read_bytes()
    for path, d in ((member.path, data), (helper.path, hdata)):
        if hashlib.sha256(d).hexdigest() != known.get(path):
            raise MergeRefused(f"{path} changed since the last scan")
    if data[member.start_byte : member.end_byte].decode("utf-8", "replace") != member.code:
        raise MergeRefused(f"{member.qualified_name} is not where the store says it is")
    parser = parser_for(spec_by_name("python"))
    tree, htree = parser.parse(data), parser.parse(hdata)
    fn = _function_node(tree.root_node, member.start_byte)
    hfn = _function_node(htree.root_node, helper.start_byte)
    shape = _param_shape(fn.child_by_field_name("parameters"), data)
    hshape = _param_shape(hfn.child_by_field_name("parameters"), hdata)
    needs_class = bool(hshape) and hshape[0] == ("positional", "__class__")
    if needs_class:
        hshape = hshape[1:]
    if [k for k, _ in shape] != [k for k, _ in hshape] or \
            [n for k, n in shape if k == "keyword"] != [n for k, n in hshape if k == "keyword"]:
        raise MergeRefused("the method's parameters don't match the shared helper's")
    text = member.code
    if re.search(r"\.__[A-Za-z0-9]\w*(?<!__)\b", text):
        raise MergeRefused("the method uses name-mangled __private attributes")
    saved = _body_lines(member) - 1 - (1 if member.path != helper.path else 0)
    if saved < 1:
        raise MergeRefused("the body is too short for joining the shared helper to save lines")
    local_import = ""
    if member.path != helper.path:
        local_import = f"from {_import_source(member.path, helper.path)} import {helper.name}"
    is_async = any(c.type == "async" for c in hfn.children)
    plan = MergePlan(helper, member)
    plan.add(member.path, Edit(fn.start_byte, fn.end_byte,
                               _wrapper(data, fn, shape, helper.name, is_async, needs_class,
                                        local_import)))
    plan.references = 1
    plan.mode = "shared-body"
    plan.helper = helper.name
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


def _import_source(path: str, keep_path: str) -> str:
    """How the module at ``path`` names the module at ``keep_path`` in an import."""
    here, there = PurePosixPath(path).parent, PurePosixPath(keep_path)
    if here == there.parent and (here.as_posix() not in ("", ".")):
        return "." + there.stem  # sibling module in the same package
    parts = _module_parts(keep_path)
    return ".".join(parts[1:] if parts and parts[0] == "src" else parts)


def _python_add_import(data: bytes, module: Node, path: str, keep: FunctionRecord) -> Edit:
    """Insert ``from <keeper's module> import <keeper>`` after the file's imports."""
    line = f"from {_import_source(path, keep.path)} import {keep.name}\n".encode()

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


def touched_functions(store: FunctionStore, plan: MergePlan) -> list[str]:
    """Ids of the stored functions that any edit of ``plan`` falls inside or overlaps."""
    ids = {plan.keep.id, plan.remove.id}
    for path, edits in plan.edits.items():
        fns = store.find(path=path)
        for e in edits:
            for f in fns:
                if f.start_byte <= e.end and e.start <= f.end_byte:
                    ids.add(f.id)
    return sorted(ids)


def restore(root: str | Path, backups: dict[str, bytes]) -> None:
    for path, data in backups.items():
        (Path(root) / path).write_bytes(data)


def run_tests(root: str | Path, command: str, timeout: float = 1800) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=root,
            env=test_env(),  # never hand the model API key to the project's tests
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
    join: bool = False,
) -> MergeOutcome:
    """Plan, apply, verify. Leaves the code base unchanged unless everything passes.

    With ``join``, ``keep`` is an existing shared helper and ``remove`` becomes
    one more wrapper around it (see :func:`plan_join`).
    """
    try:
        plan = plan_join(root, store, keep, remove) if join else \
            plan_merge(root, store, keep, remove, fused_code)
    except MergeRefused as exc:
        return MergeOutcome(False, "refused", str(exc))
    except (OSError, KeyError) as exc:
        return MergeOutcome(False, "stale", f"{type(exc).__name__}: {exc}")

    touched = touched_functions(store, plan)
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
    if join:
        detail = f"now also calls {plan.helper}"
    elif plan.mode == "shared-body":
        detail = f"both methods now call {plan.helper}"
    else:
        detail = f"{plan.references} reference(s) updated in {len(files)} file(s)"
        if plan.alias:
            detail += f"; {plan.alias} kept as an alias"
    return MergeOutcome(True, "merged", detail, files, backups, touched)
