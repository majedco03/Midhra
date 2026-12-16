"""Step 1: find every function in a codebase, without any LLM call.

The scanner walks the source tree, parses each file with tree-sitter, and
turns every function, method and constructor into a :class:`FunctionRecord`.
With a :class:`~midhra.store.FunctionStore` it is incremental: files whose
content has not changed since the last scan are skipped.
"""

from __future__ import annotations

import fnmatch
import hashlib
import multiprocessing
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator

from tree_sitter import Node

from midhra.languages import LanguageSpec, parser_for, spec_by_name, spec_for_path
from midhra.models import FunctionRecord

if TYPE_CHECKING:
    from midhra.store import FunctionStore

# Directories that hold dependencies, build output or tool caches rather than
# the project's own source. Matched against any path segment.
DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".midhra",
        "node_modules",
        "bower_components",
        "jspm_packages",
        "vendor",
        "third_party",
        "third-party",
        ".venv",
        "venv",
        "site-packages",
        "__pycache__",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        "obj",
        "Pods",
        "Carthage",
        ".gradle",
        ".next",
        ".nuxt",
        ".svelte-kit",
        "coverage",
    }
)

# Generated or minified files: not code anyone maintains by hand.
DEFAULT_EXCLUDED_FILES: tuple[str, ...] = (
    "*.min.js",
    "*.min.mjs",
    "*.bundle.js",
    "*_pb2.py",
    "*_pb2_grpc.py",
    "*.pb.go",
    "*.pb.cc",
    "*.pb.h",
    "*.generated.*",
    "*.g.cs",
    "*.designer.cs",
    "*.d.ts",
)

DEFAULT_MAX_FILE_BYTES = 1_000_000

# Below this many files a process pool costs more than it saves.
_PARALLEL_THRESHOLD = 64


@dataclass
class FileScan:
    """The outcome of scanning one file."""

    path: str
    language: str
    sha256: str
    functions: list[FunctionRecord]
    has_errors: bool = False
    """True when tree-sitter found syntax errors. Functions are still extracted."""


@dataclass
class ScanResult:
    root: str
    files_scanned: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    files_with_syntax_errors: list[str] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)
    """(path, error) for files that could not be read or parsed at all."""
    functions: int = 0
    by_language: Counter = field(default_factory=Counter)
    records: list[FunctionRecord] = field(default_factory=list)
    """Every function found in scanned files (not in unchanged ones)."""


class Scanner:
    """Walks a source tree and extracts functions from every supported file."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        exclude: Iterable[str] = (),
        excluded_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRS,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        use_gitignore: bool = True,
        workers: int | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(str(self.root))
        self.exclude = tuple(DEFAULT_EXCLUDED_FILES) + tuple(exclude)
        self.excluded_dirs = frozenset(excluded_dirs)
        self.max_file_bytes = max_file_bytes
        self.use_gitignore = use_gitignore
        self.workers = workers if workers is not None else (os.cpu_count() or 1)

    # -- discovery ---------------------------------------------------------

    def iter_files(self) -> Iterator[str]:
        """Yield source files to scan, as root-relative POSIX paths, sorted."""
        candidates = self._git_files() if self.use_gitignore else None
        if candidates is None:
            candidates = self._walk_files()
        for rel in sorted(candidates):
            if self._is_excluded(rel):
                continue
            if spec_for_path(rel) is None:
                continue
            full = self.root / rel
            try:
                if not full.is_file() or full.stat().st_size > self.max_file_bytes:
                    continue
            except OSError:
                continue
            yield rel

    def _git_files(self) -> list[str] | None:
        """Tracked and untracked-but-not-ignored files, if root is in a git repo."""
        try:
            out = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=self.root,
                capture_output=True,
                check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
        return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]

    def _walk_files(self) -> list[str]:
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in self.excluded_dirs]
            rel_dir = Path(dirpath).relative_to(self.root)
            for name in filenames:
                files.append((rel_dir / name).as_posix())
        return files

    def _is_excluded(self, rel: str) -> bool:
        parts = rel.split("/")
        if any(part in self.excluded_dirs for part in parts[:-1]):
            return True
        name = parts[-1]
        return any(
            fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in self.exclude
        )

    # -- scanning ----------------------------------------------------------

    def scan(self, store: FunctionStore | None = None) -> ScanResult:
        """Scan the tree. With a store, skip unchanged files and save the rest."""
        result = ScanResult(root=str(self.root))
        files = list(self.iter_files())

        known = store.file_hashes() if store is not None else {}
        to_scan: list[tuple[str, str]] = []
        for rel in files:
            try:
                digest = _sha256_file(self.root / rel)
            except OSError as exc:
                result.failures.append((rel, str(exc)))
                continue
            if known.get(rel) == digest:
                result.files_unchanged += 1
            else:
                to_scan.append((rel, digest))

        for item in self._scan_many(to_scan):
            if isinstance(item, tuple):
                result.failures.append(item)
                continue
            result.files_scanned += 1
            result.functions += len(item.functions)
            result.by_language[item.language] += len(item.functions)
            result.records.extend(item.functions)
            if item.has_errors:
                result.files_with_syntax_errors.append(item.path)
            if store is not None:
                store.replace_file(item)

        if store is not None:
            present = set(files)
            for gone in set(known) - present:
                store.remove_file(gone)
                result.files_removed += 1
        return result

    def _scan_many(self, jobs: list[tuple[str, str]]) -> Iterator[FileScan | tuple[str, str]]:
        root = str(self.root)
        if self.workers > 1 and len(jobs) >= _PARALLEL_THRESHOLD:
            # spawn, not fork: callers may have threads running (e.g. Chroma's).
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx) as pool:
                yield from pool.map(
                    _scan_job, [root] * len(jobs), *zip(*jobs), chunksize=16
                )
        else:
            for rel, digest in jobs:
                yield _scan_job(root, rel, digest)


def _scan_job(root: str, rel: str, digest: str) -> FileScan | tuple[str, str]:
    """Top-level so it can run in a worker process."""
    try:
        source = (Path(root) / rel).read_bytes()
        spec = spec_for_path(rel)
        assert spec is not None
        return scan_source(source, spec, rel, sha256=digest)
    except Exception as exc:  # one bad file must not stop the scan
        return (rel, f"{type(exc).__name__}: {exc}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# -- extraction ------------------------------------------------------------


def scan_source(
    source: bytes, spec: LanguageSpec | str, path: str, *, sha256: str | None = None
) -> FileScan:
    """Extract every function from one file's source."""
    if isinstance(spec, str):
        spec = spec_by_name(spec)
    tree = parser_for(spec).parse(source)
    extractor = _Extractor(spec, source, path)
    functions = extractor.run(tree.root_node)
    return FileScan(
        path=path,
        language=spec.name,
        sha256=sha256 or hashlib.sha256(source).hexdigest(),
        functions=functions,
        has_errors=tree.root_node.has_error,
    )


@dataclass(frozen=True)
class _Scope:
    name: str
    kind: str  # "class", "namespace" or "function"


_ANONYMOUS = "<anonymous>"
_GENERICS = re.compile(r"<.*>", re.S)
_WS = re.compile(rb"\s+")


class _Extractor:
    def __init__(self, spec: LanguageSpec, source: bytes, path: str) -> None:
        self.spec = spec
        self.src = source
        self.path = path
        self.records: list[FunctionRecord] = []
        self._ordinals: Counter[str] = Counter()

    def text(self, node: Node | None) -> str:
        if node is None:
            return ""
        return self.src[node.start_byte : node.end_byte].decode("utf-8", "replace")

    # Iterative walk: deeply nested code must not hit Python's recursion limit.
    def run(self, root: Node) -> list[FunctionRecord]:
        stack: list[tuple[Node, tuple[_Scope, ...]]] = [(root, ())]
        while stack:
            node, scopes = stack.pop()
            child_scopes = self._visit(node, scopes)
            for child in reversed(node.named_children):
                stack.append((child, child_scopes))
        self.records.sort(key=lambda r: r.start_byte)
        return self.records

    def _visit(self, node: Node, scopes: tuple[_Scope, ...]) -> tuple[_Scope, ...]:
        spec = self.spec
        t = node.type
        if t in spec.function_types or t in spec.anonymous_function_types:
            name, qualifier = self._function_name(node)
            if name is None:
                return scopes  # unnamed callback: look inside, record nothing
            if spec.body_types is not None and self._body(node) is None:
                return scopes  # declaration without a body
            self._record(node, name, qualifier, scopes)
            return scopes + (_Scope(name, "function"),)
        if t in spec.class_types:
            return scopes + (_Scope(self._container_name(node), "class"),)
        if t in spec.namespace_types:
            name = self._container_name(node)
            if name == _ANONYMOUS:
                return scopes
            return scopes + (_Scope(name, "namespace"),)
        return scopes

    # -- names -------------------------------------------------------------

    def _function_name(self, node: Node) -> tuple[str | None, list[str]]:
        """Return (name, extra qualifier parts), e.g. ('bar', ['Foo']) for Foo::bar."""
        t = node.type
        if t in self.spec.anonymous_function_types:
            return self._bound_name(node), []
        if t == "init_declaration":
            return "init", []
        if t == "deinit_declaration":
            return "deinit", []
        if t == "secondary_constructor":
            return "constructor", []
        if t == "function_definition" and self.spec.name in ("c", "cpp"):
            return self._c_name(node)
        if t == "method_declaration" and self.spec.name == "go":
            return self.text(node.child_by_field_name("name")), self._go_receiver(node)
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return None, []
        return self.text(name_node), []

    def _bound_name(self, node: Node) -> str | None:
        """Name an anonymous function or class by what it is assigned to."""
        parent = node.parent
        while parent is not None and parent.type == "parenthesized_expression":
            parent = parent.parent
        if parent is None:
            return None
        pt = parent.type
        if pt == "variable_declarator":
            name = parent.child_by_field_name("name")
            return self.text(name) if name is not None and name.type == "identifier" else None
        if pt == "pair":
            key = parent.child_by_field_name("key")
            return self.text(key).strip("'\"`") or None if key is not None else None
        if pt == "assignment" and self.spec.name == "python":
            left = parent.child_by_field_name("left")
            return self.text(left) if left is not None and left.type == "identifier" else None
        if pt == "assignment_expression":
            left = parent.child_by_field_name("left")
            return self.text(left).rsplit(".", 1)[-1] or None if left is not None else None
        if pt in ("public_field_definition", "field_definition"):
            name = parent.child_by_field_name("name") or parent.child_by_field_name("property")
            return self.text(name) or None if name is not None else None
        return None

    def _binding(self, node: Node) -> Node:
        """The whole statement that binds an anonymous function to its name."""
        parent = node.parent
        while parent is not None and parent.type == "parenthesized_expression":
            parent = parent.parent
        if parent is None:
            return node
        if parent.type == "variable_declarator":
            decl = parent.parent
            if decl is not None and decl.named_child_count == 1:
                if decl.parent is not None and decl.parent.type == "export_statement":
                    return decl.parent
                return decl
            return parent
        if parent.type in ("assignment", "assignment_expression"):
            stmt = parent.parent
            if stmt is not None and stmt.type in ("expression_statement",):
                return stmt
            return parent
        if parent.type in ("pair", "public_field_definition", "field_definition"):
            return parent
        return node

    def _c_name(self, node: Node) -> tuple[str | None, list[str]]:
        decl = node.child_by_field_name("declarator")
        while decl is not None and decl.type.endswith("declarator"):
            nxt = decl.child_by_field_name("declarator")
            if nxt is None:  # e.g. C++ reference_declarator has no field name
                nxt = next(
                    (
                        c
                        for c in decl.named_children
                        if c.type.endswith("declarator") or c.type.endswith("identifier")
                    ),
                    None,
                )
            decl = nxt
        if decl is None:
            return None, []
        parts = [p for p in _GENERICS.sub("", self.text(decl)).split("::")]
        return parts[-1], [p for p in parts[:-1] if p]

    def _go_receiver(self, node: Node) -> list[str]:
        receiver = node.child_by_field_name("receiver")
        for param in receiver.named_children if receiver is not None else ():
            typ = param.child_by_field_name("type")
            while typ is not None and typ.type in ("pointer_type", "generic_type"):
                typ = typ.named_children[0] if typ.named_children else None
            if typ is not None:
                return [self.text(typ)]
        return []

    def _container_name(self, node: Node) -> str:
        if node.type == "impl_item":  # Rust: impl [Trait for] Type
            name = self.text(node.child_by_field_name("type"))
        elif node.type == "singleton_class":  # Ruby: class << self
            name = self.text(node.child_by_field_name("value"))
        else:
            name_node = node.child_by_field_name("name")
            name = self.text(name_node) if name_node is not None else ""
            if not name:
                name = self._bound_name(node) or ""
        if not name and node.type == "companion_object":
            name = "Companion"
        return _GENERICS.sub("", name).strip() or _ANONYMOUS

    # -- records -----------------------------------------------------------

    def _body(self, node: Node) -> Node | None:
        body = node.child_by_field_name("body")
        if body is not None:
            return body
        if self.spec.body_types:
            for child in node.named_children:
                if child.type in self.spec.body_types:
                    return child
        return None

    def _record(
        self, node: Node, name: str, qualifier: list[str], scopes: tuple[_Scope, ...]
    ) -> None:
        spec = self.spec
        # Keep decorators / attributes with the function they belong to.
        outer = node
        if node.parent is not None and node.parent.type == "decorated_definition":
            outer = node.parent
        elif node.type in spec.anonymous_function_types:
            outer = self._binding(node)

        parent_parts = [s.name for s in scopes] + qualifier
        parent = ".".join(parent_parts) or None
        qualified_name = f"{parent}.{name}" if parent else name

        in_class = bool(qualifier) or (bool(scopes) and scopes[-1].kind == "class")
        owner = qualifier[-1] if qualifier else (scopes[-1].name if scopes else None)
        kind = spec.function_types.get(node.type, "function")
        if kind == "function" and in_class and (name in spec.constructor_names or name == owner):
            kind = "constructor"
        elif kind == "function" and in_class:
            kind = "method"

        ordinal = self._ordinals[qualified_name]
        self._ordinals[qualified_name] += 1
        rid = hashlib.sha1(f"{self.path}\0{qualified_name}\0{ordinal}".encode()).hexdigest()[:16]

        code_bytes = self.src[outer.start_byte : outer.end_byte]
        body = self._body(node)
        normalized = self._normalized(body or node)
        if body is not None:
            # Stop before comments that sit between the header and the body.
            cut = body.start_byte
            for child in reversed([c for c in node.children if c.end_byte <= body.start_byte]):
                if "comment" not in child.type:
                    break
                cut = child.start_byte
            signature = self.src[outer.start_byte : cut].decode("utf-8", "replace")
        else:
            signature = code_bytes.split(b"\n", 1)[0].decode("utf-8", "replace")
        signature = signature.rstrip().rstrip("{").rstrip() or signature.strip()

        self.records.append(
            FunctionRecord(
                id=rid,
                name=name,
                qualified_name=qualified_name,
                kind=kind,
                language=spec.name,
                path=self.path,
                start_line=outer.start_point[0] + 1,
                end_line=outer.end_point[0] + 1,
                start_byte=outer.start_byte,
                end_byte=outer.end_byte,
                signature=signature,
                code=code_bytes.decode("utf-8", "replace"),
                parent=parent,
                content_hash=hashlib.sha256(code_bytes).hexdigest(),
                body_hash=hashlib.sha256(normalized).hexdigest(),
                extra={"trivial": True} if _is_trivial(normalized) else {},
            )
        )

    def _normalized(self, node: Node) -> bytes:
        """The node's text with comments removed and whitespace collapsed."""
        cuts: list[tuple[int, int]] = []
        stack = [node]
        while stack:
            n = stack.pop()
            if "comment" in n.type:
                cuts.append((n.start_byte, n.end_byte))
                continue
            stack.extend(n.children)
        cuts.sort()
        pieces: list[bytes] = []
        pos = node.start_byte
        for start, end in cuts:
            pieces.append(self.src[pos:start])
            pos = max(pos, end)
        pieces.append(self.src[pos : node.end_byte])
        return _WS.sub(b" ", b" ".join(pieces)).strip()


# Bodies that do nothing: stubs, overload signatures, protocol and abstract
# methods. They all look alike, but merging them means nothing.
_TRIVIAL_STATEMENTS = frozenset(
    {
        b"",
        b"...",
        b"pass",
        b"return",
        b"return None",
        b"return null",
        b"raise NotImplementedError",
        b"raise NotImplementedError()",
        b"throw new Error()",
        b"unimplemented!()",
        b"todo!()",
        b"nil",
        b"end",
    }
)
_ARG = rb"\*{0,2}\w+(?:\s*=\s*\w+)?"
_DELEGATION = re.compile(
    rb"^return (?:await )?[\w.]+\(\s*(?:" + _ARG + rb"(?:\s*,\s*" + _ARG + rb")*\s*,?)?\s*\)$"
)
_DOCSTRING = re.compile(rb'^[rRbBuU]{0,2}("""|\'\'\'|"|\').*?\1\s*', re.S)


# The wrapper Midhra writes for a shared body in another module imports the
# helper at call time: ``from .cart import _shared_total return _shared_total(self)``.
_LOCAL_IMPORT = re.compile(rb"^from [\w.]+ import \w+\s+(?=return )")


def _is_trivial(normalized: bytes) -> bool:
    body = normalized.strip()
    if body.startswith(b"{") and body.endswith(b"}"):
        body = body[1:-1].strip()
    if body.startswith(b"=>"):
        body = body[2:].strip()
    body = _DOCSTRING.sub(b"", body, count=1).strip().rstrip(b";").strip()
    body = _LOCAL_IMPORT.sub(b"", body, count=1).strip()
    # A one-line delegation (return helper(a, b)) has nothing of its own to merge.
    return body in _TRIVIAL_STATEMENTS or _DELEGATION.match(body) is not None
