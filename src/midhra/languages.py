"""Per-language tree-sitter configuration.

Each :class:`LanguageSpec` tells the scanner three things about a language:
which files belong to it, which syntax nodes are functions, and which nodes
are containers (classes, modules, namespaces) that make up a function's
qualified name. Everything else is shared code in :mod:`midhra.scanner`.

Adding a language means adding one spec here, plus a fixture and a test.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from functools import lru_cache
from tree_sitter import Language, Parser


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    extensions: tuple[str, ...]
    module: str
    """Python module of the tree-sitter grammar wheel."""

    loader: str = "language"
    """Function in ``module`` that returns the grammar."""

    function_types: dict[str, str] = field(default_factory=dict)
    """Node type -> kind (``function`` or ``constructor``).

    A ``function`` found directly inside a class-like container becomes a
    ``method``.
    """

    anonymous_function_types: frozenset[str] = frozenset()
    """Function nodes with no name of their own (arrow functions, lambdas).

    They are recorded only when bound to a name, e.g.
    ``const parse = (x) => ...``; otherwise the scanner looks inside them
    for named functions but does not record them.
    """

    class_types: frozenset[str] = frozenset()
    """Containers whose functions are methods."""

    namespace_types: frozenset[str] = frozenset()
    """Containers that qualify names but do not turn functions into methods."""

    body_types: frozenset[str] | None = None
    """If set, a function node must have a ``body`` field or a direct child of
    one of these types; bodiless declarations (abstract / interface methods,
    prototypes) are skipped."""

    constructor_names: frozenset[str] = frozenset()
    """Method names that mark a constructor (``__init__``, ``constructor``...)."""

    def load(self) -> Language:
        mod = importlib.import_module(self.module)
        return Language(getattr(mod, self.loader)())


_JS_FUNCS = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "method_definition": "function",
}
_JS_ANON = frozenset({"arrow_function", "function_expression", "function", "generator_function"})
_JS_CLASSES = frozenset({"class_declaration", "class", "abstract_class_declaration"})
# An object literal bound to a name (const utils = {...}) qualifies its functions.
_JS_NAMESPACES = frozenset({"object"})
_TS_NAMESPACES = frozenset({"object", "internal_module", "module"})

LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        name="python",
        extensions=(".py", ".pyi"),
        module="tree_sitter_python",
        function_types={"function_definition": "function"},
        anonymous_function_types=frozenset({"lambda"}),
        class_types=frozenset({"class_definition"}),
        constructor_names=frozenset({"__init__", "__new__"}),
    ),
    LanguageSpec(
        name="javascript",
        extensions=(".js", ".jsx", ".mjs", ".cjs"),
        module="tree_sitter_javascript",
        function_types=_JS_FUNCS,
        anonymous_function_types=_JS_ANON,
        class_types=_JS_CLASSES,
        namespace_types=_JS_NAMESPACES,
        constructor_names=frozenset({"constructor"}),
    ),
    LanguageSpec(
        name="typescript",
        extensions=(".ts", ".mts", ".cts"),
        module="tree_sitter_typescript",
        loader="language_typescript",
        function_types=_JS_FUNCS,
        anonymous_function_types=_JS_ANON,
        class_types=_JS_CLASSES,
        namespace_types=_TS_NAMESPACES,
        body_types=frozenset({"statement_block"}),
        constructor_names=frozenset({"constructor"}),
    ),
    LanguageSpec(
        name="tsx",
        extensions=(".tsx",),
        module="tree_sitter_typescript",
        loader="language_tsx",
        function_types=_JS_FUNCS,
        anonymous_function_types=_JS_ANON,
        class_types=_JS_CLASSES,
        namespace_types=_TS_NAMESPACES,
        body_types=frozenset({"statement_block"}),
        constructor_names=frozenset({"constructor"}),
    ),
    LanguageSpec(
        name="java",
        extensions=(".java",),
        module="tree_sitter_java",
        function_types={
            "method_declaration": "function",
            "constructor_declaration": "constructor",
            "compact_constructor_declaration": "constructor",
        },
        class_types=frozenset(
            {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "record_declaration",
                "annotation_type_declaration",
            }
        ),
        body_types=frozenset({"block", "constructor_body"}),
    ),
    LanguageSpec(
        name="go",
        extensions=(".go",),
        module="tree_sitter_go",
        function_types={"function_declaration": "function", "method_declaration": "function"},
        body_types=frozenset({"block"}),
    ),
    LanguageSpec(
        name="rust",
        extensions=(".rs",),
        module="tree_sitter_rust",
        function_types={"function_item": "function"},
        class_types=frozenset({"impl_item", "trait_item"}),
        namespace_types=frozenset({"mod_item"}),
    ),
    LanguageSpec(
        name="c",
        extensions=(".c",),
        module="tree_sitter_c",
        function_types={"function_definition": "function"},
    ),
    LanguageSpec(
        name="cpp",
        # .h goes to C++: its grammar also parses C headers, the reverse is not true.
        extensions=(".h", ".cpp", ".cc", ".cxx", ".c++", ".hpp", ".hh", ".hxx", ".h++", ".ipp"),
        module="tree_sitter_cpp",
        function_types={"function_definition": "function"},
        class_types=frozenset({"class_specifier", "struct_specifier", "union_specifier"}),
        namespace_types=frozenset({"namespace_definition"}),
    ),
    LanguageSpec(
        name="csharp",
        extensions=(".cs",),
        module="tree_sitter_c_sharp",
        function_types={
            "method_declaration": "function",
            "local_function_statement": "function",
            "constructor_declaration": "constructor",
        },
        class_types=frozenset(
            {
                "class_declaration",
                "struct_declaration",
                "interface_declaration",
                "record_declaration",
                "record_struct_declaration",
            }
        ),
        namespace_types=frozenset({"namespace_declaration", "file_scoped_namespace_declaration"}),
        body_types=frozenset({"block", "arrow_expression_clause"}),
    ),
    LanguageSpec(
        name="ruby",
        extensions=(".rb",),
        module="tree_sitter_ruby",
        function_types={"method": "function", "singleton_method": "function"},
        class_types=frozenset({"class", "singleton_class"}),
        namespace_types=frozenset({"module"}),
        constructor_names=frozenset({"initialize"}),
    ),
    LanguageSpec(
        name="php",
        extensions=(".php",),
        module="tree_sitter_php",
        loader="language_php",
        function_types={"function_definition": "function", "method_declaration": "function"},
        class_types=frozenset(
            {"class_declaration", "trait_declaration", "interface_declaration", "enum_declaration"}
        ),
        namespace_types=frozenset({"namespace_definition"}),
        body_types=frozenset({"compound_statement"}),
        constructor_names=frozenset({"__construct"}),
    ),
    LanguageSpec(
        name="kotlin",
        extensions=(".kt", ".kts"),
        module="tree_sitter_kotlin",
        function_types={
            "function_declaration": "function",
            "secondary_constructor": "constructor",
        },
        class_types=frozenset({"class_declaration", "object_declaration", "companion_object"}),
        body_types=frozenset({"function_body", "block"}),
    ),
    LanguageSpec(
        name="swift",
        extensions=(".swift",),
        module="tree_sitter_swift",
        function_types={
            "function_declaration": "function",
            "init_declaration": "constructor",
            "deinit_declaration": "function",
        },
        class_types=frozenset({"class_declaration", "protocol_declaration"}),
        body_types=frozenset({"function_body"}),
    ),
    LanguageSpec(
        name="scala",
        extensions=(".scala", ".sc"),
        module="tree_sitter_scala",
        function_types={"function_definition": "function"},
        class_types=frozenset({"class_definition", "object_definition", "trait_definition"}),
    ),
)

_BY_EXTENSION: dict[str, LanguageSpec] = {
    ext: spec for spec in LANGUAGES for ext in spec.extensions
}
_BY_NAME: dict[str, LanguageSpec] = {spec.name: spec for spec in LANGUAGES}


def spec_for_path(path: str) -> LanguageSpec | None:
    """Return the language of a file from its extension, or None."""
    dot = path.rfind(".")
    if dot == -1:
        return None
    return _BY_EXTENSION.get(path[dot:].lower())


def spec_by_name(name: str) -> LanguageSpec:
    return _BY_NAME[name]


@lru_cache(maxsize=None)
def _language(name: str) -> Language:
    return _BY_NAME[name].load()


def parser_for(spec: LanguageSpec) -> Parser:
    """Return a new parser for ``spec``. Parsers are not thread-safe; languages are."""
    return Parser(_language(spec.name))


def supported_languages() -> list[str]:
    return [spec.name for spec in LANGUAGES]



# Languages whose code can call each other directly; candidate pairs never
# cross groups, since a Go function cannot replace a Python one.
_GROUPS = {"javascript": "js", "typescript": "js", "tsx": "js", "c": "c", "cpp": "c"}


def language_group(language: str) -> str:
    return _GROUPS.get(language, language)
