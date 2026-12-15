# Midhra

An open-source agent that finds functions in a codebase that do the same thing, and merges them.

## How it works

1. **Scan** (no LLM). Parse every source file with tree-sitter and store every function, method and constructor.
2. **Describe.** Parallel, quick LLM calls read each function and write what it actually does.
3. **Embed.** Embed each description. The text stays in the function store; the vector goes to a vector database such as Chroma.
4. **Judge.** Cosine similarity proposes candidate pairs. An LLM reads both functions and decides whether they are identical (unify) or close enough to fuse.
5. **Fuse.** One programmatic tool rewrites every call site to the unified function and deletes the old ones. The LLM does not regenerate the code base.
6. **Repeat** until no pair is above the similarity threshold. Tests run after every merge.

Only the project's own source is in scope: dependencies, vendored and generated code are skipped. Dead code is left alone on purpose, since it may be work that is not wired in yet.

**Status:** step 1 (scanner and function store) is implemented.

## Install

```sh
pip install -e '.[dev]'
```

Python 3.10 or newer.

## Use

```sh
midhra scan path/to/repo          # writes path/to/repo/.midhra/midhra.db
midhra stats path/to/repo
midhra list path/to/repo --language go
midhra show <function-id> path/to/repo
midhra duplicates path/to/repo    # functions with textually identical bodies
midhra languages
```

Rescans are incremental: files whose content has not changed are skipped, and a function keeps its description as long as its code is unchanged.

From Python:

```python
from midhra import FunctionStore, Scanner

with FunctionStore("midhra.db") as store:
    Scanner("path/to/repo").scan(store)
    for fn in store.find(language="python", described=False):
        print(fn.qualified_name, fn.path, fn.start_line)
```

## Supported languages

Python, JavaScript, TypeScript, TSX, Java, Go, Rust, C, C++, C#, Ruby, PHP, Kotlin, Swift and Scala.

Adding a language is one `LanguageSpec` in `src/midhra/languages.py` (which syntax nodes are functions, which are classes or namespaces), plus a fixture in `tests/fixtures/` and its expected functions in `tests/test_languages.py`.

## What the scanner records

For every function: a stable id, its name and qualified name (`Cart.total`, `shop.Cart.count`), kind (`function`, `method` or `constructor`), language, file, line and byte range, signature, exact source, enclosing class or namespace, a hash of the exact source, and a body hash that ignores comments, whitespace and the function's name. The `description` field is filled in by step 2.

What it skips:

- Directories such as `node_modules`, `vendor`, `third_party`, `.venv`, `site-packages`, `dist`, `build`, `target`. Inside a git repo, anything `.gitignore` excludes.
- Generated and minified files (`*.min.js`, `*_pb2.py`, `*.pb.go`, `*.d.ts`, ...), and files over 1 MB.
- Declarations without a body: interface and abstract methods, C prototypes, TypeScript overload signatures.
- Anonymous functions that are not bound to a name, such as inline callbacks. Functions inside them are still found.

Files with syntax errors are still scanned; tree-sitter recovers and the scan reports them.

## Development

```sh
pytest
```
