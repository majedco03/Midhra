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

## Install

```sh
pip install -e '.[dev]'
```

Python 3.10 or newer.

## Choose a model

Midhra talks to any OpenAI-compatible chat API, so it works with OpenRouter, OpenAI, Ollama, LM Studio, vLLM and most hosted providers. Configure it with environment variables (or `--model`, `--base-url` flags):

| Variable | Meaning | Default |
| --- | --- | --- |
| `MIDHRA_MODEL` | model id | required |
| `MIDHRA_BASE_URL` | API base URL | `https://openrouter.ai/api/v1` |
| `MIDHRA_API_KEY` | API key (`OPENROUTER_API_KEY` and `OPENAI_API_KEY` also work) | none |
| `MIDHRA_RPM` | client-side requests-per-minute cap, for free tiers | none |

```sh
# OpenRouter (a ":free" model costs nothing but is rate limited)
export OPENROUTER_API_KEY=sk-or-...
export MIDHRA_MODEL=qwen/qwen-2.5-coder-32b-instruct
export MIDHRA_RPM=20   # only needed on a :free model

# Ollama, fully local and free
ollama pull qwen2.5-coder:7b
export MIDHRA_BASE_URL=http://localhost:11434/v1
export MIDHRA_MODEL=qwen2.5-coder:7b
```

Embeddings never go through the API. They run locally with a Hugging Face model through sentence-transformers, `BAAI/bge-small-en-v1.5` by default (downloaded once from the Hub, about 130 MB, then cached). Choose another with `MIDHRA_EMBED_MODEL` or `--embed-model`, e.g. `sentence-transformers/all-MiniLM-L6-v2` (smaller) or `BAAI/bge-base-en-v1.5` (better, slower). Changing the model re-embeds everything.

## Use

```sh
midhra run path/to/repo                    # dry run: report what would be merged
midhra run path/to/repo --apply --test-cmd "pytest -q"
```

`--apply` merges each accepted pair, runs the test command, and rolls the change back if the tests fail. It refuses to start with uncommitted changes in the repo, so every run is one `git diff` to review. Useful options: `--threshold` (cosine similarity, default 0.85), `--max-pairs` (per round), `--max-rounds`, `--workers` (parallel LLM calls).

Each step can also run on its own:

```sh
midhra scan path/to/repo          # step 1, writes path/to/repo/.midhra/
midhra describe path/to/repo      # step 2
midhra embed path/to/repo         # step 3
midhra pairs path/to/repo         # candidate pairs above the threshold
midhra stats | list | show <id> | duplicates | languages
```

All state lives in `.midhra/` next to the code (add it to `.gitignore`): the function store (SQLite) and the vector index (Chroma). Everything is incremental: unchanged files are not rescanned, unchanged functions keep their descriptions and vectors, and a pair that was judged is not judged again unless one of its functions changes.

From Python:

```python
from midhra import FunctionStore, Scanner

with FunctionStore("midhra.db") as store:
    Scanner("path/to/repo").scan(store)
    for fn in store.find(language="python", described=False):
        print(fn.qualified_name, fn.path, fn.start_line)
```

## The rewrite tool

The LLM decides *whether* two functions merge, and writes the fused function when they are near-duplicates. It never edits call sites. The rewrite tool (`src/midhra/fuse.py`) does that with tree-sitter:

1. deletes the removed function;
2. replaces the kept one with the fused version, if there is one;
3. renames every reference to the removed function;
4. in Python, repoints `from x import removed` imports to the kept function's module (absolute and relative imports, aliases, multi-name imports).

Then it checks every edited file still parses, runs the tests, and restores every file if either fails.

It refuses, with a reason, any merge it cannot do safely:

- **Ambiguous names.** References are found by name, so the removed function's name must be unique among the functions of its language.
- **Not reachable.** The kept function must be visible wherever the removed one was used: the same file, the same class, the same Go package, or any Python module (imports are rewritten). Cross-module merges in other languages are refused for now.
- **Python module attributes** (`import util; util.removed()`) and **JavaScript shorthand keys** (`{ removed }`), where a rename would change more than the reference.

A refused or failed merge is recorded and not retried until one of the functions changes.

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
