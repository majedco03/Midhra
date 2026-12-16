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
pip install -e .            # or pip install -e '.[dev]' for the tests
```

Python 3.10 or newer.

## Quick start

From the repo you want to clean up, one command does everything:

```sh
midhra run            # sets itself up the first time, then scans, lists duplicates and fixes them
midhra run --dry-run  # stop after listing duplicates
midhra run --yes      # apply every safe merge without asking
```

Or step by step:

```sh
midhra init     # pick a model provider and the command that runs your tests
midhra scan     # find every function and describe it
midhra find     # list duplicate functions; changes nothing
midhra fix      # merge them: shows each diff and asks before applying
midhra status   # settings and progress
```

`midhra fix` runs your tests after every merge and puts every file back if they fail. It won't start with uncommitted changes, so whatever it does is one `git diff` to review before you commit. At each merge you answer **y**es, **n**o, **a**ll remaining, or **q**uit. `--yes` applies every safe merge without asking.

When the test suite is slow, `--test-batch N` applies N merges, runs the tests once, and keeps them all if they pass. If they fail, it puts the batch back and splits it in half until the merge that breaks the tests is found on its own. Every merge that stays has still passed the full suite, together with the ones before it. For example, `midhra run --yes --test-batch 20`.

`midhra report` shows what a run changed, in numbers. It compares the last commit (or any `--base` ref) with the working tree: code lines, functions, duplicated lines and duplication % (runs of 50+ identical tokens, measured like PMD CPD / jscpd), exact-duplicate functions, average function length, total cyclomatic complexity, and the LLM calls, tokens and cost spent so far. `--tests` runs your tests on both versions, and `--markdown FILE` / `--json FILE` save the report.

Other commands: `midhra list` (functions found), `midhra show <id>` (one function with its description), `midhra languages`. Every command has `--help`.

## Choose a model

`midhra init` asks for this and saves it to `.midhra/config.toml`. Midhra works with any OpenAI-compatible chat API: OpenRouter, OpenAI, Ollama, LM Studio, vLLM and most hosted providers.

- **OpenRouter.** Run `midhra key` and paste your key at the hidden prompt. It checks the key with OpenRouter (no tokens spent) and saves it as `OPENROUTER_API_KEY` in the repo's `.env`, readable only by you and ignored by git. `midhra key --check` tests the saved key, `midhra key --remove` deletes it, and `echo $KEY | midhra key --stdin` works in scripts. Models ending in `:free` cost nothing but are rate limited, so also set `MIDHRA_RPM=15`.
- **Ollama.** Fully local and free: `ollama pull qwen2.5-coder:7b`, then `midhra init --provider ollama`.

API keys only ever come from the environment or `.env`, never from the config file. Environment variables override the config: `MIDHRA_MODEL`, `MIDHRA_BASE_URL`, `MIDHRA_API_KEY` (or `OPENROUTER_API_KEY`, `OPENAI_API_KEY`), `MIDHRA_EMBED_MODEL`, `MIDHRA_TEST_CMD`, `MIDHRA_RPM`, `MIDHRA_REASONING`, `MIDHRA_JUDGE_MODEL`, `MIDHRA_JUDGE_REASONING`, `MIDHRA_WORKERS`, `MIDHRA_SCOPED_TEST_CMD`. So do flags such as `--model` and `--threshold`.

Embeddings never go through the API. They run locally with a Hugging Face model through sentence-transformers, `BAAI/bge-small-en-v1.5` by default (downloaded once from the Hub, about 130 MB, then cached). Choose another with `MIDHRA_EMBED_MODEL` or `--embed-model`, e.g. `sentence-transformers/all-MiniLM-L6-v2` (smaller) or `BAAI/bge-base-en-v1.5` (better, slower). Changing the model re-embeds everything.

All state lives in `.midhra/` in the repo: settings, the function store (SQLite) and the vector index (Chroma). Everything is incremental: unchanged files are not rescanned, unchanged functions keep their descriptions and vectors, and a pair is judged once unless one of its functions changes. Functions with empty bodies (stubs, `@overload` signatures, abstract and protocol methods) are never paired.

From Python:

```python
from midhra import FunctionStore, Scanner

with FunctionStore("midhra.db") as store:
    Scanner("path/to/repo").scan(store)
    for fn in store.find(language="python", described=False):
        print(fn.qualified_name, fn.path, fn.start_line)
```

Thinking models write a hidden reasoning trace before every answer, which can make each call ten times slower. Describing and judging functions rarely needs it, so pick a non-reasoning model, or turn thinking off with `--reasoning off` (or `reasoning = "off"` in the config, or `MIDHRA_REASONING=off`). `low`, `medium` and `high` set the effort for models that support it.

## Speed

**A separate decision model for judging.** Describing needs a model that reads code well; judging a pair needs a quick verdict. Set `judge_model` (or `--judge-model`, `MIDHRA_JUDGE_MODEL`) to a fast non-reasoning model and keep `model` for descriptions. The verdict is the same three-way answer either way: identical, fusable (with the fused code) or different.

**Decisions models.** A `judge_model` such as `google/gemini-decision-2` or `liquid/d1.3-ultra` is called through OpenRouter's Decisions API, which answers the verdict as a typed choice with probabilities in about half a second and bills mostly input tokens. It can't write code, so for the rare pair it calls fusable, the describing model writes the fused version and has the final word; identical pairs need no code.

**Free pre-filter.** Embeddings pair functions by what they do, so most candidate pairs are written differently and come back "different" (98% on Django). Before any model call, Midhra compares the two functions' code token by token, ignoring comments, docstrings and variable names, and skips pairs whose shape similarity is under `prefilter` (default 0.5; `--prefilter 0` judges every pair). Copies with renamed variables still score 1.0.

**Several judges at once.** Providers rate-limit each model separately, so naming two decisions models doubles how many pairs are judged per minute: `judge_model = "google/gemini-decision-2,nvidia/nemotron-3.5-decision-8b"`. Pairs are spread across them, each with its own adaptive rate gate, and a failed call is retried on the next model. To use a self-hosted decisions server (for example Nemotron 3.5 Decision 8B on vLLM), set `judge_base_url`; Midhra posts to `<judge_base_url>/decisions`.

**Local decisions models.** Prefix the id with `local:` to run an open-weight decisions model on your own machine, with no API cost and no rate limit: `judge_model = "local:LiquidAI/d1-3B"`. Pairs are scored in batches on CUDA, Apple's MPS or the CPU. It needs `torch` and `transformers>=5.14` (`pip install "transformers>=5.14"`), about 7 GB of memory in bf16, and loads the model's own code with `trust_remote_code`, so use only models you trust.

**Parallel calls.** Every description and every verdict is independent, so Midhra sends 32 at a time by default (`workers`, `--workers`, `MIDHRA_WORKERS`). When the provider rate-limits, it halves the number in flight and grows it back as calls succeed, so you can set it high and let it settle.

**Scoped tests.** Most tests never touch a given function. `midhra testmap` runs your suite once under coverage.py with one context per test, and records which tests run each function. Set `scoped_test_command` to your test command with `{tests}` where the test labels go, and each batch of merges runs only the tests that cover the functions it edited:

```toml
# .midhra/config.toml
test_command = "python tests/runtests.py"
scoped_test_command = "python tests/runtests.py {tests}"   # or "pytest {tests}"
```

When no test covers an edited function, the batch runs the tests that cover anything in the edited files, and when nothing does, the full suite. The full suite always runs once at the end; if it fails there, every merge is undone and replayed with the full suite, so the result you get has passed all of it. `--full-tests` turns scoping off for a run. unittest-style labels (`python -m unittest`, Django's `runtests.py`) and pytest node ids are supported; for other runners set `test_map_command` to a command that writes per-test coverage contexts.

## The rewrite tool

The LLM decides *whether* two functions merge, and writes the fused function when they are near-duplicates. It never edits call sites. The rewrite tool (`src/midhra/fuse.py`) does that with tree-sitter:

1. deletes the removed function;
2. replaces the kept one with the fused version, if there is one;
3. renames every reference to the removed function;
4. in Python, repoints `from x import removed` imports to the kept function's module (absolute and relative imports, aliases, multi-name imports).

Then it checks every edited file still parses, runs the tests, and restores every file if either fails.

**Methods of different classes** (Python) are merged differently, since callers reach each method through an object of its own class and neither can be deleted. The shared body moves into one module-level helper, `_shared_<name>(self, ...)`, next to the kept class, and both methods become one-line wrappers that call it. No call site changes. A group of identical methods (one `as_oracle` per expression class) ends up sharing a single helper: once the first pair shares one, each further member becomes another wrapper around it. Classes with the same name in different modules (one `DatabaseOperations` per database backend) count as different classes. Zero-argument `super()` and `__class__` keep working: the helper takes the class as a parameter named `__class__`, each wrapper passes its own, and `super()` becomes `super(__class__, self)`. It is refused when the body uses name-mangled `__private` attributes, when the two methods take differently shaped parameters, or when the bodies are too short for sharing to make the code smaller (under about four lines, a helper and two wrappers add more than they remove).

It refuses, with a reason, any merge it cannot do safely:

- **Ambiguous names.** References are found by name, so the removed function's name must be unique among the functions of its language.
- **Not reachable.** The kept function must be visible wherever the removed one was used: the same class, the same file, the same Go package, or any Python module (imports are rewritten). Cross-module merges in other languages are refused for now.
- **Python module attributes** (`import util; util.removed()`) and **JavaScript shorthand keys** (`{ removed }`), where a rename would change more than the reference.
- **Names built at run time** (`getattr(self, f"completions_{cmd}")`, registries, plugin hooks) can't be seen by any static rewrite, so in Python a removed function keeps its name as an alias of the kept one (`completions_ask = completions_code`) in the same class or module. The duplicate body is gone; lookups by name still work.
- **Names in strings.** A rename is refused when a string elsewhere is exactly the removed name (`getattr(obj, "removed")`, a feature flag check, a registry key), because no static rewrite can follow a lookup by name.
- **Coincidental twins.** Two public, differently named one-line methods that take no arguments (feature flags, settings getters such as `supports_transactions` and `can_introspect_foreign_keys`) are left apart even when their bodies match: the names say they mean different things, and merging them would make a later change to one silently change the other.

These rules are also checked before judging, from the store alone, so pairs that could never be rewritten cost no model call. A refused or failed merge is recorded and not retried until one of the functions changes.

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
