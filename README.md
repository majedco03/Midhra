# Midhra

**Find duplicate functions in AI-bloated code and merge them, safely.**
Every merge runs your test suite. If a test fails, the merge is rolled back.

[![tests](https://github.com/majedco03/Midhra/actions/workflows/tests.yml/badge.svg)](https://github.com/majedco03/Midhra/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

<!-- Demo GIF goes here: midhra run finding a pair, showing the diff, running the tests, keeping the merge.
![midhra run](docs/demo.gif) -->

AI coding tools write the same helper five times in five files. Linters and copy-paste detectors tell you about it. Midhra fixes it: it finds functions that do the same thing, even when the code looks different, merges them into one, rewrites every call site, and keeps only the merges your tests accept.

## Results on real projects

| Project | Tests | Merges kept | Merges caught by tests and undone | Exact-duplicate functions | Lines of code | Time | Model cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Django](https://github.com/django/django) | 20,151 pass before and after | 36 | 33 | 544 → 491 (−10%) | −81 | ~1 h 35 min | $0.64 |
| [aider](https://github.com/Aider-AI/aider) | 476 pass before and after | 8 | 0 | 31 → 19 (−39%) | −27 | 3.6 min merging | $0.014 |

The 33 undone merges are the point: the model judged them safe, the tests disagreed, and Midhra put every file back on its own. Measure your own run with `midhra report --tests`.

## Install and run

```sh
pip install git+https://github.com/majedco03/Midhra.git
cd your-repo && midhra run
```

The first run asks for a model provider and the command that runs your tests, then scans, lists duplicates and walks you through each merge. `midhra run --dry-run` lists duplicates and changes nothing. Python 3.10 or newer.

## Why Midhra

- **It fixes, not just finds.** vulture, jscpd and PMD CPD report problems. Midhra merges the duplicates and rewrites the call sites.
- **Finds duplicates by meaning, not by text.** A model describes what each function does, so two differently written functions that do the same job still match.
- **Test-verified.** No merge survives a failing test, and Midhra won't start on a repo with uncommitted changes, so the whole result is one `git diff` to review.

## Safety

- Runs your tests after every merge, or every batch of merges, and restores every file when they fail.
- The model never edits your code freely. It decides whether two functions merge; a tree-sitter rewrite tool makes the edits and checks every edited file still parses.
- Refuses, with a reason, any merge it can't do safely: ambiguous names, names looked up from strings, call sites the kept function can't reach.
- Skips dependencies, vendored and generated code.
- API keys come only from the environment or `.env`, are never written to the config, and are never passed to your tests.

## Cost

- The full Django run cost $0.64 in model calls. aider cost under two cents.
- Free options: OpenRouter's `:free` models, or fully local with [Ollama](https://ollama.com).
- Embeddings run locally. Only short describe and judge calls go to the model.
- `midhra report` shows the calls, tokens and dollars spent.

## Commands

| Command | What it does |
| --- | --- |
| `midhra run` | Everything at once: set up if needed, scan, find and fix |
| `midhra init` | Pick the model provider and the command that runs your tests |
| `midhra key` | Add or check your OpenRouter API key, saved privately in `.env` |
| `midhra scan` | Find every function and describe it |
| `midhra find` | List duplicate functions; changes nothing |
| `midhra fix` | Merge duplicates, showing each diff and asking first (`--yes` to apply all) |
| `midhra testmap` | Run your tests once under coverage, so each merge runs only the tests that cover it |
| `midhra report` | Before and after numbers: duplication, size, complexity, cost |
| `midhra status` | Settings and progress |

Every command has `--help`. For slow test suites, `midhra run --yes --test-batch 20` tests merges in batches and splits a failing batch until it finds the merge that broke it.

## Languages

Midhra scans 15 languages: Python, JavaScript, TypeScript, TSX, Java, Go, Rust, C, C++, C#, Ruby, PHP, Kotlin, Swift and Scala. Merges across files are supported in Python. In the other languages, it merges duplicates within the same file, class or Go package.

## How it compares

| | Midhra | vulture | jscpd / PMD CPD | pyscn |
| --- | --- | --- | --- | --- |
| Finds duplicate functions | Yes, by meaning | No (dead code) | Yes, by text | Yes |
| Merges them for you | Yes | No | No | No |
| Runs your tests on every change | Yes | No | No | No |

## How it works

1. **Scan.** Parse every source file with tree-sitter and store every function. No model calls.
2. **Describe.** Parallel model calls write what each function actually does.
3. **Embed.** Embed each description locally and index it in Chroma.
4. **Judge.** Similar descriptions become candidate pairs, and a model decides whether each pair is identical, close enough to fuse, or different.
5. **Fuse.** The rewrite tool merges the pair and rewrites every call site, then your tests run.
6. **Repeat** until no pair is above the similarity threshold.

All state lives in `.midhra/` in your repo, and every step is incremental: unchanged files are not rescanned and a pair is judged once.

The [guide](docs/guide.md) covers choosing a model, speed settings, the rewrite tool's rules and what the scanner records.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Pull requests need agreement to the [Contributor License Agreement](CLA.md). Run the tests with:

```sh
pip install -e '.[dev]'
pytest
```

## License

Midhra is free software under the [GNU Affero General Public License v3.0](LICENSE). You can use it on any codebase, including commercial ones: the code Midhra cleans up stays yours and under your own license.

If you want to build Midhra into a product or service without the AGPL's obligations, commercial licenses are available. Open an issue titled "Commercial license" to get in touch.
