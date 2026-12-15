"""Command line entry point: ``midhra``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from midhra.languages import LANGUAGES
from midhra.scanner import Scanner
from midhra.store import FunctionStore

DEFAULT_DB = ".midhra/midhra.db"


def _db_path(args: argparse.Namespace) -> Path:
    return Path(args.db) if args.db else Path(args.root) / DEFAULT_DB


def cmd_scan(args: argparse.Namespace) -> int:
    scanner = Scanner(
        args.root,
        exclude=args.exclude,
        use_gitignore=not args.no_gitignore,
        workers=args.workers,
    )
    with FunctionStore(_db_path(args)) as store:
        result = scanner.scan(store)
        total = len(store)
    print(
        f"Scanned {result.files_scanned} files ({result.files_unchanged} unchanged, "
        f"{result.files_removed} removed): {result.functions} functions found, "
        f"{total} in store."
    )
    for lang, n in result.by_language.most_common():
        print(f"  {lang:<12} {n}")
    if result.files_with_syntax_errors:
        print(f"{len(result.files_with_syntax_errors)} files have syntax errors (still scanned).")
    for path, err in result.failures:
        print(f"failed: {path}: {err}", file=sys.stderr)
    return 1 if result.failures else 0


def cmd_stats(args: argparse.Namespace) -> int:
    with FunctionStore(_db_path(args)) as store:
        print(json.dumps(store.stats(), indent=2))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    with FunctionStore(_db_path(args)) as store:
        records = store.find(name=args.name, path=args.path, language=args.language)
    for r in records:
        if args.json:
            print(json.dumps(r.to_dict()))
        else:
            print(f"{r.id}  {r.path}:{r.start_line}-{r.end_line}  {r.kind:<11} {r.qualified_name}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    with FunctionStore(_db_path(args)) as store:
        r = store.get(args.id)
    if r is None:
        print(f"no function with id {args.id}", file=sys.stderr)
        return 1
    print(f"{r.qualified_name}  ({r.kind}, {r.language})  {r.path}:{r.start_line}-{r.end_line}")
    if r.description:
        print(f"\n{r.description}")
    print(f"\n{r.code}")
    return 0


def cmd_duplicates(args: argparse.Namespace) -> int:
    with FunctionStore(_db_path(args)) as store:
        groups = store.identical_bodies()
    for group in groups:
        print(f"{len(group)} identical bodies:")
        for r in group:
            print(f"  {r.id}  {r.path}:{r.start_line}  {r.qualified_name}")
    print(f"{len(groups)} groups.")
    return 0


def _llm(args: argparse.Namespace):
    from midhra.llm import LLMSettings, OpenAICompatibleLLM

    return OpenAICompatibleLLM(
        LLMSettings.from_env(
            model=args.model, base_url=args.base_url, requests_per_minute=args.rpm
        )
    )


def _index(args: argparse.Namespace):
    from midhra.index import VectorIndex

    return VectorIndex(_db_path(args).parent / "chroma", model_name=args.embed_model)


def cmd_describe(args: argparse.Namespace) -> int:
    from midhra.describe import describe_functions

    llm = _llm(args)
    with FunctionStore(_db_path(args)) as store:
        result = describe_functions(
            store,
            llm,
            workers=args.workers,
            limit=args.limit,
            on_progress=lambda d, n: print(f"\r{d}/{n}", end="", file=sys.stderr, flush=True),
        )
    print(f"\nDescribed {result.described} functions.", file=sys.stderr)
    for fid, err in result.failures[:20]:
        print(f"failed: {fid}: {err}", file=sys.stderr)
    return 1 if result.failures else 0


def cmd_embed(args: argparse.Namespace) -> int:
    with FunctionStore(_db_path(args)) as store:
        embedded, removed = _index(args).sync(store)
    print(f"Embedded {embedded} descriptions, removed {removed} stale vectors.")
    return 0


def cmd_pairs(args: argparse.Namespace) -> int:
    with FunctionStore(_db_path(args)) as store:
        index = _index(args)
        index.sync(store)
        pairs = index.candidate_pairs(
            store, threshold=args.threshold, include_judged=args.all
        )
    for p in pairs:
        print(
            f"{p.similarity:.3f}  {p.a.qualified_name} ({p.a.path}:{p.a.start_line})"
            f"  ~  {p.b.qualified_name} ({p.b.path}:{p.b.start_line})"
        )
    print(f"{len(pairs)} pairs.")
    return 0


def _git_dirty(root: str) -> bool:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(out.strip())


def cmd_run(args: argparse.Namespace) -> int:
    from midhra.agent import run

    if args.apply:
        if not args.test_cmd and not args.no_tests:
            print("--apply needs --test-cmd (or --no-tests to merge unverified).", file=sys.stderr)
            return 2
        if _git_dirty(args.root) and not args.allow_dirty:
            print("Uncommitted changes in the repo: commit or stash first, or pass "
                  "--allow-dirty.", file=sys.stderr)
            return 2
    llm = _llm(args)
    scanner = Scanner(args.root, exclude=args.exclude)
    with FunctionStore(_db_path(args)) as store:
        report = run(
            args.root,
            store,
            _index(args),
            llm,
            scanner=scanner,
            threshold=args.threshold,
            apply=args.apply,
            test_command=args.test_cmd,
            max_rounds=args.max_rounds,
            max_pairs=args.max_pairs,
            workers=args.workers,
            log=print,
        )
    if args.apply:
        print(f"Done: {report.merged} merges in {len(report.rounds)} rounds.")
    else:
        print("Dry run: nothing was changed. Pass --apply to merge.")
    return 0


def cmd_languages(args: argparse.Namespace) -> int:
    for spec in LANGUAGES:
        print(f"{spec.name:<12} {' '.join(spec.extensions)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="midhra", description="Find and fuse duplicate functions in a codebase."
    )
    sub = p.add_subparsers(dest="command", required=True)

    def with_store(sp: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sp.add_argument("root", nargs="?", default=".", help="codebase root (default: .)")
        sp.add_argument("--db", help=f"store file (default: ROOT/{DEFAULT_DB})")
        sp.add_argument("--embed-model", help="local Hugging Face embedding model "
                        "(default: $MIDHRA_EMBED_MODEL or BAAI/bge-small-en-v1.5)")
        return sp

    s = with_store(sub.add_parser("scan", help="scan the codebase into the function store"))
    s.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                   help="skip files matching GLOB (repeatable)")
    s.add_argument("--no-gitignore", action="store_true",
                   help="walk the tree instead of asking git which files to scan")
    s.add_argument("--workers", type=int, default=None, help="parser processes (default: CPUs)")
    s.set_defaults(func=cmd_scan)

    with_store(sub.add_parser("stats", help="summarize the store")).set_defaults(func=cmd_stats)

    s = with_store(sub.add_parser("list", help="list stored functions"))
    s.add_argument("--name", help="bare or qualified name")
    s.add_argument("--path", help="root-relative file path")
    s.add_argument("--language")
    s.add_argument("--json", action="store_true", help="one JSON record per line")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("show", help="print one function")
    s.add_argument("id")
    with_store(s)
    s.set_defaults(func=cmd_show)

    with_store(
        sub.add_parser("duplicates", help="list functions with textually identical bodies")
    ).set_defaults(func=cmd_duplicates)

    def with_llm(sp: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sp.add_argument("--model", help="model id (default: $MIDHRA_MODEL)")
        sp.add_argument("--base-url", help="OpenAI-compatible API URL (default: $MIDHRA_BASE_URL "
                        "or OpenRouter)")
        sp.add_argument("--rpm", type=float, help="max requests per minute (free tiers)")
        sp.add_argument("--workers", type=int, default=8, help="parallel LLM calls (default: 8)")
        return sp

    s = with_llm(with_store(sub.add_parser("describe", help="LLM-describe undescribed functions")))
    s.add_argument("--limit", type=int, help="describe at most N functions")
    s.set_defaults(func=cmd_describe)

    with_store(sub.add_parser("embed", help="embed descriptions into the vector index")
               ).set_defaults(func=cmd_embed)

    s = with_store(sub.add_parser("pairs", help="list candidate pairs of similar functions"))
    s.add_argument("--threshold", type=float, default=0.85)
    s.add_argument("--all", action="store_true", help="include pairs already judged")
    s.set_defaults(func=cmd_pairs)

    s = with_llm(with_store(sub.add_parser("run", help="the full loop: scan, describe, embed, "
                                            "judge and (with --apply) merge")))
    s.add_argument("--apply", action="store_true", help="change the code (default: dry run)")
    s.add_argument("--test-cmd", help="shell command that must pass after every merge")
    s.add_argument("--no-tests", action="store_true", help="allow --apply without --test-cmd")
    s.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes")
    s.add_argument("--threshold", type=float, default=0.85, help="cosine similarity (default 0.85)")
    s.add_argument("--max-rounds", type=int, default=10)
    s.add_argument("--max-pairs", type=int, default=50, help="pairs judged per round")
    s.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    s.set_defaults(func=cmd_run)

    sub.add_parser("languages", help="list supported languages").set_defaults(func=cmd_languages)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
