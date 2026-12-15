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

    sub.add_parser("languages", help="list supported languages").set_defaults(func=cmd_languages)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
