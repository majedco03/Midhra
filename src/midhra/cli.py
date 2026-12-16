"""The ``midhra`` command.

Five commands cover normal use, run from the repo you want to clean up:

    midhra init      set up the model and the test command, once per repo
    midhra key       add or check your API key
    midhra scan      find every function and describe it
    midhra find      list duplicate functions (changes nothing)
    midhra fix       merge duplicates, showing each change and asking first
    midhra status    what Midhra knows about this repo

or all of it in one go: ``midhra run``.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import os
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from midhra import __version__
from midhra.config import STATE_DIR, Config, ensure_gitignored, load_dotenv
from midhra.languages import LANGUAGES
from midhra.scanner import Scanner
from midhra.store import FunctionStore

console = Console(highlight=False)
err = Console(stderr=True, highlight=False)

DB_FILE = "midhra.db"
KEY_VARS = ("MIDHRA_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "qwen/qwen-2.5-coder-32b-instruct"),
    "ollama": ("http://localhost:11434/v1", "qwen2.5-coder:7b"),
}


class CliError(Exception):
    """A problem the user can fix; printed without a traceback."""


# -- shared helpers ----------------------------------------------------------


def _root(args: argparse.Namespace) -> Path:
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise CliError(f"{root} is not a folder")
    return root


def _config(args: argparse.Namespace) -> Config:
    cfg = Config.load(_root(args))
    for name in ("model", "base_url", "embed_model", "threshold", "prefilter", "workers",
                 "test_command",
                 "reasoning", "judge_model", "judge_reasoning"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    return cfg


def _store(root: Path) -> FunctionStore:
    return FunctionStore(root / STATE_DIR / DB_FILE)


@contextlib.contextmanager
def _tracked(root: Path, *llms):
    """The store, with this command's LLM usage added to its totals on the way out."""
    with _store(root) as store:
        try:
            yield store
        finally:
            for llm in {id(m): m for m in llms}.values():
                usage = getattr(llm, "usage", None)
                if usage:
                    store.add_usage(usage)
                for note in getattr(llm, "notes", ()):
                    console.print(f"[yellow]![/] {escape(note)}")


def _index(root: Path, cfg: Config):
    from midhra.index import VectorIndex

    return VectorIndex(root / STATE_DIR / "chroma", model_name=cfg.embed_model)


def _judge(cfg: Config, describer):
    """The pair judge: a decisions model when ``judge_model`` names one, else a chat model.

    Several decisions models, comma separated, share the pairs between them.
    """
    from midhra.decisions import (
        LOCAL_PREFIX,
        DecisionsJudge,
        JudgeLanes,
        LocalDecisionsJudge,
        is_decisions_model,
    )
    from midhra.llm import LLMSettings

    models = [m.strip() for m in (cfg.judge_model or "").split(",") if m.strip()]
    if len(models) == 1 and models[0].startswith(LOCAL_PREFIX):
        return LocalDecisionsJudge(models[0][len(LOCAL_PREFIX):], chat=describer)
    if not models or not all(is_decisions_model(m) for m in models):
        if len(models) > 1:
            raise CliError("Only decisions models can share the judging; "
                           "give one chat model as the judge.")
        return _llm(cfg, "judge")
    lanes = []
    for model in models:
        settings = LLMSettings.from_env(model=model,
                                        base_url=cfg.judge_base_url or cfg.base_url,
                                        max_concurrency=cfg.workers)
        if not settings.api_key and not cfg.judge_base_url:
            raise CliError("No API key found. Add one with [bold]midhra key[/].")
        # The describing model writes fused code for the pairs it calls fusable.
        lanes.append(DecisionsJudge(settings, chat=describer))
    return lanes[0] if len(lanes) == 1 else JudgeLanes(lanes)


def _llm(cfg: Config, role: str = "describe"):
    """The describing model, or with role="judge" the model that gives pair verdicts."""
    from midhra.llm import LLMError, LLMSettings, OpenAICompatibleLLM

    if not cfg.model:
        raise CliError("No model is set. Run [bold]midhra init[/] first, or pass --model.")
    model, reasoning = cfg.model, cfg.reasoning
    if role == "judge" and cfg.judge_model:
        model = cfg.judge_model
        reasoning = cfg.judge_reasoning or cfg.reasoning
    elif role == "judge" and cfg.judge_reasoning:
        reasoning = cfg.judge_reasoning
    settings = LLMSettings.from_env(
        model=model, base_url=cfg.base_url, requests_per_minute=cfg.requests_per_minute,
        reasoning=reasoning, max_concurrency=cfg.workers,
    )
    if "localhost" not in (settings.base_url or "") and not settings.api_key:
        raise CliError(
            "No API key found. Add one with [bold]midhra key[/]."
        )
    try:
        return OpenAICompatibleLLM(settings)
    except LLMError as exc:
        raise CliError(str(exc)) from None


def _test_map(root: Path, cfg: Config, store: FunctionStore, rebuild: bool = False):
    """The saved test map, built first (one full run under coverage) if missing."""
    from midhra.testscope import MAP_FILE, TestMap, TestScopeError, build_test_map

    path = root / STATE_DIR / MAP_FILE
    test_map = None if rebuild else TestMap.load(path)
    if test_map is not None:
        return test_map
    if not cfg.test_command:
        raise CliError("No test command is set. Run [bold]midhra init[/] or pass --test-cmd.")
    with console.status("Running the test suite once under coverage to map tests to "
                        "functions (only needed once)"):
        try:
            test_map = build_test_map(root, store, cfg.test_command, root / STATE_DIR,
                                      map_command=cfg.test_map_command)
        except TestScopeError as exc:
            raise CliError(str(exc)) from None
    test_map.save(path)
    console.print(f"[green]✓[/] Test map: {test_map.all_tests} tests across "
                  f"{len(test_map.tests)} functions")
    return test_map


def cmd_testmap(args: argparse.Namespace) -> int:
    root, cfg = _root(args), _config(args)
    with _store(root) as store:
        _scanner(root, cfg).scan(store)
        _test_map(root, cfg, store, rebuild=True)
    if not cfg.scoped_test_command:
        console.print("Set [bold]scoped_test_command[/] in .midhra/config.toml (the test command "
                      "with {tests} where the labels go) to use it.")
    return 0


def _scanner(root: Path, cfg: Config) -> Scanner:
    return Scanner(root, exclude=cfg.exclude)


def _where(fn) -> str:
    return f"{fn.path}:{fn.start_line}"


def _progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=err,
        transient=True,
    )


def _prepare(root: Path, cfg: Config, store: FunctionStore, index, llm) -> None:
    from midhra.agent import prepare

    start = time.monotonic()
    with _progress() as progress:
        task = progress.add_task("Scanning and describing functions", total=None)

        def on_describe(done: int, total: int) -> None:
            progress.update(task, description="Describing functions", completed=done, total=total)

        result = prepare(
            store, index, llm, _scanner(root, cfg), workers=cfg.workers, on_describe=on_describe
        )
    scan, described = result.scan, result.described
    parts = [f"{len(store)} functions"]
    if scan.files_scanned:
        parts.append(f"{scan.files_scanned} files scanned")
    if described.described:
        parts.append(f"{described.described} newly described")
    if result.embedded:
        parts.append(f"{result.embedded} embedded")
    console.print(f"[green]✓[/] {', '.join(parts)} [dim]({time.monotonic() - start:.0f}s)[/]")
    if described.failures:
        console.print(
            f"[yellow]![/] {len(described.failures)} functions could not be described "
            "and are left out this time. They are retried on the next run."
        )
        for fid, error in described.failures[:3]:
            fn = store.get(fid)
            console.print(f"  [dim]{_where(fn) if fn else fid}: {escape(error)}[/]")
    for path, error in scan.failures[:5]:
        console.print(f"[yellow]![/] could not read {path}: {escape(error)}")


def _git_dirty(root: Path) -> bool:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    # midhra init may have added its entries to .gitignore; that alone is fine.
    changed = [line[3:] for line in out.splitlines() if line.strip()]
    return any(path != ".gitignore" for path in changed)


def _guess_test_command(root: Path) -> str | None:
    if any((root / f).exists() for f in ("pyproject.toml", "pytest.ini", "setup.py", "tests")):
        return "python -m pytest -q"
    if (root / "package.json").exists():
        return "npm test"
    if (root / "go.mod").exists():
        return "go test ./..."
    if (root / "Cargo.toml").exists():
        return "cargo test"
    if (root / "pom.xml").exists():
        return "mvn -q test"
    if (root / "build.gradle").exists() or (root / "build.gradle.kts").exists():
        return "./gradlew test"
    return None


def _odd_key_names(root: Path) -> list[str]:
    """Variables in .env that look like an API key but under a name Midhra doesn't read."""
    from midhra.keys import KEY_VARS

    path = root / ".env"
    if not path.is_file():
        return []
    names = []
    for line in path.read_text().splitlines():
        name = line.split("=", 1)[0].replace("export ", "").strip() if "=" in line else ""
        if name and name not in KEY_VARS and any(w in name.lower() for w in ("api", "key", "token")):
            names.append(name)
    return names


def _key_flow(root: Path, cfg: Config, *, interactive: bool, key: str | None = None) -> bool:
    """Get a key (argument, a misnamed .env entry, or a hidden prompt), check it, save it."""
    from midhra.keys import check_key, env_var_for, mask, save_key

    var = env_var_for(cfg.base_url)
    if key is None and interactive:
        for name in _odd_key_names(root):
            value = os.environ.get(name, "")
            if value and Confirm.ask(
                f"Your .env has [bold]{name}[/] ({mask(value)}). Use it as your API key?",
                default=True,
            ):
                key = value
                break
    if key is None:
        if not interactive:
            raise CliError("No key given. Run [bold]midhra key[/] in a terminal, or pipe it in "
                           "with [bold]midhra key --stdin[/].")
        if "openrouter.ai" in (cfg.base_url or "openrouter.ai"):
            console.print("Get a key at [link=https://openrouter.ai/keys]openrouter.ai/keys[/].")
        key = Prompt.ask("Paste your API key [dim](hidden)[/]", password=True).strip()
    if not key:
        raise CliError("No key entered.")

    with err.status("Checking the key with the provider…"):
        ok, info = check_key(key, cfg.base_url)
    if ok is False:
        console.print(f"[red]✗[/] {info}. Nothing was saved.")
        return False
    path = save_key(root, var, key)
    status = "[green]✓ key works[/]" if ok else f"[yellow]! not checked[/] ({escape(info)})"
    console.print(f"{status}{f' [dim]({escape(info)})[/]' if ok and info else ''}")
    console.print(
        f"[green]✓[/] Saved {mask(key)} as [bold]{var}[/] in {path.name} "
        "[dim](only you can read it, and git ignores it)[/]"
    )
    return True


# -- commands ----------------------------------------------------------------


def cmd_key(args: argparse.Namespace) -> int:
    from midhra.keys import check_key, current_key, mask, remove_key

    root = _root(args)
    cfg = _config(args)
    if args.remove:
        removed = remove_key(root)
        console.print(f"[green]✓[/] Removed {', '.join(removed)} from .env" if removed
                      else "No key in .env.")
        return 0
    if args.check:
        found = current_key()
        if found is None:
            raise CliError("No API key found. Add one with [bold]midhra key[/].")
        var, value = found
        with err.status("Checking the key with the provider…"):
            ok, info = check_key(value, cfg.base_url)
        label = {True: "[green]✓ works[/]", False: "[red]✗ rejected[/]",
                 None: "[yellow]! could not check[/]"}[ok]
        console.print(f"{var} {mask(value)}: {label}{f' ({escape(info)})' if info else ''}")
        return 1 if ok is False else 0
    key = sys.stdin.readline().strip() if args.stdin else None
    return 0 if _key_flow(root, cfg, interactive=sys.stdin.isatty() and not args.stdin,
                          key=key) else 1



def cmd_init(args: argparse.Namespace) -> int:
    root = _root(args)
    cfg = Config.load(root)
    interactive = not args.yes and sys.stdin.isatty()
    console.print(Panel.fit(f"Setting up Midhra in [bold]{root}[/]", border_style="cyan"))

    provider = args.provider
    if provider is None and args.base_url is None and interactive:
        provider = Prompt.ask(
            "Which model provider?", choices=["openrouter", "ollama", "other"], default="openrouter"
        )
    provider = provider or ("other" if args.base_url else "openrouter")
    base_url, model_hint = PROVIDERS.get(provider, (None, None))
    cfg.base_url = args.base_url or base_url or cfg.base_url
    if cfg.base_url is None and interactive:
        cfg.base_url = Prompt.ask("API base URL (OpenAI-compatible)")
    if args.model:
        cfg.model = args.model
    elif interactive:
        cfg.model = Prompt.ask("Model", default=cfg.model or model_hint)
    else:
        cfg.model = cfg.model or model_hint

    if provider != "ollama" and "localhost" not in (cfg.base_url or ""):
        if any(os.environ.get(v) for v in KEY_VARS):
            console.print("[green]✓[/] API key found")
        elif interactive:
            _key_flow(root, cfg, interactive=True)
        else:
            console.print("[yellow]![/] No API key yet. Add one with [bold]midhra key[/].")

    guess = _guess_test_command(root)
    if args.test_cmd:
        cfg.test_command = args.test_cmd
    elif interactive:
        cfg.test_command = (
            Prompt.ask("Command that runs your tests", default=cfg.test_command or guess or "")
            or None
        )
    else:
        cfg.test_command = cfg.test_command or guess
    if args.embed_model:
        cfg.embed_model = args.embed_model

    path = cfg.save(root)
    added = ensure_gitignored(root)
    console.print(f"[green]✓[/] Saved {path.relative_to(root)}")
    if added:
        console.print(f"[green]✓[/] Added {', '.join(added)} to .gitignore")
    _print_settings(cfg)
    console.print("\nNext: [bold]midhra scan[/], then [bold]midhra find[/].")
    return 0


def _print_settings(cfg: Config) -> None:
    from midhra.index import embed_model_name
    from midhra.llm import DEFAULT_BASE_URL

    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("Model", cfg.model or "[red]not set[/]")
    t.add_row("API", cfg.base_url or DEFAULT_BASE_URL)
    has_key = any(os.environ.get(v) for v in KEY_VARS)
    t.add_row("API key", "[green]found[/]" if has_key else "[yellow]not found[/]")
    t.add_row("Embeddings", f"{embed_model_name(cfg.embed_model)} [dim](local)[/]")
    t.add_row("Tests", cfg.test_command or "[yellow]not set[/]")
    t.add_row("Threshold", f"{cfg.threshold}")
    console.print(t)


def cmd_scan(args: argparse.Namespace) -> int:
    root, cfg = _root(args), _config(args)
    llm = _llm(cfg)
    with _tracked(root, llm) as store:
        _prepare(root, cfg, store, _index(root, cfg), llm)
        stats = store.stats()
    langs = ", ".join(f"{lang} {n}" for lang, n in stats["by_language"].items())
    if langs:
        console.print(f"  [dim]{langs}[/]")
    console.print("Next: [bold]midhra find[/] lists duplicates.")
    return 0


def cmd_find(args: argparse.Namespace) -> int:
    from midhra.agent import find_duplicates
    from midhra.judge import DIFFERENT

    root, cfg = _root(args), _config(args)
    llm = _llm(cfg)
    judge = _judge(cfg, llm)
    with _tracked(root, llm, judge) as store:
        index = _index(root, cfg)
        _prepare(root, cfg, store, index, llm)
        with _progress() as progress:
            task = progress.add_task("Comparing similar functions", total=None)

            def on_batch(done: int, left: int) -> None:
                progress.update(task, completed=done, total=done + left)

            findings = find_duplicates(
                store, index, judge, threshold=cfg.threshold, batch_size=args.batch_size,
                max_pairs=args.max_pairs, workers=cfg.workers, prefilter=cfg.prefilter,
                on_batch=on_batch,
                on_judged=lambda _j: progress.advance(task),
            )

    if not findings.judgments:
        extra = (f" ({findings.skipped} similar pairs can't be rewritten safely, so they were "
                 "skipped)") if findings.skipped else ""
        if findings.filtered:
            extra += (f" ({findings.filtered} similar pairs are written too differently to "
                      "merge, so they were skipped)")
        console.print(f"[green]✓[/] Nothing to merge above {cfg.threshold} similarity.{extra}")
        return 0

    table = Table(title="Similar functions", title_justify="left", expand=True)
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("Sim", justify="right", no_wrap=True)
    table.add_column("Verdict", no_wrap=True)
    table.add_column("Keep")
    table.add_column("Remove")
    table.add_column("Why", ratio=2)
    styles = {"identical": "bold green", "fusable": "bold cyan", DIFFERENT: "dim"}
    shown = 0
    for i, j in enumerate(findings.judgments, 1):
        if j.verdict == DIFFERENT and j.error is None and not args.all:
            continue
        shown += 1
        if j.error or j.verdict == DIFFERENT:
            first, second = j.pair.a, j.pair.b
        else:
            first, second = j.keep, j.remove
        table.add_row(
            str(i),
            f"{j.pair.similarity:.2f}",
            "[red]error[/]" if j.error else f"[{styles[j.verdict]}]{j.verdict}[/]",
            f"{first.qualified_name}\n[dim]{_where(first)}[/]",
            f"{second.qualified_name}\n[dim]{_where(second)}[/]",
            escape(j.error or j.reason),
        )
    accepted = len(findings.accepted)
    different = sum(1 for j in findings.judgments if j.verdict == DIFFERENT and not j.error)
    errors = sum(1 for j in findings.judgments if j.error)
    if shown:
        console.print(table)
    summary = f"[bold]{accepted}[/] can be merged, {different} are different"
    if errors:
        summary += f", {errors} could not be judged (retried next run)"
    if findings.skipped:
        summary += (f", {findings.skipped} skipped without a model call because they "
                    "could not be rewritten safely")
    if findings.filtered:
        summary += (f", {findings.filtered} skipped without a model call because their code "
                    "is written too differently")
    if different and not args.all:
        summary += " [dim](--all shows every pair)[/]"
    console.print(summary + ".")
    if accepted:
        console.print("Next: [bold]midhra fix[/] shows each change and asks before applying it.")
    return 0


def _show_merge(root: Path, j, plan, number: int) -> None:
    from midhra.fuse import preview

    if plan.mode == "shared-body":
        title = (
            f"[bold]{number}.[/] share one body: [bold green]{j.keep.qualified_name}[/] "
            f"[dim]({_where(j.keep)})[/] and [bold green]{j.remove.qualified_name}[/] "
            f"[dim]({_where(j.remove)})[/]"
        )
    else:
        title = (
            f"[bold]{number}.[/] keep [bold green]{j.keep.qualified_name}[/] "
            f"[dim]({_where(j.keep)})[/], remove [bold red]{j.remove.qualified_name}[/] "
            f"[dim]({_where(j.remove)})[/]"
        )
    console.print(
        Panel(f"[bold]{j.verdict}[/]: {escape(j.reason)}", title=title, title_align="left",
              border_style="cyan")
    )
    for path, before, after in preview(root, plan):
        diff = "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True), after.splitlines(keepends=True),
                fromfile=f"a/{path}", tofile=f"b/{path}", n=2,
            )
        )
        console.print(Syntax(diff, "diff", theme="ansi_dark", background_color="default"))


def cmd_fix(args: argparse.Namespace) -> int:
    from midhra.agent import ALL, NO, QUIT, YES, fix

    root, cfg = _root(args), _config(args)
    if not cfg.test_command and not args.no_tests:
        raise CliError(
            "No test command is set, so merges can't be checked. Set one with "
            "[bold]midhra init[/] or --test-cmd, or pass --no-tests to merge unchecked."
        )
    if _git_dirty(root) and not args.allow_dirty:
        raise CliError(
            "This repo has uncommitted changes. Commit or stash them first, so Midhra's "
            "changes are one clean diff to review (or pass --allow-dirty)."
        )
    llm = _llm(cfg)
    judge = _judge(cfg, llm)
    interactive = not args.yes and sys.stdin.isatty()
    if not interactive and not args.yes:
        raise CliError("fix asks before each merge. Pass --yes to merge without asking.")
    counter = [0]

    def confirm(j, plan) -> str:
        counter[0] += 1
        _show_merge(root, j, plan, counter[0])
        if not interactive:
            return YES
        answer = Prompt.ask(
            "Apply this merge? [bold]y[/]es, [bold]n[/]o, [bold]a[/]ll remaining, [bold]q[/]uit",
            choices=["y", "n", "a", "q"], default="y", show_choices=False,
        )
        return {"y": YES, "n": NO, "a": ALL, "q": QUIT}[answer]

    tested = "tests passed" if cfg.test_command and not args.no_tests else "not tested"

    def on_event(event) -> None:
        j = event.judgment
        from midhra.fuse import is_shared_body

        if is_shared_body(j.keep, j.remove):
            name = f"{j.remove.qualified_name} + {j.keep.qualified_name}"
        else:
            name = f"{j.remove.qualified_name} → {j.keep.qualified_name}"
        if event.outcome == "merged":
            console.print(f"[green]✓ merged[/] {name} [dim]({escape(event.detail)}; {tested})[/]")
        elif event.outcome == "declined":
            console.print(f"[dim]– skipped {name}[/]")
        elif event.outcome == "tests-failed":
            console.print(f"[red]✗ tests failed[/] after merging {name}; every file was restored.")
            tail = "\n".join(event.detail.strip().splitlines()[-8:])
            console.print(Panel(escape(tail), border_style="red", title="test output"))
        elif event.outcome == "syntax-error":
            console.print(f"[red]✗ {escape(event.detail)}[/]; every file was restored.")
        else:
            console.print(f"[yellow]! not merged[/] {name}: {escape(event.detail)}")

    def on_round(number: int, findings) -> None:
        if findings.accepted:
            console.print(
                f"\n[bold]Round {number}[/]: {len(findings.accepted)} pair(s) to merge"
            )

    with _tracked(root, llm, judge) as store:
        index = _index(root, cfg)
        _prepare(root, cfg, store, index, llm)
        test_command = None if args.no_tests else cfg.test_command
        test_map = None
        if test_command and cfg.scoped_test_command and not args.full_tests:
            test_map = _test_map(root, cfg, store)
        report = fix(
            root, store, index, llm, _scanner(root, cfg),
            threshold=cfg.threshold,
            test_command=test_command,
            test_batch=args.test_batch,
            max_rounds=args.max_rounds, batch_size=args.batch_size, max_pairs=args.max_pairs,
            workers=cfg.workers,
            confirm=confirm, on_event=on_event, on_round=on_round, judge_llm=judge,
            test_map=test_map, scoped_test_command=cfg.scoped_test_command if test_map else None,
            prefilter=cfg.prefilter,
        )

    if report.test_runs:
        line = f"{report.test_runs} test run(s)"
        if report.scoped_runs:
            line += f", {report.scoped_runs} of them scoped to the changed functions"
        console.print(f"[dim]{line}.[/]")
    if report.final_check is True:
        console.print("[green]✓[/] The full test suite passed on the final result.")
    elif report.final_check is False:
        console.print("[yellow]![/] The full suite failed at the end, so every merge was "
                      "undone and replayed with the full suite.")
    if report.stopped:
        console.print("Stopped. Run [bold]midhra fix[/] again to pick up where you left off.")
    if report.merged:
        console.print(
            f"\n[bold green]{report.merged} merge(s) applied.[/] Review them with "
            "[bold]git diff[/], then commit."
        )
    elif report.events and not report.stopped:
        console.print("No merges were applied.")
    elif not report.stopped:
        console.print("[green]✓[/] Nothing left to merge.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Everything at once: set up if needed, scan, find, then fix."""
    root = _root(args)
    cfg = _config(args)
    if not cfg.model or (not cfg.test_command and not args.no_tests and not args.dry_run):
        if args.yes or not sys.stdin.isatty():
            missing = "a model" if not cfg.model else "a test command"
            raise CliError(
                f"This repo has no {missing} yet. Run [bold]midhra init[/] once, or pass "
                "--model / --test-cmd."
            )
        console.print("First run in this repo, so let's set it up.\n")
        init_args = argparse.Namespace(
            root=args.root, yes=False, provider=None, model=args.model, base_url=args.base_url,
            embed_model=args.embed_model, test_cmd=args.test_command,
        )
        cmd_init(init_args)
        console.print()
    if not args.dry_run and _git_dirty(root) and not args.allow_dirty:
        raise CliError(
            "This repo has uncommitted changes. Commit or stash them first, so Midhra's "
            "changes are one clean diff to review (or pass --allow-dirty or --dry-run)."
        )
    console.print(Panel.fit("[bold]1/2[/] Scanning, describing and comparing functions",
                            border_style="cyan"))
    find_args = argparse.Namespace(**{**vars(args), "all": False})
    cmd_find(find_args)
    if args.dry_run:
        return 0
    console.print()
    console.print(Panel.fit("[bold]2/2[/] Merging duplicates", border_style="cyan"))
    return cmd_fix(args)


def cmd_report(args: argparse.Namespace) -> int:
    """Before/after numbers: the code at a git ref (default HEAD) vs the working tree."""
    import json as jsonlib

    from midhra.fuse import run_tests
    from midhra.metrics import measure, snapshot

    root, cfg = _root(args), _config(args)
    try:
        base_dir = snapshot(root, args.base)
    except Exception as exc:  # not a git repo, bad ref
        raise CliError(f"Could not read the code at {args.base!r}: {exc}") from None
    with base_dir, _progress() as progress:
        progress.add_task(f"Measuring the code at {args.base}", total=None)
        before = measure(base_dir.name, exclude=cfg.exclude, use_gitignore=False)
        progress.add_task("Measuring the working tree", total=None)
        after = measure(root, exclude=cfg.exclude, use_gitignore=False)
        tests = None
        if args.tests:
            if not cfg.test_command:
                raise CliError("--tests needs a test command (midhra init or --test-cmd).")
            progress.add_task("Running the tests on both versions", total=None)
            results = {}
            for label, where in (("before", base_dir.name), ("after", str(root))):
                start = time.monotonic()
                ok, output = run_tests(where, cfg.test_command)
                results[label] = {"passed": ok, "seconds": round(time.monotonic() - start, 1),
                                  "tail": output.strip().splitlines()[-3:]}
            tests = results

    merges: dict[str, int] = {}
    usage: dict[str, float] = {}
    examples: list[dict] = []
    db = root / STATE_DIR / DB_FILE
    if db.exists():
        with _store(root) as store:
            usage = store.usage()
            for j in store.judgments():
                outcome = j["outcome"]
                if outcome == "merged" and j["detail"].startswith("both methods now call"):
                    outcome = "merged (shared body)"
                merges[outcome] = merges.get(outcome, 0) + 1
                if j["outcome"] == "merged" and len(examples) < 5:
                    examples.append({"detail": j["detail"], "verdict": j["verdict"]})

    rows = [
        ("Code lines", before.code_lines, after.code_lines, "fewer is better"),
        ("Functions", before.functions, after.functions, ""),
        ("Duplicated lines", before.duplicated_lines, after.duplicated_lines,
         f"runs of ≥{50} identical tokens"),
        ("Duplication", f"{before.duplication_pct:.2f}%", f"{after.duplication_pct:.2f}%", ""),
        ("Duplicate blocks", before.duplicate_blocks, after.duplicate_blocks, ""),
        ("Exact-duplicate functions", before.exact_duplicate_functions,
         after.exact_duplicate_functions, "identical bodies"),
        ("Avg function length", f"{before.avg_function_lines:.1f}",
         f"{after.avg_function_lines:.1f}", "lines"),
        ("Total complexity", before.complexity_total, after.complexity_total, "cyclomatic"),
    ]
    t = Table(title=f"Midhra report: {args.base} → working tree", title_justify="left")
    for col in ("Metric", "Before", "After", "Change", ""):
        t.add_column(col, justify="right" if col in ("Before", "After", "Change") else "left")

    def change(b, a) -> str:
        if isinstance(b, str):
            bv, av = float(b.rstrip("%")), float(a.rstrip("%"))
            d = av - bv
            return f"{d:+.2f}{'%' if b.endswith('%') else ''}"
        d = a - b
        pct = f" ({100 * d / b:+.1f}%)" if b else ""
        return f"{d:+,}{pct}"

    for name, b, a, note in rows:
        t.add_row(name, f"{b:,}" if isinstance(b, int) else b,
                  f"{a:,}" if isinstance(a, int) else a, change(b, a), f"[dim]{note}[/]")
    console.print(t)
    if merges:
        console.print("Pairs: " + ", ".join(f"{n} {k}" for k, n in sorted(merges.items())))
    if usage:
        cost = f", ${usage.get('cost', 0):.2f}" if usage.get("cost") else ""
        console.print(
            f"LLM usage: {int(usage.get('calls', 0)):,} calls, "
            f"{int(usage.get('prompt_tokens', 0)):,} prompt + "
            f"{int(usage.get('completion_tokens', 0)):,} completion tokens{cost}"
        )
    if tests:
        for label in ("before", "after"):
            r = tests[label]
            mark = "[green]pass[/]" if r["passed"] else "[red]FAIL[/]"
            console.print(f"Tests {label}: {mark} in {r['seconds']}s")

    data = {"base": args.base, "before": before.to_dict(), "after": after.to_dict(),
            "pairs": merges, "usage": usage, "tests": tests}
    if args.json:
        Path(args.json).write_text(jsonlib.dumps(data, indent=2))
        console.print(f"[green]✓[/] Wrote {args.json}")
    if args.markdown:
        md = [f"# Midhra report: `{args.base}` → working tree", "",
              "| Metric | Before | After | Change |", "| --- | ---: | ---: | ---: |"]
        for name, b, a, _ in rows:
            bs = f"{b:,}" if isinstance(b, int) else b
            as_ = f"{a:,}" if isinstance(a, int) else a
            md.append(f"| {name} | {bs} | {as_} | {change(b, a)} |")
        if merges:
            md += ["", "Pairs: " + ", ".join(f"{n} {k}" for k, n in sorted(merges.items()))]
        if usage:
            md += ["", f"LLM usage: {int(usage.get('calls', 0)):,} calls, "
                   f"{int(usage.get('prompt_tokens', 0)) + int(usage.get('completion_tokens', 0)):,}"
                   f" tokens" + (f", ${usage['cost']:.2f}" if usage.get("cost") else "")]
        if tests:
            md += ["", *(f"Tests {k}: {'pass' if v['passed'] else 'FAIL'} in {v['seconds']}s"
                         for k, v in tests.items())]
        Path(args.markdown).write_text("\n".join(md) + "\n")
        console.print(f"[green]✓[/] Wrote {args.markdown}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    root = _root(args)
    cfg = _config(args)
    _print_settings(cfg)
    if not (root / STATE_DIR / DB_FILE).exists():
        console.print("\nNo scan yet. Run [bold]midhra scan[/].")
        return 0
    with _store(root) as store:
        stats = store.stats()
        judgments = store.judgments()
    console.print()
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("Files", str(stats["files"]))
    t.add_row("Functions", str(stats["functions"]))
    t.add_row("Described", f"{stats['described']} of {stats['functions']}")
    labels = {
        "merged": "merged", "proposed": "ready to merge", "kept-apart": "different", "declined": "skipped by you",
        "refused": "not safe to rewrite", "tests-failed": "failed the tests",
        "syntax-error": "broke the syntax", "unmergeable": "can't be rewritten safely",
    }
    outcomes: dict[str, int] = {}
    for j in judgments:
        outcomes[j["outcome"]] = outcomes.get(j["outcome"], 0) + 1
    if outcomes:
        t.add_row("Pairs judged", ", ".join(f"{n} {labels.get(k, k)}" for k, n in outcomes.items()))
    t.add_row("Languages", ", ".join(f"{k} {v}" for k, v in stats["by_language"].items()))
    console.print(t)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    root = _root(args)
    with _store(root) as store:
        records = store.find(name=args.name, path=args.path, language=args.language)
    t = Table(box=None, padding=(0, 2))
    for col in ("id", "where", "kind", "name"):
        t.add_column(col, style="dim" if col == "id" else None)
    for r in records:
        t.add_row(r.id, _where(r), r.kind, r.qualified_name)
    console.print(t)
    console.print(f"[dim]{len(records)} functions[/]")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    root = _root(args)
    with _store(root) as store:
        r = store.get(args.id)
    if r is None:
        raise CliError(f"No function with id {args.id}. [bold]midhra list[/] shows ids.")
    console.print(f"[bold]{r.qualified_name}[/] [dim]{r.kind}, {_where(r)}[/]")
    if r.description:
        console.print(escape(r.description))
    console.print(Syntax(r.code, r.language, line_numbers=True, start_line=r.start_line))
    return 0


def cmd_languages(args: argparse.Namespace) -> int:
    for spec in LANGUAGES:
        console.print(f"{spec.name:<12} [dim]{' '.join(spec.extensions)}[/]")
    return 0


# -- parser ------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="midhra",
        description="Find functions that do the same thing, and merge them.",
        epilog="Quickest start: midhra run (it sets itself up the first time). "
        "Step by step: midhra init, scan, find, fix.",
    )
    p.add_argument("--version", action="version", version=f"midhra {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def cmd(name: str, help: str, func) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help, description=help[0].upper() + help[1:] + ".")
        sp.add_argument("root", nargs="?", default=".", help="the repo (default: current folder)")
        sp.set_defaults(func=func)
        return sp

    def model_opts(sp: argparse.ArgumentParser) -> None:
        g = sp.add_argument_group("model overrides (normally set by midhra init)")
        g.add_argument("--model", help="model id")
        g.add_argument("--base-url", help="OpenAI-compatible API URL")
        g.add_argument("--embed-model", help="local Hugging Face embedding model")
        g.add_argument("--workers", type=int,
                       help="parallel LLM calls (default 32; lowered automatically on rate limits)")
        g.add_argument("--judge-model",
                       help="fast decision model for pair verdicts (default: --model); "
                            "several decisions models, comma separated, share the pairs")
        g.add_argument("--judge-reasoning", choices=["off", "low", "medium", "high"],
                       help="thinking effort for the judge model (default: --reasoning)")
        g.add_argument("--reasoning", choices=["off", "low", "medium", "high"],
                       help="thinking effort for reasoning models; off is much faster")

    def pair_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--threshold", type=float,
                        help="how similar two functions must be to compare them (default 0.85)")
        sp.add_argument("--prefilter", type=float,
                        help="skip pairs whose code is written less alike than this, "
                             "0 to 1, without a model call (default 0.5; 0 judges all)")
        sp.add_argument("--batch-size", type=int, default=50,
                        help="pairs sent to the model at a time (default 50)")
        sp.add_argument("--max-pairs", type=int, default=None,
                        help="budget guard: judge at most N new pairs per round "
                        "(default: all pairs above the threshold)")

    s = cmd("init", "set up the model and the test command for this repo", cmd_init)
    s.add_argument("--provider", choices=["openrouter", "ollama", "other"])
    s.add_argument("--model")
    s.add_argument("--base-url")
    s.add_argument("--embed-model")
    s.add_argument("--test-cmd", help="command that runs the tests")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask; use flags and defaults")

    model_opts(cmd("scan", "find every function and describe it", cmd_scan))

    s = cmd("find", "list duplicate functions (changes nothing)", cmd_find)
    pair_opts(s)
    s.add_argument("--all", action="store_true", help="also show pairs judged different")
    model_opts(s)

    s = cmd("fix", "merge duplicates, showing each change and asking first", cmd_fix)
    pair_opts(s)
    s.add_argument("--test-cmd", dest="test_command", help="override the test command")
    s.add_argument("-y", "--yes", action="store_true", help="apply every safe merge without asking")
    s.add_argument("--no-tests", action="store_true", help="merge without running tests")
    s.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    s.add_argument("--max-rounds", type=int, default=10, help="stop after N rounds (default 10)")
    s.add_argument("--test-batch", type=int, default=1, metavar="N",
                   help="run the tests once per N merges and bisect failures (default 1: after each)")
    s.add_argument("--full-tests", action="store_true",
                   help="run the whole suite for every batch, even if scoped tests are set up")
    model_opts(s)

    s = cmd("run", "do everything at once: set up if needed, scan, find and fix", cmd_run)
    pair_opts(s)
    s.add_argument("--test-cmd", dest="test_command", help="override the test command")
    s.add_argument("-y", "--yes", action="store_true", help="apply every safe merge without asking")
    s.add_argument("--dry-run", action="store_true", help="stop after listing duplicates")
    s.add_argument("--no-tests", action="store_true", help="merge without running tests")
    s.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    s.add_argument("--max-rounds", type=int, default=10, help="stop after N rounds (default 10)")
    s.add_argument("--test-batch", type=int, default=1, metavar="N",
                   help="run the tests once per N merges and bisect failures (default 1: after each)")
    s.add_argument("--full-tests", action="store_true",
                   help="run the whole suite for every batch, even if scoped tests are set up")
    model_opts(s)

    s = cmd("testmap", "run the tests once under coverage to learn which tests cover what",
            cmd_testmap)
    s.add_argument("--test-cmd", dest="test_command", help="override the test command")

    s = cmd("report", "before/after numbers: duplication, size, complexity, cost", cmd_report)
    s.add_argument("--base", default="HEAD",
                   help="git ref with the code before Midhra (default: HEAD, the last commit)")
    s.add_argument("--tests", action="store_true", help="also run the tests on both versions")
    s.add_argument("--test-cmd", dest="test_command", help="override the test command")
    s.add_argument("--markdown", metavar="FILE", help="also write the report as Markdown")
    s.add_argument("--json", metavar="FILE", help="also write the numbers as JSON")

    s = cmd("key", "add or check your API key (saved privately in .env)", cmd_key)
    s.add_argument("--check", action="store_true", help="check the saved key works")
    s.add_argument("--remove", action="store_true", help="delete the key from .env")
    s.add_argument("--stdin", action="store_true", help="read the key from standard input")
    s.add_argument("--base-url", help="the provider's API URL (default: from midhra init)")

    cmd("status", "show settings and what Midhra knows about this repo", cmd_status)

    s = cmd("list", "list the functions found", cmd_list)
    s.add_argument("--name")
    s.add_argument("--path")
    s.add_argument("--language")

    s = sub.add_parser("show", help="print one function", description="Print one function.")
    s.add_argument("id")
    s.add_argument("root", nargs="?", default=".")
    s.set_defaults(func=cmd_show)

    sub.add_parser("languages", help="list supported languages").set_defaults(func=cmd_languages)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except CliError as exc:
        err.print(f"[red]Error:[/] {exc}")
        return 2
    except KeyboardInterrupt:
        err.print("\nStopped.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
