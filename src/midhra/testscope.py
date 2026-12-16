"""Scoped tests: run only the tests that exercise the code a merge changed.

Most of a large suite never touches a given function, so running all of it
after every batch of merges wastes most of the time. Midhra runs the suite
once under coverage.py with one coverage context per test, which records for
every line which tests executed it. From that it keeps, per stored function,
the tests that ran any of its lines. A batch of merges then runs only the
tests that cover the functions it edited, and the full suite runs once at the
end as the final proof.

Two runners are understood out of the box:

- unittest-style runners (``python -m unittest``, Django's ``runtests.py``),
  whose test labels are dotted names such as ``basic.tests.ModelTest.test_x``;
- pytest, whose node ids are ``path/to/test_x.py::Class::test_x``.

The scoped command is the test command with ``{tests}`` where the test labels
go, for example ``python tests/runtests.py {tests}`` or ``pytest {tests}``.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from midhra.config import test_env
from midhra.store import FunctionStore

MAP_FILE = "testmap.json"
COVERAGE_DIR = "coverage"

_RCFILE = """\
[run]
dynamic_context = test_function
parallel = true
concurrency = multiprocessing, thread
patch = subprocess
data_file = {data_file}
source = {source}
"""


class TestScopeError(RuntimeError):
    pass


@dataclass
class TestMap:
    """function id -> the tests that ran at least one of its lines."""

    __test__ = False  # not a pytest test class

    tests: dict[str, list[str]] = field(default_factory=dict)
    all_tests: int = 0

    def select(self, function_ids: list[str] | set[str]) -> set[str]:
        out: set[str] = set()
        for fid in function_ids:
            out.update(self.tests.get(fid, ()))
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"all_tests": self.all_tests, "tests": self.tests}))

    @classmethod
    def load(cls, path: Path) -> TestMap | None:
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        return cls(tests=data.get("tests", {}), all_tests=data.get("all_tests", 0))


def test_interpreter(test_command: str) -> str:
    """The Python that runs the project's tests (not Midhra's own).

    The suite needs the project's dependencies, so coverage must run inside the
    same environment: the command's own ``python``, or the Python next to its
    ``pytest`` script.
    """
    _, _, rest = test_command.rpartition("&&")
    words = shlex.split(rest)
    if not words:
        raise TestScopeError("the test command is empty")
    head = os.path.basename(words[0])
    if head.startswith("python"):
        return words[0]
    if head in ("pytest", "py.test"):
        script = words[0] if os.sep in words[0] else (shutil.which(words[0]) or "")
        if script:
            for name in ("python", "python3"):
                candidate = Path(script).resolve().parent / name
                if candidate.exists():
                    return str(candidate)
            first = Path(script).read_text(errors="replace").splitlines()[:1]
            if first and first[0].startswith("#!"):
                return first[0][2:].strip().split()[0]
        return "python3"
    raise TestScopeError(
        f"don't know how to run {words[0]!r} under coverage; set test_map_command "
        "to a command that writes per-test coverage contexts"
    )


def coverage_command(test_command: str, rcfile: Path) -> str:
    """The test command, run under coverage.py with the given rcfile.

    ``python x.py ...``, ``python -m mod ...`` and ``pytest ...`` are rewritten,
    keeping the project's own interpreter; a leading ``cd dir &&`` is kept.
    Anything else raises, and the user can give a coverage command of their own.
    """
    prefix, _, rest = test_command.rpartition("&&")
    prefix = prefix + "&& " if prefix else ""
    words = shlex.split(rest)
    python = test_interpreter(test_command)
    cov = f"{shlex.quote(python)} -m coverage run --rcfile={shlex.quote(str(rcfile))}"
    head = os.path.basename(words[0])
    tail = words[1:] if head.startswith("python") else ["-m", "pytest", *words[1:]]
    return prefix + cov + " " + " ".join(shlex.quote(w) for w in tail)


def build_test_map(
    root: str | Path,
    store: FunctionStore,
    test_command: str,
    state_dir: str | Path,
    *,
    map_command: str | None = None,
    timeout: float = 4 * 3600,
) -> TestMap:
    """Run the suite once under coverage and map every function to its tests."""
    try:
        import coverage  # noqa: F401
    except ImportError:  # pragma: no cover - coverage is a dependency
        raise TestScopeError("scoped tests need coverage.py: pip install coverage") from None
    root = Path(root).resolve()
    state_dir = Path(state_dir).resolve()
    cov_dir = state_dir / COVERAGE_DIR
    shutil.rmtree(cov_dir, ignore_errors=True)
    cov_dir.mkdir(parents=True)
    data_file = cov_dir / ".coverage"
    rcfile = cov_dir / "coveragerc"
    rcfile.write_text(_RCFILE.format(data_file=data_file, source=root))
    command = map_command or coverage_command(test_command, rcfile)
    python = sys.executable
    if not map_command:
        python = test_interpreter(test_command)
        check = subprocess.run(
            f"{test_command.rpartition('&&')[0] + '&&' if '&&' in test_command else ''} "
            f"{shlex.quote(python)} -c 'import coverage'",
            shell=True, cwd=root, env=test_env(), capture_output=True, text=True,
        )
        if check.returncode != 0:
            raise TestScopeError(
                f"coverage.py is not installed where the tests run ({python}). Install it "
                f"there first: {python} -m pip install 'coverage>=7.10'"
            )
    # The project's tests never see the model API key.
    env = {**test_env(), "COVERAGE_PROCESS_START": str(rcfile), "COVERAGE_RCFILE": str(rcfile)}
    proc = subprocess.run(command, shell=True, cwd=root, env=env, capture_output=True,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-2000:]
        raise TestScopeError(f"the test suite failed under coverage, so no map was made:\n{tail}")
    combine = subprocess.run(
        [sys.executable, "-m", "coverage", "combine", f"--rcfile={rcfile}", "--keep", "-q"],
        cwd=root, env=env, capture_output=True, text=True,
    )
    if combine.returncode != 0 and not data_file.exists():
        raise TestScopeError(f"coverage combine failed: {combine.stderr[-1000:]}")
    return map_from_coverage(root, store, data_file)


def map_from_coverage(root: str | Path, store: FunctionStore, data_file: str | Path) -> TestMap:
    from coverage import CoverageData

    root = Path(root).resolve()
    data = CoverageData(basename=str(data_file))
    data.read()
    tests: dict[str, set[str]] = {}
    every: set[str] = set()
    for measured in data.measured_files():
        try:
            rel = Path(measured).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        fns = store.find(path=rel)
        if not fns:
            continue
        by_line = data.contexts_by_lineno(measured)
        for fn in fns:
            names: set[str] = set()
            for line in range(fn.start_line, fn.end_line + 1):
                names.update(c for c in by_line.get(line, ()) if c)
            if names:
                tests.setdefault(fn.id, set()).update(names)
                every.update(names)
    return TestMap({k: sorted(v) for k, v in tests.items()}, len(every))


def uses_pytest(command: str) -> bool:
    """Whether the command runs pytest (``pytest ...`` or ``python -m pytest ...``)."""
    try:
        words = shlex.split(command.replace("{tests}", ""))
    except ValueError:
        words = command.split()
    return any(os.path.basename(w) in ("pytest", "py.test") for w in words)


def runner_labels(tests: set[str], scoped_command: str, root: str | Path) -> list[str]:
    """Coverage context names, as the runner in ``scoped_command`` wants them."""
    if not uses_pytest(scoped_command):
        return sorted(tests)
    root = Path(root)
    labels = set()
    for name in tests:
        parts = name.split(".")
        for i in range(len(parts) - 1, 0, -1):
            path = Path(*parts[:i]).with_suffix(".py")
            if (root / path).is_file():
                labels.add("::".join([path.as_posix(), *parts[i:]]))
                break
        else:
            labels.add(name)
    return sorted(labels)


def scoped_command(
    test_map: TestMap,
    template: str,
    function_ids: list[str] | set[str],
    root: str | Path,
    *,
    max_tests: int = 2000,
) -> str | None:
    """The command that runs only the tests covering ``function_ids``.

    None when no recorded test covers them (nothing to run), or when so many
    do that the full suite is the simpler choice: the caller then runs that.
    """
    tests = test_map.select(function_ids)
    if not tests:
        return None
    if len(tests) > max_tests:
        return ""
    labels = runner_labels(tests, template, root)
    return template.replace("{tests}", " ".join(shlex.quote(t) for t in labels))
