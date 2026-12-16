import sys
import textwrap

import pytest

from fakes import FakeLLM, fake_embedder
from midhra.agent import fix
from midhra.index import VectorIndex
from midhra.scanner import Scanner
from midhra.store import FunctionStore
from midhra.testscope import (
    TestMap,
    build_test_map,
    coverage_command,
    scoped_command,
    runner_labels,
)

FILES = {
    "pkg/__init__.py": "",
    "pkg/text.py": """
        def slugify(s):
            words = s.lower().split()
            cleaned = [w.strip(".,!") for w in words]
            return "-".join(w for w in cleaned if w)


        def shout(s):
            return s.upper() + "!"
        """,
    "pkg/util.py": """
        def make_slug(value):
            words = value.lower().split()
            cleaned = [w.strip(".,!") for w in words]
            return "-".join(w for w in cleaned if w)
        """,
    "tests/__init__.py": "",
    "tests/test_text.py": """
        import unittest

        from pkg.text import shout, slugify
        from pkg.util import make_slug


        class Slugs(unittest.TestCase):
            def test_slugify(self):
                self.assertEqual(slugify("Hello, World"), "hello-world")

            def test_make_slug(self):
                self.assertEqual(make_slug("A b"), "a-b")


        class Shouting(unittest.TestCase):
            def test_shout(self):
                self.assertEqual(shout("hi"), "HI!")
        """,
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for path, code in FILES.items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(code).lstrip("\n"))
    store = FunctionStore(tmp_path / "s.db")
    scanner = Scanner(root, use_gitignore=False)
    scanner.scan(store)
    yield root, store, scanner, tmp_path
    store.close()


def fid(store, name):
    return next(f.id for f in store if f.name == name)


def test_coverage_command_rewrites_common_runners(tmp_path):
    rc = tmp_path / "rc"
    assert "-m coverage run" in coverage_command("python -m unittest", rc)
    # The project's own interpreter runs coverage, not Midhra's.
    assert coverage_command("/venv/bin/python3 runtests.py", rc).startswith("/venv/bin/python3 -m")
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "pytest").write_text("#!/x/python\n")
    (venv / "python").write_text("")
    assert coverage_command(f"{venv}/pytest -q", rc).startswith(f"{venv}/python -m coverage")
    assert coverage_command("pytest -q tests", rc).endswith("-m pytest -q tests")
    assert coverage_command("cd tests && python runtests.py", rc).startswith("cd tests && ")
    with pytest.raises(Exception, match="don't know"):
        coverage_command("make test", rc)


def test_map_records_which_tests_run_each_function(repo):
    root, store, _, tmp = repo
    tm = build_test_map(root, store, f"{sys.executable} -m unittest", tmp / "state")
    assert tm.tests[fid(store, "slugify")] == ["tests.test_text.Slugs.test_slugify"]
    assert tm.tests[fid(store, "shout")] == ["tests.test_text.Shouting.test_shout"]
    assert tm.all_tests == 3
    tm.save(tmp / "m.json")
    assert TestMap.load(tmp / "m.json").tests == tm.tests


def test_scoped_command_and_pytest_labels(repo):
    root, store, _, _ = repo
    tm = TestMap({"a": ["tests.test_text.Slugs.test_slugify"], "b": ["x.y"] * 1})
    cmd = scoped_command(tm, "python -m unittest {tests}", {"a"}, root)
    assert cmd == "python -m unittest tests.test_text.Slugs.test_slugify"
    assert scoped_command(tm, "python -m unittest {tests}", {"zzz"}, root) is None
    assert scoped_command(tm, "t {tests}", {"a", "b"}, root, max_tests=1) == ""
    from midhra.testscope import uses_pytest
    assert uses_pytest("python -m pytest -q {tests}") and uses_pytest("cd x && pytest {tests}")
    assert not uses_pytest("/tmp/pytest-of-me/venv/bin/python -m unittest {tests}")
    assert runner_labels({"tests.test_text.Slugs.test_slugify"}, "pytest {tests}", root) == [
        "tests/test_text.py::Slugs::test_slugify"]


def test_fix_runs_only_the_covering_tests_then_the_full_suite(repo):
    root, store, scanner, tmp = repo
    full = f"{sys.executable} -m unittest"
    tm = build_test_map(root, store, full, tmp / "state")
    llm = FakeLLM({frozenset({"slugify", "make_slug"}): {
        "verdict": "identical", "keep": "A", "reason": "same"}})
    index = VectorIndex(tmp / "chroma", embedder=fake_embedder)
    # Log every test command, to see what ran.
    log = tmp / "cmds.txt"
    wrap = f"echo {{}} >> {log}; "
    report = fix(root, store, index, llm, scanner, threshold=0.75,
                 test_command=wrap.format("FULL") + full, test_batch=5, test_map=tm,
                 scoped_test_command=wrap.format("SCOPED") + full + " {tests}")
    assert report.merged == 1, [e.detail[:3000] for e in report.events]
    assert report.final_check is True
    assert (report.test_runs, report.scoped_runs) == (2, 1)
    assert log.read_text().split() == ["SCOPED", "FULL"]


def test_a_failing_final_check_undoes_and_replays_with_the_full_suite(repo):
    root, store, scanner, tmp = repo
    tm = build_test_map(root, store, f"{sys.executable} -m unittest", tmp / "state")
    before = {p: (root / p).read_text() for p in ("pkg/text.py", "pkg/util.py")}
    llm = FakeLLM({frozenset({"slugify", "make_slug"}): {
        "verdict": "identical", "keep": "A", "reason": "same"}})
    index = VectorIndex(tmp / "chroma", embedder=fake_embedder)
    # The scoped tests pass, but the full suite rejects any change to pkg/.
    (root / "full_check.py").write_text(
        "import pathlib, sys\n"
        f"before = {before!r}\n"
        "sys.exit(any(pathlib.Path(p).read_text() != t for p, t in before.items()))\n")
    report = fix(root, store, index, llm, scanner, threshold=0.75,
                 test_command=f"{sys.executable} full_check.py", test_batch=5, test_map=tm,
                 scoped_test_command="true {tests}")
    assert report.final_check is False
    assert report.merged == 0
    assert [e.outcome for e in report.events] == ["tests-failed"]
    assert {p: (root / p).read_text() for p in before} == before
