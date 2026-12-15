import sys
import textwrap

import pytest

from fakes import FakeLLM, fake_embedder
from midhra.agent import ALL, NO, QUIT, YES, find_duplicates, fix, prepare
from midhra.index import VectorIndex
from midhra.scanner import Scanner
from midhra.store import FunctionStore

FILES = {
    "shop/__init__.py": "",
    "shop/text.py": """
        def slugify(s):
            return "-".join(s.lower().split())
        """,
    "shop/util.py": """
        def make_slug(value):
            return "-".join(value.lower().split())


        def read_config(path):
            with open(path) as fh:
                return fh.read()
        """,
    "shop/app.py": """
        from shop.util import make_slug


        def page_url(title):
            return "/p/" + make_slug(title)
        """,
    "check.py": """
        from shop.app import page_url
        assert page_url("Hello World") == "/p/hello-world"
        """,
}
THRESHOLD = 0.75


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "repo"
    for path, code in FILES.items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(code).lstrip("\n"))
    store = FunctionStore(tmp_path / "s.db")
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    scanner = Scanner(root, use_gitignore=False)
    llm = FakeLLM({frozenset({"slugify", "make_slug"}): {
        "verdict": "identical", "keep": "A", "reason": "same slug logic"}})
    scanner.scan(store)
    # The fake answers "keep A"; make sure A is slugify whatever the id order.
    a = min((f for f in store if f.name in ("slugify", "make_slug")), key=lambda f: f.id)
    if a.name != "slugify":
        llm.verdicts[frozenset({"slugify", "make_slug"})]["keep"] = "B"
    yield root, store, index, scanner, llm
    store.close()


def test_find_judges_and_caches(env):
    root, store, index, scanner, llm = env
    prepare(store, index, llm, scanner)
    first = find_duplicates(store, index, llm, threshold=THRESHOLD)
    assert [(j.keep.name, j.remove.name) for j in first.accepted] == [("slugify", "make_slug")]
    calls = len(llm.calls)
    again = find_duplicates(store, index, llm, threshold=THRESHOLD)
    assert [(j.keep.name, j.remove.name) for j in again.accepted] == [("slugify", "make_slug")]
    assert len(llm.calls) == calls  # verdict reused, not asked again
    assert "make_slug" in (root / "shop/util.py").read_text()  # find changes nothing


def test_fix_merges_until_nothing_is_left(env):
    root, store, index, scanner, llm = env
    seen = []

    def confirm(j, plan):
        seen.append((j.keep.name, sorted(plan.edits)))
        return YES

    report = fix(root, store, index, llm, scanner, threshold=THRESHOLD,
                 test_command=f"{sys.executable} check.py", confirm=confirm)
    assert report.merged == 1
    assert seen == [("slugify", ["shop/app.py", "shop/util.py"])]
    assert "make_slug" not in (root / "shop/util.py").read_text()
    assert (root / "shop/app.py").read_text().startswith("from shop.text import slugify\n")
    assert {f.name for f in store} == {"slugify", "read_config", "page_url"}

    calls = len(llm.calls)
    again = fix(root, store, index, llm, scanner, threshold=THRESHOLD,
                test_command=f"{sys.executable} check.py")
    assert again.merged == 0
    assert len(llm.calls) == calls


@pytest.mark.parametrize("answer,merged,stopped", [(NO, 0, False), (QUIT, 0, True), (ALL, 1, False)])
def test_fix_respects_the_answer(env, answer, merged, stopped):
    root, store, index, scanner, llm = env
    before = (root / "shop/util.py").read_text()
    report = fix(root, store, index, llm, scanner, threshold=THRESHOLD,
                 confirm=lambda j, plan: answer)
    assert (report.merged, report.stopped) == (merged, stopped)
    if not merged:
        assert (root / "shop/util.py").read_text() == before
    if answer == NO:
        # A declined pair is remembered and not offered again.
        assert fix(root, store, index, llm, scanner, threshold=THRESHOLD,
                   confirm=lambda j, plan: YES).merged == 0


def test_find_judges_every_pair_in_batches(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    # Ten copies of the same function: 45 pairs, judged 4 at a time.
    for i in range(10):
        (root / f"m{i}.py").write_text(f"def f{i}(x):\n    return x * 2 + 1\n")
    store = FunctionStore()
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    llm = FakeLLM()
    prepare(store, index, llm, Scanner(root, use_gitignore=False))
    batches = []
    found = find_duplicates(store, index, llm, threshold=0.5, batch_size=4,
                            on_batch=lambda done, left: batches.append((done, left)))
    assert len(found.judgments) == 45
    assert batches[0] == (0, 45) and len(batches) == 12
    capped = find_duplicates(store, index, llm, threshold=0.5, batch_size=4, max_pairs=3)
    assert capped.judgments == []  # all judged already


def test_unmergeable_pairs_are_never_sent_to_the_model(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    # A method and a free function: callers use them differently, no safe rewrite.
    (root / "a.py").write_text(
        "class A:\n    def ok(self, x):\n        return x.a is not None and x.b\n\n"
        "def ok2(x):\n    return x.a is not None and x.b\n")
    store = FunctionStore()
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    llm = FakeLLM()
    prepare(store, index, llm, Scanner(root, use_gitignore=False))
    calls = len(llm.calls)
    found = find_duplicates(store, index, llm, threshold=0.5)
    assert (found.judgments, found.skipped) == ([], 1)
    assert len(llm.calls) == calls
    assert [j["outcome"] for j in store.judgments()] == ["unmergeable"]


def test_batched_tests_bisect_to_the_failing_merge(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    bodies = {
        1: "return sorted(items, key=len)[:3]",
        2: "return {k: v for k, v in pairs if v}",
        3: "return text.strip().upper()",
    }
    verdicts = {}
    for n, body in bodies.items():
        (root / f"p{n}.py").write_text(
            f"def a{n}(items, pairs, text):\n    {body}\n\n\n"
            f"def b{n}(items, pairs, text):\n    {body}\n")
        verdicts[frozenset({f"a{n}", f"b{n}"})] = {
            "verdict": "identical", "keep": "A", "reason": "same"}
    # The tests break when p2.py loses either function; runs.txt counts runs.
    (root / "check.py").write_text(
        "import pathlib, sys\n"
        "with open('runs.txt', 'a') as fh: fh.write('x')\n"
        "sys.exit(pathlib.Path('p2.py').read_text().count('def ') != 2)\n")
    store = FunctionStore()
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    scanner = Scanner(root, use_gitignore=False)
    report = fix(root, store, index, FakeLLM(verdicts), scanner, threshold=0.75,
                 test_command=f"{sys.executable} check.py", test_batch=10)
    outcomes = sorted((e.judgment.keep.path, e.outcome) for e in report.events)
    assert outcomes == [("p1.py", "merged"), ("p2.py", "tests-failed"), ("p3.py", "merged")]
    assert (root / "p2.py").read_text().count("def ") == 2
    assert (root / "p1.py").read_text().count("def ") == 1
    assert (root / "p3.py").read_text().count("def ") == 1
    # One run for the batch, then the halves: far fewer than one per merge
    # would be if there were many; here 3 merges take at most 5 runs.
    assert len((root / "runs.txt").read_text()) <= 5
    final = {j["outcome"] for j in store.judgments()}
    assert final == {"merged", "tests-failed"}
