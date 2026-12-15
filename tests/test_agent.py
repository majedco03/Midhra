import sys
import textwrap

from fakes import FakeLLM, fake_embedder
from midhra.agent import run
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


def setup(tmp_path):
    root = tmp_path / "repo"
    for path, code in FILES.items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(code).lstrip("\n"))
    store = FunctionStore(tmp_path / "s.db")
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    llm = FakeLLM({
        frozenset({"slugify", "make_slug"}): {
            "verdict": "identical", "keep": "A" , "reason": "same slug logic",
        },
    })
    return root, store, index, llm


def _keep_slugify(llm, store):
    # The fake answers "keep A"; make sure A is slugify whatever the id order.
    a = min((f for f in store if f.name in ("slugify", "make_slug")), key=lambda f: f.id)
    if a.name != "slugify":
        llm.verdicts[frozenset({"slugify", "make_slug"})]["keep"] = "B"


def test_dry_run_changes_nothing(tmp_path):
    root, store, index, llm = setup(tmp_path)
    Scanner(root, use_gitignore=False).scan(store)
    before = {p: (root / p).read_text() for p in FILES}
    report = run(root, store, index, llm, scanner=Scanner(root, use_gitignore=False),
                 threshold=0.75)
    assert len(report.rounds) == 1
    assert report.rounds[0].pairs >= 1
    assert any(j.verdict == "identical" for j in report.rounds[0].judgments)
    assert {p: (root / p).read_text() for p in FILES} == before


def test_apply_merges_until_nothing_is_left(tmp_path):
    root, store, index, llm = setup(tmp_path)
    Scanner(root, use_gitignore=False).scan(store)
    _keep_slugify(llm, store)
    log = []
    report = run(root, store, index, llm, scanner=Scanner(root, use_gitignore=False),
                 threshold=0.75, apply=True, test_command=f"{sys.executable} check.py",
                 log=log.append)
    assert report.merged == 1, log
    assert "make_slug" not in (root / "shop/util.py").read_text()
    assert (root / "shop/app.py").read_text().startswith("from shop.text import slugify\n")
    assert {f.name for f in store} == {"slugify", "read_config", "page_url"}

    # A second run has nothing left to do and asks the LLM nothing new.
    calls = len(llm.calls)
    again = run(root, store, index, llm, scanner=Scanner(root, use_gitignore=False),
                threshold=0.75, apply=True, test_command=f"{sys.executable} check.py")
    assert again.merged == 0
    assert len(llm.calls) == calls
