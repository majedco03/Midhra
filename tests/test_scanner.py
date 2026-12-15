import shutil
import subprocess

from midhra.scanner import Scanner, scan_source


def test_python_details():
    src = b'''
@cache
def area(r):  # circle
    """Area."""
    return 3.14 * r * r
'''
    (f,) = scan_source(src, "python", "geo.py").functions
    assert f.code.startswith("@cache")
    assert f.start_line == 2 and f.end_line == 5
    assert f.signature == "@cache\ndef area(r):"


def test_body_hash_ignores_names_comments_and_formatting():
    a = b"def a(x):\n    # double it\n    return x * 2\n"
    b = b"def b(x):\n    return   x * 2\n"
    c = b"def c(x):\n    return x * 3\n"
    ha, hb, hc = (scan_source(s, "python", "m.py").functions[0].body_hash for s in (a, b, c))
    assert ha == hb != hc


def test_same_name_twice_gets_distinct_ids():
    src = b"int f(int x) { return x; }\nint f(double x) { return 0; }\n"
    ids = [f.id for f in scan_source(src, "cpp", "o.cpp").functions]
    assert len(set(ids)) == 2


def test_ids_survive_unrelated_edits():
    before = scan_source(b"def f():\n    return 1\n", "python", "m.py").functions[0]
    after = scan_source(b"import os\n\n\ndef f():\n    return 1\n", "python", "m.py").functions[0]
    assert before.id == after.id and before.content_hash == after.content_hash


def test_syntax_errors_do_not_stop_extraction():
    scan = scan_source(b"def ok():\n    return 1\n\ndef broken(:\n", "python", "m.py")
    assert scan.has_errors
    assert "ok" in [f.name for f in scan.functions]


def test_deep_nesting_does_not_recurse(tmp_path):
    src = "x = " + "[" * 3000 + "]" * 3000 + "\ndef f():\n    pass\n"
    assert [f.name for f in scan_source(src.encode(), "python", "d.py").functions] == ["f"]


def test_discovery_skips_dependencies_generated_and_unknown(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def main():\n    pass\n")
    (tmp_path / "src" / "notes.txt").write_text("def nope(): pass\n")
    (tmp_path / "node_modules" / "lib").mkdir(parents=True)
    (tmp_path / "node_modules" / "lib" / "index.js").write_text("function dep() {}\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "x.py").write_text("def dep():\n    pass\n")
    (tmp_path / "bundle.min.js").write_text("function m(){}")
    (tmp_path / "api_pb2.py").write_text("def gen():\n    pass\n")
    files = list(Scanner(tmp_path, use_gitignore=False).iter_files())
    assert files == ["src/app.py"]


def test_extra_excludes(tmp_path):
    (tmp_path / "a.py").write_text("def a():\n    pass\n")
    (tmp_path / "test_a.py").write_text("def t():\n    pass\n")
    files = list(Scanner(tmp_path, use_gitignore=False, exclude=["test_*"]).iter_files())
    assert files == ["a.py"]


def test_respects_gitignore(tmp_path):
    if shutil.which("git") is None:
        return
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("generated/\n")
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated" / "g.py").write_text("def g():\n    pass\n")
    (tmp_path / "keep.py").write_text("def k():\n    pass\n")
    assert list(Scanner(tmp_path).iter_files()) == ["keep.py"]


def test_scan_fixtures_without_store(fixtures):
    result = Scanner(fixtures, use_gitignore=False).scan()
    assert result.files_scanned == 15
    assert not result.failures
    assert not result.files_with_syntax_errors
    assert result.functions == len(result.records) > 50
    assert len(result.by_language) == 15


def test_parallel_scan_matches_serial(tmp_path):
    for i in range(80):
        (tmp_path / f"m{i}.py").write_text(f"def f{i}(x):\n    return x + {i}\n")
    serial = Scanner(tmp_path, use_gitignore=False, workers=1).scan()
    parallel = Scanner(tmp_path, use_gitignore=False, workers=4).scan()
    assert sorted(r.id for r in serial.records) == sorted(r.id for r in parallel.records)
    assert parallel.functions == 80
