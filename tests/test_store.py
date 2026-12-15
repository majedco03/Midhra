import threading

import pytest

from midhra.scanner import Scanner, scan_source
from midhra.store import FunctionStore


@pytest.fixture
def store(tmp_path):
    with FunctionStore(tmp_path / "s.db") as s:
        yield s


def test_round_trip(store):
    scan = scan_source(b"def add(a, b):\n    return a + b\n", "python", "m.py")
    store.replace_file(scan)
    (original,) = scan.functions
    assert store.get(original.id) == original
    assert store.find(name="add") == [original]
    assert store.find(path="m.py", language="python") == [original]
    assert store.find(language="go") == []
    assert len(store) == 1


def test_incremental_rescan(tmp_path):
    root = tmp_path / "code"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n")
    (root / "b.py").write_text("def b():\n    return 2\n")
    with FunctionStore(tmp_path / "s.db") as store:
        first = Scanner(root, use_gitignore=False).scan(store)
        assert (first.files_scanned, first.functions) == (2, 2)

        again = Scanner(root, use_gitignore=False).scan(store)
        assert (again.files_scanned, again.files_unchanged) == (0, 2)

        (root / "a.py").write_text("def a():\n    return 1\n\n\ndef a2():\n    return 3\n")
        (root / "b.py").unlink()
        third = Scanner(root, use_gitignore=False).scan(store)
        assert (third.files_scanned, third.files_unchanged, third.files_removed) == (1, 0, 1)
        assert sorted(f.name for f in store) == ["a", "a2"]


def test_descriptions_survive_rescans_only_when_code_is_unchanged(store):
    v1 = scan_source(b"def f():\n    return 1\n\ndef g():\n    return 2\n", "python", "m.py")
    store.replace_file(v1)
    f, g = v1.functions
    store.set_description(f.id, "returns one")
    store.set_description(g.id, "returns two")

    v2 = scan_source(b"def f():\n    return 1\n\ndef g():\n    return 20\n", "python", "m.py")
    store.replace_file(v2)
    assert store.get(f.id).description == "returns one"
    assert store.get(g.id).description is None
    assert [x.name for x in store.find(described=False)] == ["g"]


def test_set_description_unknown_id(store):
    with pytest.raises(KeyError):
        store.set_description("nope", "x")


def test_identical_bodies(store):
    store.replace_file(scan_source(b"def a(x):\n    return x * 2\n", "python", "a.py"))
    store.replace_file(scan_source(b"def b(x):\n    # twice\n    return x * 2\n", "python", "b.py"))
    store.replace_file(scan_source(b"def c(x):\n    return x * 3\n", "python", "c.py"))
    (group,) = store.identical_bodies()
    assert sorted(f.name for f in group) == ["a", "b"]


def test_stats(fixtures, store):
    Scanner(fixtures, use_gitignore=False).scan(store)
    stats = store.stats()
    assert stats["files"] == 15
    assert stats["functions"] == len(store)
    assert stats["described"] == 0
    assert set(stats["by_kind"]) == {"function", "method", "constructor"}


def test_concurrent_description_writes(fixtures, store):
    Scanner(fixtures, use_gitignore=False).scan(store)
    ids = [f.id for f in store]

    def describe(chunk):
        for rid in chunk:
            store.set_description(rid, f"desc {rid}")

    threads = [threading.Thread(target=describe, args=(ids[i::4],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.stats()["described"] == len(ids)


def test_persists_across_connections(tmp_path):
    db = tmp_path / "s.db"
    scan = scan_source(b"def f():\n    pass\n", "python", "m.py")
    with FunctionStore(db) as s:
        s.replace_file(scan)
    with FunctionStore(db) as s:
        assert s.get(scan.functions[0].id).name == "f"
        assert s.file_hashes() == {"m.py": scan.sha256}
