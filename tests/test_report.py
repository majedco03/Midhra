import json
import subprocess
import textwrap

from midhra import cli
from midhra.metrics import _duplication, measure

DUP = """
def total(items):
    result = 0
    for item in items:
        if item.price > 0 and item.active:
            result += item.price * item.quantity
        elif item.free:
            result += 0
    result = round(result * (1 + TAX), 2)
    return result
"""


def test_measure(tmp_path):
    (tmp_path / "a.py").write_text("# comment\n\n" + DUP)
    (tmp_path / "b.py").write_text(DUP.replace("total", "sum_up"))
    (tmp_path / "c.py").write_text("def other(x):\n    return x\n")
    m = measure(tmp_path, use_gitignore=False)
    assert (m.files, m.functions) == (3, 3)
    assert m.code_lines == 9 + 9 + 2  # comments and blank lines don't count
    assert m.exact_duplicate_functions == 2
    assert m.duplicated_lines == 18 and m.duplicate_blocks > 0
    # 1 + for + if + and + elif = 5 each, 1 for the trivial one
    assert m.complexity_total == 5 + 5 + 1


def test_duplication_needs_min_tokens():
    assert _duplication([([1, 2, 3], [0, 0, 0]), ([1, 2, 3], [0, 0, 0])], 4) == (0, 0)
    assert _duplication([([1, 2, 3], [0, 1, 1]), ([1, 2, 3], [5, 5, 6])], 3) == (4, 1)


def test_report_compares_head_with_working_tree(tmp_path, capsys, monkeypatch):
    root = tmp_path / "r"
    root.mkdir()
    (root / "a.py").write_text(DUP)
    (root / "b.py").write_text(DUP.replace("total", "sum_up") + "\n\ndef use():\n    return sum_up([])\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run([*git, "commit", "-qm", "x"], cwd=root, check=True)
    # what a merge would leave behind
    (root / "b.py").write_text("from a import total\n\n\ndef use():\n    return total([])\n")
    monkeypatch.chdir(root)
    assert cli.main(["report", "--json", "r.json", "--markdown", "r.md"]) == 0
    out = capsys.readouterr().out
    assert "Duplicated lines" in out
    data = json.loads((root / "r.json").read_text())
    assert data["before"]["exact_duplicate_functions"] == 2
    assert data["after"]["exact_duplicate_functions"] == 0
    assert data["after"]["code_lines"] < data["before"]["code_lines"]
    assert data["after"]["duplication_pct"] == 0
    assert "| Code lines |" in (root / "r.md").read_text()
