from midhra.cli import main


def test_scan_list_show_duplicates(tmp_path, capsys):
    (tmp_path / "a.py").write_text("def a(x):\n    return x + 1\n")
    (tmp_path / "b.js").write_text("function b(x) {\n  return x + 1;\n}\n")
    (tmp_path / "c.py").write_text("def c(x):\n    return x + 1\n")
    db = str(tmp_path / "s.db")

    assert main(["scan", str(tmp_path), "--db", db, "--no-gitignore"]) == 0
    assert "3 functions found" in capsys.readouterr().out

    assert main(["list", str(tmp_path), "--db", db]) == 0
    out = capsys.readouterr().out
    fid = out.split()[0]
    assert "a.py:1-2" in out and "b.js:1-3" in out

    assert main(["show", fid, str(tmp_path), "--db", db]) == 0
    assert "return x + 1" in capsys.readouterr().out

    assert main(["duplicates", str(tmp_path), "--db", db]) == 0
    assert "2 identical bodies" in capsys.readouterr().out

    assert main(["stats", str(tmp_path), "--db", db]) == 0
    assert '"functions": 3' in capsys.readouterr().out
