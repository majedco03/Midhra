import sys
import subprocess
import textwrap

import pytest

from fakes import FakeLLM, fake_embedder
from midhra import cli
from midhra.config import Config, load_dotenv
from midhra.index import VectorIndex


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def slug(s):\n    return '-'.join(s.lower().split())\n")
    (root / "b.py").write_text(textwrap.dedent("""\
        def make_slug(value):
            return '-'.join(value.lower().split())


        def use():
            return make_slug('A B')
        """))
    (root / "check.py").write_text("import b\nassert b.use() == 'a-b'\n")
    llm = FakeLLM({frozenset({"slug", "make_slug"}): {
        "verdict": "identical", "keep": "A", "reason": "same"}})
    monkeypatch.setattr(cli, "_llm", lambda cfg, role="describe": llm)
    monkeypatch.setattr(
        cli, "_index", lambda root, cfg: VectorIndex(root / ".midhra" / "chroma",
                                                     embedder=fake_embedder))
    monkeypatch.chdir(root)
    return root, llm


def keep_slug(root, llm):
    from midhra.store import FunctionStore

    with FunctionStore(root / ".midhra" / "midhra.db") as store:
        a = min((f for f in store if f.name in ("slug", "make_slug")), key=lambda f: f.id)
    if a.name != "slug":
        llm.verdicts[frozenset({"slug", "make_slug"})]["keep"] = "B"


def test_init_writes_config_and_gitignore(repo, monkeypatch):
    root, _ = repo
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    assert cli.main(["init", "--yes", "--model", "m/x", "--test-cmd", "py check.py"]) == 0
    cfg = Config.load(root)
    assert (cfg.model, cfg.test_command) == ("m/x", "py check.py")
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert ".midhra/" in (root / ".gitignore").read_text()
    assert ".env" in (root / ".gitignore").read_text()
    assert "x" not in (root / ".midhra" / "config.toml").read_text().replace("m/x", "")


def test_scan_find_fix_status(repo, capsys):
    root, llm = repo
    cfg = Config(model="m", test_command=f"{sys.executable} check.py", threshold=0.75)
    cfg.save(root)
    assert cli.main(["scan"]) == 0
    assert "3 functions" in capsys.readouterr().out
    keep_slug(root, llm)

    assert cli.main(["find"]) == 0
    out = capsys.readouterr().out
    assert "identical" in out and "make_slug" in out and "1 can be merged" in out

    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    assert cli.main(["fix", "--yes", "--allow-dirty"]) == 0
    out = capsys.readouterr().out
    assert "-def make_slug(value):" in out  # the diff was shown
    assert "merged" in out and "1 merge(s) applied" in out
    assert "make_slug" not in (root / "b.py").read_text()

    assert cli.main(["status"]) == 0
    assert "Functions" in capsys.readouterr().out


def test_fix_needs_tests_and_a_clean_tree(repo, capsys):
    root, _ = repo
    Config(model="m").save(root)
    assert cli.main(["fix", "--yes"]) == 2
    assert "No test command" in capsys.readouterr().err

    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                   cwd=root, check=True)
    (root / "a.py").write_text("# dirty\n")
    assert cli.main(["fix", "--yes", "--no-tests"]) == 2
    assert "uncommitted changes" in capsys.readouterr().err


def test_missing_model_is_a_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MIDHRA_MODEL", raising=False)
    assert cli.main(["scan"]) == 2
    assert "midhra init" in capsys.readouterr().err


def test_help_lists_the_main_commands(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    for name in ("init", "scan", "find", "fix", "status"):
        assert name in out


def test_dotenv_formats(tmp_path, monkeypatch):
    for var in ("A1", "A2", "A3", "A4"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("A4", "kept")
    env = tmp_path / ".env"
    env.write_text('# c\nA1 = spaced\nexport A2="quoted"\nA3=v # note\nA4=overridden\n')
    assert sorted(load_dotenv(env)) == ["A1", "A2", "A3"]
    import os
    assert (os.environ["A1"], os.environ["A2"], os.environ["A3"], os.environ["A4"]) == (
        "spaced", "quoted", "v", "kept")


def test_run_does_everything(repo, capsys):
    root, llm = repo
    Config(model="m", test_command=f"{sys.executable} check.py", threshold=0.75).save(root)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                   cwd=root, check=True)
    assert cli.main(["run", "--dry-run"]) == 0
    keep_slug(root, llm)
    assert cli.main(["run", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1 can be merged" in out and "Merging" not in out
    assert "make_slug" in (root / "b.py").read_text()

    assert cli.main(["run", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "1/2" in out and "2/2" in out and "1 merge(s) applied" in out
    assert "make_slug" not in (root / "b.py").read_text()


def test_run_without_setup_explains(repo, capsys, monkeypatch):
    monkeypatch.delenv("MIDHRA_MODEL", raising=False)
    assert cli.main(["run", "--yes"]) == 2
    assert "midhra init" in capsys.readouterr().err


def test_key_saves_checks_and_removes(repo, monkeypatch, capsys):
    import io
    import os
    import stat

    from midhra import keys

    root, _ = repo
    for var in keys.KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    (root / ".env").write_text("OTHER=1\nOPENROUTER_API_KEY=old\n")
    checked = []

    def fake_check(key, base_url, timeout=15.0):
        checked.append(key)
        return (key != "bad-key-123456", "free tier" if key != "bad-key-123456" else "rejected")

    monkeypatch.setattr(keys, "check_key", fake_check)

    monkeypatch.setattr("sys.stdin", io.StringIO("bad-key-123456\n"))
    assert cli.main(["key", "--stdin"]) == 1
    assert "OPENROUTER_API_KEY=old" in (root / ".env").read_text()  # nothing saved

    monkeypatch.setattr("sys.stdin", io.StringIO("sk-or-v1-abcdef123456\n"))
    assert cli.main(["key", "--stdin"]) == 0
    out = capsys.readouterr().out
    assert "sk-or-v1-abcdef123456" not in out and "sk-or-…3456" in out
    env = (root / ".env").read_text()
    assert env == "OTHER=1\nOPENROUTER_API_KEY=sk-or-v1-abcdef123456\n"
    assert stat.S_IMODE(os.stat(root / ".env").st_mode) == 0o600
    assert ".env" in (root / ".gitignore").read_text()

    assert cli.main(["key", "--check"]) == 0
    assert "works" in capsys.readouterr().out

    assert cli.main(["key", "--remove"]) == 0
    assert (root / ".env").read_text() == "OTHER=1\n"


def test_mask():
    from midhra.keys import mask

    assert mask("sk-or-v1-abcdef123456") == "sk-or-…3456"
    assert mask("short") == "•••••"


def test_judge_model_is_separate_from_the_describe_model(tmp_path, monkeypatch):
    from midhra import cli
    from midhra.config import Config

    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    cfg = Config(model="slow/thinker", judge_model="fast/decider", judge_reasoning="off")
    assert cli._llm(cfg).settings.model == "slow/thinker"
    judge = cli._llm(cfg, "judge").settings
    assert (judge.model, judge.reasoning, judge.max_concurrency) == ("fast/decider", "off", 32)
    assert cli._llm(Config(model="one"), "judge").settings.model == "one"


def test_several_decisions_models_share_the_judging(monkeypatch):
    import pytest

    from midhra import cli
    from midhra.config import Config
    from midhra.decisions import DecisionsJudge, JudgeLanes

    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    one = cli._judge(Config(model="m", judge_model="google/gemini-decision-2"), None)
    assert isinstance(one, DecisionsJudge)
    cfg = Config(model="m", judge_model="google/gemini-decision-2, nvidia/nemotron-3.5-decision-8b",
                 judge_base_url="http://gpu:8000/v1")
    lanes = cli._judge(cfg, None)
    assert isinstance(lanes, JudgeLanes)
    assert [lane.settings.model for lane in lanes.lanes] == [
        "google/gemini-decision-2", "nvidia/nemotron-3.5-decision-8b"]
    assert lanes.lanes[1]._url == "http://gpu:8000/v1/decisions"
    with pytest.raises(cli.CliError):
        cli._judge(Config(model="m", judge_model="google/gemini-decision-2,qwen/chat"), None)
