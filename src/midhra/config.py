"""Per-repo settings, kept in ``.midhra/config.toml``, plus ``.env`` loading.

Precedence, highest first: command-line flags, environment variables
(including a ``.env`` file in the repo), ``.midhra/config.toml``, defaults.
Secrets never go in the config file: API keys come from the environment.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

STATE_DIR = ".midhra"
CONFIG_FILE = "config.toml"

# config key -> environment variable
_ENV = {
    "model": "MIDHRA_MODEL",
    "base_url": "MIDHRA_BASE_URL",
    "embed_model": "MIDHRA_EMBED_MODEL",
    "test_command": "MIDHRA_TEST_CMD",
    "requests_per_minute": "MIDHRA_RPM",
    "reasoning": "MIDHRA_REASONING",
    "judge_model": "MIDHRA_JUDGE_MODEL",
    "judge_reasoning": "MIDHRA_JUDGE_REASONING",
    "judge_base_url": "MIDHRA_JUDGE_BASE_URL",
    "workers": "MIDHRA_WORKERS",
    "scoped_test_command": "MIDHRA_SCOPED_TEST_CMD",
}


@dataclass
class Config:
    model: str | None = None
    base_url: str | None = None
    embed_model: str | None = None
    test_command: str | None = None
    threshold: float = 0.85
    prefilter: float = 0.5
    """Pairs whose code is written less alike than this (0 to 1) are skipped
    without a model call; 0 judges every pair."""
    workers: int = 32
    """Parallel model calls. Lowered automatically while the provider rate-limits."""
    requests_per_minute: float | None = None
    reasoning: str | None = None
    """off, low, medium or high; None leaves the model's default."""
    judge_model: str | None = None
    """A fast model for the pair verdicts; None uses ``model`` for both steps.
    Several decisions models, comma separated, share the pairs between them."""
    judge_base_url: str | None = None
    """Where the judge is served, such as a self-hosted decisions server;
    None uses ``base_url``."""
    judge_reasoning: str | None = None
    """Reasoning for the judge model; None uses ``reasoning``."""
    scoped_test_command: str | None = None
    """The test command with ``{tests}`` for test labels, to run only the tests a
    batch of merges can affect (see ``midhra testmap``)."""
    test_map_command: str | None = None
    """A command that runs the suite under coverage with per-test contexts, when
    Midhra can't derive one from ``test_command``."""
    exclude: tuple[str, ...] = ()

    @classmethod
    def load(cls, root: str | Path) -> Config:
        """Read ``.env`` into the environment, then the config file, then env overrides."""
        root = Path(root)
        load_dotenv(root / ".env")
        cfg = cls()
        path = root / STATE_DIR / CONFIG_FILE
        if path.is_file():
            data = tomllib.loads(path.read_text())
            for f in fields(cls):
                if f.name in data:
                    value = data[f.name]
                    setattr(cfg, f.name, tuple(value) if f.name == "exclude" else value)
        for key, var in _ENV.items():
            if os.environ.get(var):
                value: object = os.environ[var]
                if key == "requests_per_minute":
                    value = float(value)  # type: ignore[arg-type]
                elif key == "workers":
                    value = int(value)  # type: ignore[arg-type]
                setattr(cfg, key, value)
        return cfg

    def save(self, root: str | Path) -> Path:
        path = Path(root) / STATE_DIR / CONFIG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Midhra settings for this repo. API keys belong in .env, never here.", ""]
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None or value == ():
                continue
            lines.append(f"{f.name} = {_toml(value)}")
        path.write_text("\n".join(lines) + "\n")
        return path


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    s = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def load_dotenv(path: str | Path) -> list[str]:
    """Load ``KEY=value`` lines into ``os.environ`` without overriding what is set.

    Accepts ``export KEY=value``, spaces around ``=``, quotes and comments.
    Returns the names it set (never the values).
    """
    path = Path(path)
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


_SECRET_VARS = ("MIDHRA_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")


def test_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for the project's own commands (tests, coverage), minus Midhra's.

    The project's test code must never see the model API key: it could read or
    spend it, and its presence can change what the tests do. Removes Midhra's
    key variables, every ``MIDHRA_*`` setting, and any other variable holding
    the same value as one of the keys (a key saved under another name in .env).
    """
    env = dict(os.environ if environ is None else environ)
    secrets = {env[v] for v in _SECRET_VARS if env.get(v)}
    for name in list(env):
        if name.startswith("MIDHRA_") or name in _SECRET_VARS or (
            secrets and env[name] in secrets
        ):
            del env[name]
    return env


def ensure_gitignored(root: str | Path, entries: tuple[str, ...] = (".midhra/", ".env")) -> list[str]:
    """Add entries to the repo's .gitignore if missing. Returns what was added."""
    path = Path(root) / ".gitignore"
    existing = path.read_text().splitlines() if path.is_file() else []
    present = {line.strip() for line in existing}
    missing = [e for e in entries if e not in present and e.rstrip("/") not in present]
    if missing:
        text = path.read_text() if path.is_file() else ""
        if text and not text.endswith("\n"):
            text += "\n"
        path.write_text(text + "\n".join(missing) + "\n")
    return missing
