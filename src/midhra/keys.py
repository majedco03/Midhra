"""Saving and checking the API key: ``midhra key``.

The key goes in the repo's ``.env`` under a standard name, the file is made
private to the user (mode 600) and kept out of git. It is never printed in
full and never written to ``.midhra/config.toml``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import httpx

from midhra.config import ensure_gitignored

OPENROUTER_VAR = "OPENROUTER_API_KEY"
GENERIC_VAR = "MIDHRA_API_KEY"
KEY_VARS = ("MIDHRA_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def env_var_for(base_url: str | None) -> str:
    return OPENROUTER_VAR if base_url is None or "openrouter.ai" in base_url else GENERIC_VAR


def mask(key: str) -> str:
    key = key.strip()
    if len(key) <= 10:
        return "•" * len(key)
    return f"{key[:6]}…{key[-4:]}"


def current_key() -> tuple[str, str] | None:
    """(variable, value) of the key Midhra would use, if any."""
    for var in KEY_VARS:
        if os.environ.get(var):
            return var, os.environ[var]
    return None


def save_key(root: str | Path, var: str, key: str) -> Path:
    """Write ``var=key`` to root/.env, replacing an older value; keep it private."""
    path = Path(root) / ".env"
    lines = path.read_text().splitlines() if path.is_file() else []
    kept = [line for line in lines if (m := _LINE.match(line)) is None or m.group(1) != var]
    kept.append(f"{var}={key.strip()}")
    path.write_text("\n".join(kept) + "\n")
    path.chmod(0o600)
    ensure_gitignored(root)
    os.environ[var] = key.strip()
    return path


def remove_key(root: str | Path) -> list[str]:
    """Delete every Midhra key variable from root/.env. Returns the names removed."""
    path = Path(root) / ".env"
    if not path.is_file():
        return []
    removed, kept = [], []
    for line in path.read_text().splitlines():
        m = _LINE.match(line)
        if m and m.group(1) in KEY_VARS:
            removed.append(m.group(1))
        else:
            kept.append(line)
    path.write_text("\n".join(kept) + ("\n" if kept else ""))
    for var in removed:
        os.environ.pop(var, None)
    return removed


def check_key(
    key: str, base_url: str | None, timeout: float = 15.0, *, skip_local: bool = True
) -> tuple[bool | None, str]:
    """Ask the provider whether the key works, without spending any tokens.

    Returns (True, info), (False, reason), or (None, reason) when it could
    not be checked (offline, local server, unknown endpoint).
    """
    base = (base_url or "https://openrouter.ai/api/v1").rstrip("/")
    if skip_local and ("localhost" in base or "127.0.0.1" in base):
        return None, "local servers don't need a key"
    url = f"{base}/key" if "openrouter.ai" in base else f"{base}/models"
    try:
        r = httpx.get(url, headers={"Authorization": f"Bearer {key.strip()}"}, timeout=timeout)
    except httpx.HTTPError as exc:
        return None, f"could not reach {base} ({type(exc).__name__})"
    if r.status_code in (401, 403):
        return False, "the provider rejected this key"
    if r.status_code >= 400:
        return None, f"{url} answered HTTP {r.status_code}"
    info = ""
    if "openrouter.ai" in base:
        data = (r.json() or {}).get("data", {}) if r.headers.get("content-type", "").startswith(
            "application/json"
        ) else {}
        if data.get("is_free_tier"):
            info = "free tier"
        if data.get("limit_remaining") is not None:
            info = (info + ", " if info else "") + f"{data['limit_remaining']} credits left"
    return True, info
