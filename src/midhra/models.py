"""Core data types shared by the scanner and the store."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FunctionRecord:
    """One function, method or constructor found in the codebase.

    The scanner fills every field except ``description``, which is written
    later by the describe step (an LLM call per function).
    """

    id: str
    """Stable id: hash of path, qualified name and its ordinal in the file."""

    name: str
    """Bare name, e.g. ``parse``."""

    qualified_name: str
    """Name with its enclosing classes / modules / functions, e.g. ``Parser.parse``."""

    kind: str
    """``function``, ``method`` or ``constructor``."""

    language: str
    path: str
    """Path relative to the scanned root, always with forward slashes."""

    start_line: int
    """1-based, inclusive."""

    end_line: int
    """1-based, inclusive."""

    start_byte: int
    end_byte: int

    signature: str
    """Source text from the start of the function up to its body."""

    code: str
    """Exact source text of the function."""

    parent: str | None = None
    """Qualified name of the enclosing class / module / function, if any."""

    content_hash: str = ""
    """sha256 of ``code`` exactly as written."""

    body_hash: str = ""
    """sha256 of the function body with comments removed and whitespace collapsed.

    Two functions with the same body hash have identical bodies apart from
    formatting and comments, whatever their names: a free first signal for
    exact duplicates before any embedding is computed.
    """

    description: str | None = None
    """What the function actually does. Filled by the describe step."""

    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def loc(self) -> int:
        return self.end_line - self.start_line + 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
