"""The function store: every function Midhra knows about, in one SQLite file.

SQLite keeps the store a single dependency-free file that survives between
runs, so rescans are incremental and later steps (describe, embed, judge,
fuse) can pick up where the last one stopped. Vectors live in a separate
vector database; this store keeps the text side: code, location, hashes and
the LLM-written description.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from midhra.models import FunctionRecord

if TYPE_CHECKING:
    from midhra.scanner import FileScan

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    path           TEXT PRIMARY KEY,
    language       TEXT NOT NULL,
    sha256         TEXT NOT NULL,
    has_errors     INTEGER NOT NULL DEFAULT 0,
    function_count INTEGER NOT NULL DEFAULT 0,
    scanned_at     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS functions (
    id             TEXT PRIMARY KEY,
    path           TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    name           TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind           TEXT NOT NULL,
    language       TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    start_byte     INTEGER NOT NULL,
    end_byte       INTEGER NOT NULL,
    signature      TEXT NOT NULL,
    code           TEXT NOT NULL,
    parent         TEXT,
    content_hash   TEXT NOT NULL,
    body_hash      TEXT NOT NULL,
    description    TEXT,
    extra          TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS functions_path      ON functions(path);
CREATE INDEX IF NOT EXISTS functions_name      ON functions(name);
CREATE INDEX IF NOT EXISTS functions_body_hash ON functions(body_hash);
CREATE INDEX IF NOT EXISTS functions_language  ON functions(language);
"""

_COLUMNS = (
    "id",
    "path",
    "name",
    "qualified_name",
    "kind",
    "language",
    "start_line",
    "end_line",
    "start_byte",
    "end_byte",
    "signature",
    "code",
    "parent",
    "content_hash",
    "body_hash",
    "description",
    "extra",
)
_SELECT = f"SELECT {', '.join(_COLUMNS)} FROM functions"


class FunctionStore:
    """SQLite-backed store of :class:`FunctionRecord` objects.

    Safe to share between threads (writes are serialized), so the describe
    step can save results from many parallel LLM calls.
    """

    def __init__(self, path: str | os.PathLike[str] = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.RLock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
                )
            elif int(row[0]) != SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path} has schema v{row[0]}, this Midhra expects v{SCHEMA_VERSION}; "
                    "delete it and rescan"
                )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> FunctionStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- writes ------------------------------------------------------------

    def replace_file(self, scan: FileScan) -> None:
        """Replace everything stored for one file with a fresh scan of it.

        A function keeps its description when its id and exact code are
        unchanged, so a rescan never throws away paid-for LLM work.
        """
        with self._lock, self._conn:
            new_hashes = {f.id: f.content_hash for f in scan.functions}
            kept = {
                rid: desc
                for rid, chash, desc in self._conn.execute(
                    "SELECT id, content_hash, description FROM functions WHERE path = ?",
                    (scan.path,),
                )
                if desc is not None and new_hashes.get(rid) == chash
            }
            self._conn.execute("DELETE FROM functions WHERE path = ?", (scan.path,))
            self._conn.execute(
                "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?)",
                (
                    scan.path,
                    scan.language,
                    scan.sha256,
                    int(scan.has_errors),
                    len(scan.functions),
                    time.time(),
                ),
            )
            for f in scan.functions:
                if f.description is None and f.id in kept:
                    f.description = kept[f.id]
            self._conn.executemany(
                f"INSERT OR REPLACE INTO functions ({', '.join(_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in _COLUMNS)})",
                [_to_row(f) for f in scan.functions],
            )

    def remove_file(self, path: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM functions WHERE path = ?", (path,))
            self._conn.execute("DELETE FROM files WHERE path = ?", (path,))

    def set_description(self, function_id: str, description: str | None) -> None:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE functions SET description = ? WHERE id = ?", (description, function_id)
            )
            if cur.rowcount == 0:
                raise KeyError(function_id)

    # -- reads -------------------------------------------------------------

    def get(self, function_id: str) -> FunctionRecord | None:
        rows = self._query(f"{_SELECT} WHERE id = ?", (function_id,))
        return rows[0] if rows else None

    def find(
        self,
        *,
        name: str | None = None,
        path: str | None = None,
        language: str | None = None,
        described: bool | None = None,
    ) -> list[FunctionRecord]:
        """Functions matching every given filter, in file and line order."""
        where: list[str] = []
        args: list[Any] = []
        if name is not None:
            where.append("(name = ? OR qualified_name = ?)")
            args += [name, name]
        if path is not None:
            where.append("path = ?")
            args.append(path)
        if language is not None:
            where.append("language = ?")
            args.append(language)
        if described is True:
            where.append("description IS NOT NULL")
        elif described is False:
            where.append("description IS NULL")
        sql = _SELECT + (f" WHERE {' AND '.join(where)}" if where else "")
        return self._query(sql + " ORDER BY path, start_byte", args)

    def __iter__(self) -> Iterator[FunctionRecord]:
        return iter(self.find())

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM functions").fetchone()[0]

    def file_hashes(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn.execute("SELECT path, sha256 FROM files"))

    def identical_bodies(self) -> list[list[FunctionRecord]]:
        """Groups of two or more functions whose bodies are textually identical."""
        with self._lock:
            hashes = [
                h
                for (h,) in self._conn.execute(
                    "SELECT body_hash FROM functions GROUP BY body_hash HAVING COUNT(*) > 1"
                )
            ]
        return [
            self._query(f"{_SELECT} WHERE body_hash = ? ORDER BY path, start_byte", (h,))
            for h in hashes
        ]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            c = self._conn
            return {
                "files": c.execute("SELECT COUNT(*) FROM files").fetchone()[0],
                "files_with_syntax_errors": c.execute(
                    "SELECT COUNT(*) FROM files WHERE has_errors"
                ).fetchone()[0],
                "functions": c.execute("SELECT COUNT(*) FROM functions").fetchone()[0],
                "described": c.execute(
                    "SELECT COUNT(*) FROM functions WHERE description IS NOT NULL"
                ).fetchone()[0],
                "by_language": dict(
                    c.execute(
                        "SELECT language, COUNT(*) FROM functions GROUP BY language "
                        "ORDER BY COUNT(*) DESC"
                    )
                ),
                "by_kind": dict(
                    c.execute("SELECT kind, COUNT(*) FROM functions GROUP BY kind ORDER BY kind")
                ),
            }

    def _query(self, sql: str, args: Any = ()) -> list[FunctionRecord]:
        with self._lock:
            return [_from_row(r) for r in self._conn.execute(sql, args)]


def _to_row(f: FunctionRecord) -> tuple[Any, ...]:
    d = f.to_dict()
    d["extra"] = json.dumps(d["extra"], sort_keys=True)
    return tuple(d[c] for c in _COLUMNS)


def _from_row(row: tuple[Any, ...]) -> FunctionRecord:
    d = dict(zip(_COLUMNS, row))
    d["extra"] = json.loads(d["extra"])
    return FunctionRecord(**d)
