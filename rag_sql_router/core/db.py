"""SQLite ``city_stats`` database: creation, seeding and read-only querying.

The table mirrors the schema used by the LlamaIndex ``NLSQLTableQueryEngine``
in real mode (``city_name``, ``population``, ``state``), so the same database
file can be used by both the offline Text-to-SQL engine and the real backend.

Run ``python -m rag_sql_router.core.db [path]`` (or ``python -m rag_sql_router
init-db``) to create the database from the seed rows below.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

TABLE_NAME = "city_stats"
COLUMNS: tuple[str, ...] = ("city_name", "population", "state")

SCHEMA_SQL = """CREATE TABLE city_stats (
    city_name VARCHAR(16) NOT NULL,
    population INTEGER,
    state VARCHAR(16) NOT NULL,
    PRIMARY KEY (city_name)
)"""

#: Seed rows: (city_name, population, state).
CITY_ROWS: tuple[tuple[str, int, str], ...] = (
    ("New York City", 8336000, "New York"),
    ("Los Angeles", 3822000, "California"),
    ("Chicago", 2665000, "Illinois"),
    ("Houston", 2303000, "Texas"),
    ("Miami", 449514, "Florida"),
    ("Seattle", 749256, "Washington"),
)

DEFAULT_DB_FILENAME = "city_database.sqlite"


class UnsafeSQLError(ValueError):
    """Raised when a statement is not a single read-only ``SELECT`` query."""


_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
_FORBIDDEN_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|"
    r"vacuum|reindex|truncate|grant|revoke|begin|commit|rollback)\b",
    re.IGNORECASE,
)


def ensure_read_only(sql: str) -> str:
    """Return a cleaned statement if it is a single ``SELECT``; raise otherwise.

    The guard strips comments, rejects multiple statements and rejects any
    data-modifying keyword outside of string literals. Connections opened by
    :class:`CityStatsDatabase` are additionally read-only at the SQLite level,
    so the guard is a first line of defence, not the only one.
    """
    if not isinstance(sql, str):
        raise UnsafeSQLError("SQL must be a string")
    cleaned = _COMMENT_RE.sub(" ", sql).strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("empty SQL statement")
    if ";" in cleaned:
        raise UnsafeSQLError("only a single SQL statement is allowed")
    first_word = cleaned.split(None, 1)[0].lower()
    if first_word not in {"select", "with"}:
        raise UnsafeSQLError(f"only SELECT queries are allowed (got '{first_word.upper()}')")
    without_literals = _STRING_LITERAL_RE.sub("''", cleaned)
    forbidden = _FORBIDDEN_RE.search(without_literals)
    if forbidden:
        raise UnsafeSQLError(f"forbidden keyword in read-only query: {forbidden.group(1).upper()}")
    return cleaned


@dataclass(frozen=True)
class QueryResult:
    """Rows returned by a read-only query."""

    sql: str
    columns: list[str]
    rows: list[tuple]
    params: tuple = field(default_factory=tuple)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_dicts(self) -> list[dict]:
        return [dict(zip(self.columns, row)) for row in self.rows]

    def as_text(self, max_rows: int = 25) -> str:
        """Render the result as a small pipe-separated table (used as LLM/validator context)."""
        lines = [" | ".join(self.columns)]
        for row in self.rows[:max_rows]:
            lines.append(" | ".join(str(value) for value in row))
        if self.row_count > max_rows:
            lines.append(f"... ({self.row_count - max_rows} more rows)")
        return "\n".join(lines)


class CityStatsDatabase:
    """Thin read-only wrapper around the SQLite ``city_stats`` database file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def exists(self) -> bool:
        return self.path.is_file()

    def connect(self, read_only: bool = True) -> sqlite3.Connection:
        if read_only:
            if not self.exists():
                raise FileNotFoundError(f"database file not found: {self.path}")
            uri = self.path.resolve().as_uri() + "?mode=ro"
            return sqlite3.connect(uri, uri=True)
        return sqlite3.connect(str(self.path))

    def run_query(self, sql: str, params: Sequence = ()) -> QueryResult:
        """Execute a single guarded ``SELECT`` statement and return its rows."""
        cleaned = ensure_read_only(sql)
        conn = self.connect(read_only=True)
        try:
            cursor = conn.execute(cleaned, tuple(params))
            rows = [tuple(row) for row in cursor.fetchall()]
            columns = [desc[0] for desc in cursor.description or []]
        finally:
            conn.close()
        return QueryResult(sql=cleaned, columns=columns, rows=rows, params=tuple(params))

    def all_rows(self) -> QueryResult:
        return self.run_query(f"SELECT {', '.join(COLUMNS)} FROM {TABLE_NAME} ORDER BY population DESC")

    def distinct_values(self, column: str) -> list[str]:
        if column not in COLUMNS:
            raise ValueError(f"unknown column '{column}'; expected one of {COLUMNS}")
        result = self.run_query(f"SELECT DISTINCT {column} FROM {TABLE_NAME} ORDER BY {column}")
        return [str(row[0]) for row in result.rows]

    def table_info(self) -> list[tuple[str, str]]:
        """Return ``(column, type)`` pairs for the ``city_stats`` table."""
        conn = self.connect(read_only=True)
        try:
            rows = conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()
        finally:
            conn.close()
        return [(str(row[1]), str(row[2])) for row in rows]

    def schema_description(self) -> str:
        """Human/LLM-readable description of the table and its columns."""
        columns = ", ".join(f"{name} {ctype}" for name, ctype in self.table_info())
        return (
            f"Table {TABLE_NAME} ({columns}): one row per US city with its "
            f"population and the state it is located in."
        )


def create_city_database(
    path: str | Path,
    rows: Iterable[tuple[str, int, str]] = CITY_ROWS,
    overwrite: bool = True,
) -> Path:
    """Create the SQLite file at ``path`` and seed the ``city_stats`` table."""
    path = Path(path)
    if path.exists():
        if not overwrite:
            return path
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(SCHEMA_SQL)
        conn.executemany(
            f"INSERT INTO {TABLE_NAME} (city_name, population, state) VALUES (?, ?, ?)",
            list(rows),
        )
        conn.commit()
    finally:
        conn.close()
    return path


def ensure_city_database(path: str | Path) -> Path:
    """Create the database only if it does not exist yet."""
    return create_city_database(path, overwrite=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create and seed the city_stats SQLite database.")
    parser.add_argument("path", nargs="?", default=DEFAULT_DB_FILENAME, help="database file to create")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args(argv)
    target = Path(args.path)
    if target.exists() and not args.force:
        print(f"Database already exists: {target} (use --force to recreate)")
        return 0
    create_city_database(target, overwrite=True)
    db = CityStatsDatabase(target)
    print(f"Created {target} with {db.all_rows().row_count} rows in table {TABLE_NAME}")
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
