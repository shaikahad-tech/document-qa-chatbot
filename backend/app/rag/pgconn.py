"""A Postgres connection that speaks the small ``sqlite3`` dialect the store uses.

``VectorStore`` was written against ``sqlite3``: ``?`` placeholders, ``with
conn:`` as a transaction, ``executescript``, ``row["column"]`` access and
``IntegrityError``. Serverless hosts give a function no writable disk, so the
same store has to run on a managed Postgres (Neon) there. Rather than fork the
store, this module makes a ``psycopg`` connection answer to that same handful
of calls, and :mod:`backend.app.rag.store` keeps one code path.

Only what the store actually calls is implemented. This is deliberately not a
general DB-API shim.
"""

from __future__ import annotations

import re
from typing import Any

import psycopg
from psycopg.rows import dict_row

__all__ = ["PgConnection", "is_postgres_dsn", "to_postgres_sql"]

#: Schemes a connection string may carry. ``postgres://`` is what Neon and
#: Vercel hand out; ``psycopg`` itself only documents ``postgresql://``.
_SCHEMES = ("postgres://", "postgresql://")

#: ``?`` is a placeholder except inside a quoted literal. The store has one
#: literal holding a ``?`` ("What if it rains?" never reaches SQL, but regex
#: patterns do), so skip anything between single quotes.
_LITERAL_OR_PLACEHOLDER = re.compile(r"'[^']*'|\?")


def is_postgres_dsn(value: str) -> bool:
    """Whether ``value`` names a Postgres server rather than a file path."""
    return value.startswith(_SCHEMES)


def to_postgres_sql(sql: str) -> str:
    """Rewrite the ``sqlite3`` dialect pieces the store emits.

    Placeholders only: the DDL and the handful of statements that differ in
    more than their placeholders are kept as per-dialect strings in the store,
    because silently rewriting SQL is how a port grows a bug nobody can find.
    """
    return _LITERAL_OR_PLACEHOLDER.sub(
        lambda m: "%s" if m.group(0) == "?" else m.group(0), sql
    )


class PgConnection:
    """``psycopg`` behind the ``sqlite3.Connection`` surface the store uses."""

    #: The store catches this around the duplicate-upload index.
    IntegrityError = psycopg.IntegrityError
    Error = psycopg.Error

    #: Postgres has no implicit ``rowid``; the schema carries an identity
    #: column instead, and the store asks the dialect which name to order by.
    rowid = "seq"
    #: ``BLOB`` is SQLite's spelling.
    blob_type = "BYTEA"

    def __init__(self, dsn: str, *, connect_timeout: int = 10) -> None:
        self._conn = psycopg.connect(
            dsn,
            autocommit=False,
            row_factory=dict_row,
            connect_timeout=connect_timeout,
        )

    # -- the sqlite3.Connection surface ------------------------------------ #
    def execute(self, sql: str, params: Any = ()) -> psycopg.Cursor:
        cursor = self._conn.cursor()
        cursor.execute(to_postgres_sql(sql), tuple(params))
        return cursor

    def executemany(self, sql: str, rows: Any) -> psycopg.Cursor:
        cursor = self._conn.cursor()
        cursor.executemany(to_postgres_sql(sql), [tuple(row) for row in rows])
        return cursor

    def executescript(self, script: str) -> None:
        """Run a multi-statement script, as ``sqlite3`` does.

        ``psycopg`` already sends a semicolon-separated string as one
        multi-statement query, which is exactly the semantics wanted here.
        """
        with self._conn.cursor() as cursor:
            cursor.execute(script)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()

    @property
    def closed(self) -> bool:
        return bool(self._conn.closed)

    def __enter__(self) -> PgConnection:
        """``with conn:`` is a transaction, committed on a clean exit."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is None:
            self._conn.commit()
        else:
            self._conn.rollback()
        return False
