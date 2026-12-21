"""SQLite-backed vector store.

One file, one connection, no external services. Everything the RAG engine
needs to persist lives here: documents, their chunks and float32 vectors,
conversations, messages and feedback.

Concurrency model: a single ``sqlite3`` connection opened with
``check_same_thread=False`` (FastAPI runs handlers on a worker pool) plus one
re-entrant lock that serialises access. Writes are always locked; the same
lock covers reads because a connection shared between threads is not safe for
interleaved cursors, and at this scale the lock is free.

Retrieval never holds that lock while it scores: a per-corpus-version snapshot
(the dense matrix, the chunk metadata and the lexical postings) is built once
outside the lock and reused until :meth:`VectorStore.corpus_version` changes.

Vectors are stored as raw ``float32`` BLOBs - 4 bytes per dimension, no JSON
overhead - and similarity is brute-force cosine over the candidate set with
numpy, which is exact and more than fast enough for a document QA workload.

Read contract: a search never returns a chunk that a *completed* delete has
already removed. Scoring happens on a snapshot outside the lock, so before
handing results back the snapshot is re-validated against the live corpus
version; if a delete or an insert committed meanwhile the search re-scores
against the new version, and after ``_SNAPSHOT_RETRIES`` attempts it drops the
hits whose row is gone (see :meth:`VectorStore._revalidated`). That is what
makes "a user deletes a document while a question about it is in flight"
safe: the answer cannot cite a chunk id that no longer exists.

Vectors must all come from one embedding model, whose space is recorded in the
``vector_space`` table. ``services.reindex`` rebuilds them at startup when the
configured embedder (or ``EMBED_DIM``) no longer matches.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .sentences import STOPWORDS
from .types import WORD_RE, Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

#: Schemes that name a managed server rather than a file on disk.
_PG_SCHEMES = ("postgres://", "postgresql://")


def is_postgres_dsn(value: str) -> bool:
    """Whether a configured location is a Postgres server, not a file path."""
    return value.startswith(_PG_SCHEMES)

__all__ = ["VectorSpaceMismatch", "VectorStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    filename     TEXT NOT NULL DEFAULT '',
    title        TEXT NOT NULL DEFAULT '',
    mime         TEXT NOT NULL DEFAULT 'text/plain',
    size_bytes   INTEGER NOT NULL DEFAULT 0,
    pages        INTEGER NOT NULL DEFAULT 0,
    chunk_count  INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    source       TEXT NOT NULL DEFAULT 'upload',
    status       TEXT NOT NULL DEFAULT 'ready',
    sha256       TEXT,
    stored_path  TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal      INTEGER NOT NULL DEFAULT 0,
    page         INTEGER,
    heading      TEXT,
    text         TEXT NOT NULL,
    vector       BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_ordinal ON chunks(document_id, ordinal);

CREATE TABLE IF NOT EXISTS corpus_generation (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    generation  INTEGER NOT NULL DEFAULT 0
);

INSERT OR IGNORE INTO corpus_generation (id, generation) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS vector_space (
    id     INTEGER PRIMARY KEY CHECK (id = 1),
    space  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,
    conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT NOT NULL,
    content          TEXT NOT NULL DEFAULT '',
    citations        TEXT NOT NULL DEFAULT '[]',
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS feedback (
    id          TEXT PRIMARY KEY,
    message_id  TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    rating      TEXT NOT NULL,
    comment     TEXT,
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_message ON feedback(message_id);
"""

#: Duplicate-upload protection. Partial, so the many documents ingested without
#: a hash (samples, CLI imports of the same file twice) are unaffected.
def _postgres_schema(schema: str) -> str:
    """``_SCHEMA`` in Postgres's dialect.

    Three differences, all mechanical: ``BLOB`` is ``BYTEA``, upsert is spelled
    ``ON CONFLICT``, and there is no implicit ``rowid`` to break a tie on equal
    timestamps, so the two tables ordered that way carry an identity column.
    """
    schema = schema.replace("BLOB NOT NULL", "BYTEA NOT NULL")
    schema = schema.replace(
        "INSERT OR IGNORE INTO corpus_generation (id, generation) VALUES (1, 0);",
        "INSERT INTO corpus_generation (id, generation) VALUES (1, 0)\n"
        "    ON CONFLICT (id) DO NOTHING;",
    )
    for table in ("documents", "messages"):
        schema = schema.replace(
            f"CREATE TABLE IF NOT EXISTS {table} (\n    id ",
            f"CREATE TABLE IF NOT EXISTS {table} (\n"
            f"    seq          BIGINT GENERATED BY DEFAULT AS IDENTITY,\n    id ",
        )
    return schema


_UNIQUE_SHA_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_sha256 "
    "ON documents(sha256) WHERE sha256 IS NOT NULL"
)

#: Columns added after the first release, with their SQL type. ``_migrate``
#: adds whichever ones a database written by an older version is missing.
_ADDED_COLUMNS = (("sha256", "TEXT"), ("stored_path", "TEXT"))

#: SQL condition: the chunk holds a character outside ASCII.
_NON_ASCII = "text GLOB '*[^' || char(1) || '-' || char(127) || ']*'"
#: The same test for Postgres, which has no GLOB.
_NON_ASCII_PG = r"text ~ '[^\x01-\x7F]'"

#: A read that races a write re-scores at most this many times before falling
#: back to dropping the hits whose ``chunks`` row no longer exists.
_SNAPSHOT_RETRIES = 3

_DOCUMENT_COLUMNS = (
    "id",
    "filename",
    "title",
    "mime",
    "size_bytes",
    "pages",
    "chunk_count",
    "created_at",
    "source",
    "status",
    "stored_path",
)

_CHUNK_COLUMNS = """
       c.id            AS id,
       c.document_id   AS document_id,
       c.ordinal       AS ordinal,
       c.page          AS page,
       c.heading       AS heading,
       c.text          AS text,
       d.title         AS document_title
"""

_CHUNK_SELECT = f"""
SELECT {_CHUNK_COLUMNS},
       c.vector        AS vector
  FROM chunks c
  JOIN documents d ON d.id = c.document_id
"""



def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


def _as_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


#: How much of its IDF a function word keeps in lexical search.
STOPWORD_WEIGHT = 0.05


def _tokenise(text: str) -> list[str]:
    """Lowercase alphanumeric tokens - identical to the hashing embedder's."""
    return WORD_RE.findall((text or "").lower())


def _encode_vector(vector: Iterable[float]) -> bytes:
    return np.asarray(list(vector), dtype=np.float32).tobytes()


def _decode_vector(blob: bytes | memoryview | None) -> np.ndarray:
    if not blob:
        return np.zeros(0, dtype=np.float32)
    raw = bytes(blob)
    if len(raw) % 4:
        # A truncated blob (disk corruption, a bad migration) used to raise out
        # of the index build, which silently disabled retrieval for the whole
        # corpus. One unreadable vector is not worth losing every document.
        logger.warning("skipping a vector blob of %d bytes (not a float32 array)", len(raw))
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.float32)


class _CorpusIndex:
    """One immutable snapshot of the whole corpus, reused until it changes.

    Holds the chunk metadata (never the raw BLOBs), one ``(N, dim)`` dense
    matrix and the lexical postings, so a query costs one matrix-vector product
    and one posting-list walk instead of N BLOB decodes and N Python loops.
    """

    __slots__ = (
        "_dimension_warned",
        "document_ids",
        "matrix",
        "norms",
        "ordinals",
        "postings",
        "rows",
        "version",
    )

    def __init__(self, version: int, rows: list[Any]) -> None:
        self.version = version
        #: Set by :meth:`dense_scores`, so a dimension mismatch is reported
        #: once per build instead of once per query.
        self._dimension_warned = False
        #: Chunk metadata (never the raw BLOBs), in ``(document_id, ordinal)`` order.
        self.rows = [VectorStore._chunk_row_dict(row) for row in rows]
        self.document_ids = [row["document_id"] for row in self.rows]
        self.ordinals = np.fromiter(
            (row["ordinal"] for row in self.rows), dtype=np.int64, count=len(self.rows)
        )
        self.matrix = _stack(row["vector"] for row in rows)
        self.norms = np.linalg.norm(self.matrix, axis=1) if self.matrix.size else np.zeros(0)
        self.postings = _postings(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def scope_mask(self, document_ids: Sequence[str] | None) -> np.ndarray:
        """Boolean mask of the rows that belong to ``document_ids`` (all if None)."""
        if document_ids is None:
            return np.ones(len(self.rows), dtype=bool)
        wanted = {_as_text(document_id) for document_id in document_ids}
        return np.fromiter(
            (document_id in wanted for document_id in self.document_ids),
            dtype=bool,
            count=len(self.rows),
        )

    def dense_scores(self, query: np.ndarray) -> np.ndarray:
        """Cosine similarity of every row against a unit-norm ``query``.

        A query whose dimension differs from the stored vectors is fitted by
        truncation or zero-padding (:func:`_fit_columns`) and warned about once
        per build: the scores are then computed on a prefix of the real
        vectors and are not comparable with the embedder's own.
        """
        stored = self.matrix.shape[1]
        if query.size != stored and not self._dimension_warned:
            self._dimension_warned = True
            logger.warning(
                "query vector has %d dimensions but the stored vectors have %d: "
                "scoring on a %s vector, so similarities no longer mean what the "
                "embedder computes. Changing EMBED_DIM does not re-embed the "
                "existing corpus - delete and re-ingest the documents after a "
                "dimension change.",
                query.size,
                stored,
                "truncated" if stored > query.size else "zero-padded",
            )
        matrix = _fit_columns(self.matrix, query.size)
        norms = self.norms if matrix is self.matrix else np.linalg.norm(matrix, axis=1)
        live = norms > 0
        safe = np.where(live, norms, 1.0).astype(np.float32)
        scores = (matrix @ query.astype(np.float32)) / safe
        # A zero vector has no direction: it can never match, and it must not
        # be reported as a 0.0 similarity either.
        return np.where(live, scores, -np.inf).astype(np.float32)


def _stack(blobs: Iterable[bytes | memoryview | None]) -> np.ndarray:
    """Decode stored vectors into one ``(N, dim)`` matrix (zero-padded to the max dim)."""
    vectors = [_decode_vector(blob) for blob in blobs]
    dim = max((vector.size for vector in vectors), default=0)
    matrix = np.zeros((len(vectors), dim), dtype=np.float32)
    for index, vector in enumerate(vectors):
        matrix[index, : vector.size] = vector
    return matrix


def _fit_columns(matrix: np.ndarray, dim: int) -> np.ndarray:
    """Truncate or zero-pad a matrix to ``dim`` columns (dimension migration).

    A fidelity fallback, not a migration: a corpus embedded at one dimension
    and queried at another is scored on a truncated (or zero-padded) prefix of
    each vector, so the same chunk's cosine moves - an all-ones 4-d chunk
    scores 1.0 against a 4-d query and 0.5 against a 16-d one. ``EMBED_DIM``
    is part of the storage format, so changing it requires re-ingesting every
    document; :meth:`_CorpusIndex.dense_scores` warns the first time it has to
    fit the columns of a build.
    """
    current = matrix.shape[1]
    if current == dim:
        return matrix
    if current > dim:
        return matrix[:, :dim]
    padded = np.zeros((matrix.shape[0], dim), dtype=np.float32)
    padded[:, :current] = matrix
    return padded


def _postings(rows: list[dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Inverted index: term -> (row positions, term frequency), positions ascending."""
    inverted: dict[str, dict[int, int]] = {}
    for position, row in enumerate(rows):
        for token, frequency in Counter(_tokenise(row.get("text", ""))).items():
            inverted.setdefault(token, {})[position] = frequency
    return {
        term: (
            np.fromiter(positions.keys(), dtype=np.int64, count=len(positions)),
            np.fromiter(positions.values(), dtype=np.float64, count=len(positions)),
        )
        for term, positions in inverted.items()
    }


def _rank(corpus: _CorpusIndex, candidates: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Candidate row positions by descending score, ties broken by ``ordinal``."""
    return candidates[np.lexsort((corpus.ordinals[candidates], -scores))]


class VectorSpaceMismatch(ValueError):
    """The new vectors cannot be compared with the ones already stored."""


class VectorStore:
    """Persistence + similarity search for the whole RAG engine."""

    #: Directory that ``stored_path`` values are allowed to live in. Set by the
    #: ingestor (the component that writes those files); when it is ``None``
    #: nothing is ever unlinked.
    upload_dir: Path | None = None

    def __init__(self, db_path: Path | str) -> None:
        raw_path = str(db_path)
        # A serverless host has no writable disk, so the same store runs on a
        # managed Postgres there. The connection string is the only signal.
        self.is_postgres = is_postgres_dsn(raw_path)
        self._in_memory = raw_path == ":memory:"
        self.db_path = Path(raw_path) if not self._in_memory else Path(":memory:")

        self._lock = threading.RLock()
        self._index_lock = threading.Lock()
        self._index: _CorpusIndex | None = None
        self._conn: sqlite3.Connection | None = None
        if self.is_postgres:
            self._open_postgres(raw_path)
            return
        try:
            if not self._in_memory:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                ":memory:" if self._in_memory else str(self.db_path),
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._configure()
            self.init_schema()
        except (sqlite3.Error, OSError) as exc:
            # A read-only file, a read-only *directory* (WAL has to create the
            # -wal/-shm files next to the database) or an unwritable parent used
            # to surface as a bare OperationalError from three frames down, with
            # no hint of which path was at fault. Name the path and the fix.
            if self._conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.close()
                self._conn = None
            raise RuntimeError(
                f"cannot open the document store at {self.db_path}: {exc}. "
                "The database file and the directory that contains it must both "
                "be writable by this process: SQLite creates -wal and -shm files "
                "next to the database, so a read-only directory is fatal even "
                "when the file itself is writable."
            ) from exc

    def _open_postgres(self, dsn: str) -> None:
        """Open the managed database, naming the host when it will not answer."""
        from .pgconn import PgConnection  # psycopg is only needed on this path

        try:
            self._conn = PgConnection(dsn)
        except Exception as exc:
            raise RuntimeError(
                f"cannot open the document store on Postgres: {exc}. "
                "Check that DATABASE_URL names a reachable server and that its "
                "credentials are current."
            ) from exc
        self.init_schema()

    #: Name to order by when two rows share a timestamp.
    @property
    def _rowid(self) -> str:
        return "seq" if self.is_postgres else "rowid"

    @property
    def _non_ascii(self) -> str:
        return _NON_ASCII_PG if self.is_postgres else _NON_ASCII

    def _begin_write(self) -> None:
        """Take the write lock before a read-then-write that must not race.

        ``BEGIN IMMEDIATE`` is SQLite's way of saying "acquire the write lock
        now" rather than on the first write, which is what closes the gap
        between the generation check and the update. Postgres has no such
        statement and needs none: psycopg already holds an open transaction,
        and these statements read rows they then write, so the server takes
        the row locks itself.
        """
        if not self.is_postgres:
            self._conn.execute("BEGIN IMMEDIATE")

    @property
    def integrity_error(self) -> type[BaseException]:
        return self._conn.IntegrityError if self.is_postgres else sqlite3.IntegrityError

    # ------------------------------------------------------------------ #
    # setup
    # ------------------------------------------------------------------ #
    def _configure(self) -> None:
        if self.is_postgres:
            return  # PRAGMAs are SQLite's; Postgres is configured server-side
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")

    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist (idempotent)."""
        schema = _postgres_schema(_SCHEMA) if self.is_postgres else _SCHEMA
        with self._lock, self._conn:  # single transaction
            self._conn.executescript(schema)
        self._migrate()
        with self._lock, self._conn:
            self._create_unique_sha_index()

    def _create_unique_sha_index(self) -> None:
        """Create the duplicate-upload index, resolving legacy duplicates first.

        A database written before the index existed can already hold two rows
        with the same ``sha256``. ``CREATE UNIQUE INDEX`` then fails, and the
        store used to carry on *without* any protection - forever, re-warning
        on every start - so a third copy of the same content was accepted and
        ``get_document_by_sha256`` returned an arbitrary row. Keeping the newest
        row per hash (its chunks cascade away with the others) restores the one
        row per ``sha256`` invariant that dedupe depends on.

        The caller must hold ``self._lock`` and a transaction.
        """
        try:
            self._conn.execute(_UNIQUE_SHA_INDEX)
            return
        except self.integrity_error:
            # Postgres aborts the whole transaction on a failed statement.
            if self.is_postgres:
                self._conn.rollback()
        row_id = self._rowid
        removed = self._conn.execute(
            f"DELETE FROM documents WHERE sha256 IS NOT NULL AND {row_id} NOT IN "
            f"(SELECT MAX({row_id}) FROM documents WHERE sha256 IS NOT NULL GROUP BY sha256)"
        ).rowcount
        logger.warning(
            "documents.sha256 contained duplicates: removed %d older row(s) and "
            "re-created the unique index",
            removed,
        )
        self._conn.execute(_UNIQUE_SHA_INDEX)

    def _migrate(self) -> None:
        """Add the columns a database written by an older version is missing.

        Missing *tables* are created by ``_SCHEMA``; a missing *column* needs an
        ``ALTER TABLE``. A database predating ``sha256`` used to crash the
        constructor here, because the unique index below references a column
        that did not exist yet.
        """
        with self._lock:
            if self.is_postgres:
                columns = {
                    row["column_name"]
                    for row in self._conn.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'documents'"
                    ).fetchall()
                }
            else:
                columns = {
                    row["name"]
                    for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
                }
        for name, sql_type in _ADDED_COLUMNS:
            if name in columns:
                continue
            with self._lock, self._conn:
                self._conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {sql_type}")
            logger.info("migrated documents: added the %s column", name)

    def ping(self) -> bool:
        """Cheap liveness probe: the file still exists and answers a query.

        SQLite keeps serving a deleted file through its open handle, so the
        existence check is what catches ``rm db.sqlite3`` while the app runs —
        otherwise health reported "ok" for a database that was gone.
        """
        try:
            if not self.is_postgres and not Path(self.db_path).exists():
                return False
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            logger.warning("store ping failed", exc_info=True)
            return False

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            try:
                self._conn.close()
            except Exception as exc:  # pragma: no cover - close is best effort
                logger.debug("error closing store: %s", exc)

    # ------------------------------------------------------------------ #
    # corpus version
    # ------------------------------------------------------------------ #
    def corpus_version(self) -> int:
        """Monotonically increasing counter bumped by every add and delete.

        Any cache keyed on the corpus (the answer cache, the retrieval index)
        can be validated against this instead of a row count, which cannot tell
        "deleted A and added B" from "nothing happened".
        """
        with self._lock:
            return self._read_generation()

    def _read_generation(self) -> int:
        """Read the counter. The caller must hold ``self._lock``."""
        row = self._conn.execute(
            "SELECT generation FROM corpus_generation WHERE id = 1"
        ).fetchone()
        return int(row["generation"]) if row else 0

    def _bump_generation(self) -> None:
        """Bump the counter. The caller must hold ``self._lock`` and a transaction.

        An upsert, not an ``UPDATE``: this row is the *only* invalidation
        mechanism, so a database restored from a partial dump that omitted the
        one-row table froze the counter at 0 forever - ``UPDATE ... WHERE id = 1``
        matched nothing and every read kept serving the index built at version 0.
        Re-creating the row on the first bump makes the counter self-healing.
        """
        self._conn.execute(
            "INSERT INTO corpus_generation (id, generation) VALUES (1, 1) "
            "ON CONFLICT(id) DO UPDATE SET generation = corpus_generation.generation + 1"
        )

    # ------------------------------------------------------------------ #
    # vector space
    # ------------------------------------------------------------------ #
    def vector_space(self) -> str | None:
        """The embedder space of the stored vectors; ``None`` when never recorded."""
        with self._lock:
            row = self._conn.execute("SELECT space FROM vector_space WHERE id = 1").fetchone()
        return row["space"] if row else None

    def set_vector_space(self, space: str) -> None:
        """Record which space the stored vectors are in."""
        with self._lock, self._conn:
            self._write_vector_space(space)

    def _write_vector_space(self, space: str) -> None:
        """The caller must hold ``self._lock`` and a transaction."""
        self._conn.execute(
            "INSERT INTO vector_space (id, space) VALUES (1, ?) "
            "ON CONFLICT(id) DO UPDATE SET space = excluded.space",
            (space,),
        )

    def sample_chunk(self) -> tuple[str, np.ndarray]:
        """The text and vector of one chunk, the longest pure-ASCII one if any."""
        with self._lock:
            row = self._conn.execute(
                f"SELECT text, vector FROM chunks ORDER BY {self._non_ascii}, length(text) DESC LIMIT 1"
            ).fetchone()
        return row["text"], _decode_vector(row["vector"])

    def has_non_ascii_text(self) -> bool:
        with self._lock:
            row = self._conn.execute(f"SELECT 1 FROM chunks WHERE {self._non_ascii} LIMIT 1").fetchone()
        return row is not None

    def chunk_texts(self) -> tuple[int, list[tuple[str, str]]]:
        """The corpus version and every chunk's ``(id, text)``."""
        with self._lock:
            version = self._read_generation()
            rows = self._conn.execute("SELECT id, text FROM chunks").fetchall()
        return version, [(row["id"], row["text"]) for row in rows]

    def replace_vectors(
        self, vectors: dict[str, list[float]], space: str, version: int
    ) -> None:
        """Swap every vector for one in ``space``, or change nothing at all.

        ``version`` is what :meth:`chunk_texts` returned: if another process has
        changed the library since, some chunk would keep its old vector.
        """
        rows = [(_encode_vector(vector), chunk_id) for chunk_id, vector in vectors.items()]
        with self._lock, self._conn:
            self._begin_write()
            if self._read_generation() != version:
                raise RuntimeError("the library changed while it was being re-embedded")
            self._conn.executemany("UPDATE chunks SET vector = ? WHERE id = ?", rows)
            self._write_vector_space(space)
            self._bump_generation()

    # ------------------------------------------------------------------ #
    # documents + chunks
    # ------------------------------------------------------------------ #
    def add_document(
        self,
        meta: dict,
        chunks: list[Chunk],
        vectors: list[list[float]],
        space: str | None = None,
    ) -> str:
        """Insert a document with its chunks and vectors; returns the document id.

        ``space`` names the embedder space of ``vectors``. The first document
        records it; :class:`VectorSpaceMismatch` refuses a different one later.

        Raises :class:`sqlite3.IntegrityError` when ``meta["sha256"]`` is already
        present (the transaction is rolled back): the caller decides what a
        duplicate means, this method never guesses.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks ({len(chunks)}) and vectors ({len(vectors)}) must be the same length"
            )

        document_id = _as_text(meta.get("id")) or _new_id()
        created_at = meta.get("created_at")
        created_text = created_at if isinstance(created_at, str) else _utc_now()
        stored_path = _as_text(meta.get("stored_path"))

        document_row = (
            document_id,
            _as_text(meta.get("filename")),
            _as_text(meta.get("title")) or _as_text(meta.get("filename")) or "Untitled document",
            _as_text(meta.get("mime"), "text/plain"),
            _as_int(meta.get("size_bytes")),
            _as_int(meta.get("pages")),
            len(chunks),
            created_text,
            _as_text(meta.get("source"), "upload"),
            _as_text(meta.get("status"), "ready"),
            meta.get("sha256"),
            # Absolute: a relative path is only meaningful against the cwd of
            # whoever wrote it, and resolving it at delete time against a
            # different cwd leaked the file (or pointed the guard at the wrong
            # one). Resolving here, at write time, is the same cwd the ingestor
            # meant.
            str(Path(stored_path).resolve()) if stored_path else None,
        )

        chunk_rows: list[tuple[Any, ...]] = []
        chunk_ids: list[str] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk_id = chunk.id or _new_id()
            chunk_ids.append(chunk_id)
            chunk_rows.append(
                (
                    chunk_id,
                    document_id,
                    int(chunk.ordinal),
                    chunk.page,
                    chunk.heading,
                    chunk.text,
                    _encode_vector(vector),
                )
            )

        with self._lock, self._conn:
            if space is not None:
                self._begin_write()
                if self._conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None:
                    self._write_vector_space(space)
                elif self.vector_space() != space:
                    raise VectorSpaceMismatch(f"the library is not in vector space {space}")
            self._conn.execute(
                """
                    INSERT INTO documents
                        (id, filename, title, mime, size_bytes, pages, chunk_count,
                         created_at, source, status, sha256, stored_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                document_row,
            )
            self._conn.executemany(
                """
                    INSERT INTO chunks
                        (id, document_id, ordinal, page, heading, text, vector)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                chunk_rows,
            )
            self._bump_generation()
        # Only now, after the commit: the caller's objects must never carry ids
        # for rows a rollback removed (a caller that logs or re-uses them would
        # hand out citations that resolve to nothing).
        for chunk, chunk_id in zip(chunks, chunk_ids, strict=True):
            chunk.id = chunk_id
            chunk.document_id = document_id
        logger.info(
            "stored document %s (%s) with %d chunks",
            document_id,
            document_row[2],
            len(chunk_rows),
        )
        return document_id

    def list_documents(self) -> list[dict]:
        """All documents, newest first."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {', '.join(_DOCUMENT_COLUMNS)} FROM documents "
                f"ORDER BY created_at DESC, {self._rowid} DESC"
            ).fetchall()
        return [self._document_dict(row) for row in rows]

    def get_document(self, document_id: str) -> dict | None:
        """One document by id, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                f"SELECT {', '.join(_DOCUMENT_COLUMNS)} FROM documents WHERE id = ?",
                (_as_text(document_id),),
            ).fetchone()
        return self._document_dict(row) if row else None

    def get_document_by_sha256(self, sha256: str) -> dict | None:
        """Look a document up by content hash (used for duplicate detection)."""
        with self._lock:
            row = self._conn.execute(
                f"SELECT {', '.join(_DOCUMENT_COLUMNS)} FROM documents WHERE sha256 = ?",
                (_as_text(sha256),),
            ).fetchone()
        return self._document_dict(row) if row else None

    def rename_document(self, document_id: str, title: str) -> bool:
        """Change a document's title; ``False`` when the id is unknown.

        The title is part of every search result, so this is a corpus change:
        the bump drops the cached index and every cached answer quoting it.
        """
        with self._lock, self._conn:
            renamed = self._conn.execute(
                "UPDATE documents SET title = ? WHERE id = ?", (title, _as_text(document_id))
            ).rowcount
            if renamed:
                self._bump_generation()
        return renamed > 0

    def document_file(self, document_id: str) -> Path | None:
        """The original upload on disk, or ``None`` when none was kept."""
        with self._lock:
            row = self._conn.execute(
                "SELECT stored_path FROM documents WHERE id = ?", (_as_text(document_id),)
            ).fetchone()
        return self._stored_file(row["stored_path"]) if row else None

    def _stored_file(self, stored_path: str | None) -> Path | None:
        """``stored_path`` as an existing file inside ``upload_dir``, else ``None``."""
        if not stored_path or self.upload_dir is None:
            return None
        target = Path(stored_path).resolve()
        if not target.is_relative_to(Path(self.upload_dir).resolve()) or not target.is_file():
            return None
        return target

    def delete_document(self, document_id: str) -> bool:
        """Delete a document, its chunks and the upload file it was read from."""
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT stored_path FROM documents WHERE id = ?",
                (_as_text(document_id),),
            ).fetchone()
            if row is None:
                return False
            self._conn.execute("DELETE FROM documents WHERE id = ?", (_as_text(document_id),))
            self._bump_generation()
        stored_path = row["stored_path"]
        logger.info("deleted document %s", document_id)
        # After the commit: a file that cannot be removed is a leak, not a
        # reason to keep the row.
        self._unlink_stored(stored_path)
        return True

    def _unlink_stored(self, stored_path: str | None) -> None:
        """Remove an upload file, but only if it really lives under ``upload_dir``.

        ``add_document`` stores an absolute path, so this is cwd-independent for
        every row written by this version. A row written by an older version can
        still hold a relative path; it is resolved against the current working
        directory (the best reference point left) and refused by the guard when
        that lands outside ``upload_dir`` - a leak, never a wrong deletion.
        """
        if not stored_path or self.upload_dir is None:
            return
        root = Path(self.upload_dir).resolve()
        target = Path(stored_path).resolve()
        if target == root or not target.is_relative_to(root):
            logger.warning("refusing to delete %s: outside the upload directory", stored_path)
            return
        try:
            target.unlink()
        except FileNotFoundError:
            logger.debug("stored upload %s was already gone", target)
        except OSError:
            logger.warning("could not remove stored upload %s", target, exc_info=True)

    def count_chunks(self) -> int:
        """Total number of chunks in the index."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"]) if row else 0

    def all_chunks(self, document_ids: list[str] | None = None) -> list[dict]:
        """Every chunk, optionally restricted to some documents, with vectors.

        An explicit empty list means "no documents" and returns nothing: it must
        not be read as "all documents", and it must not reach SQL as ``IN ()``.
        """
        if document_ids is not None and not document_ids:
            return []
        query = _CHUNK_SELECT
        params: list[Any] = []
        if document_ids is not None:
            placeholders = ", ".join("?" for _ in document_ids)
            query += f" WHERE c.document_id IN ({placeholders})"
            params.extend(_as_text(doc_id) for doc_id in document_ids)
        query += " ORDER BY c.document_id, c.ordinal"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._chunk_row_dict(row, include_vector=True) for row in rows]

    def chunk_position(self, document_id: str, chunk_id: str) -> int | None:
        """How many chunks of the document precede ``chunk_id``; ``None`` if it has no such chunk."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT (SELECT COUNT(*) FROM chunks p
                         WHERE p.document_id = c.document_id
                           AND (p.ordinal, p.id) < (c.ordinal, c.id)) AS position
                  FROM chunks c
                 WHERE c.id = ? AND c.document_id = ?
                """,
                (_as_text(chunk_id), _as_text(document_id)),
            ).fetchone()
        return int(row["position"]) if row else None

    def chunk_page(self, document_id: str, offset: int, limit: int) -> list[dict]:
        """One page of a document's chunks in reading order, without vectors."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ordinal, page, heading, text FROM chunks "
                "WHERE document_id = ? ORDER BY ordinal, id LIMIT ? OFFSET ?",
                (_as_text(document_id), limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ #
    # search
    # ------------------------------------------------------------------ #
    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Brute-force cosine similarity search over the (filtered) index.

        ``min_score`` is an inclusive floor on the dense cosine, compared in
        ``float64``: the scores are ``float32`` (that is how vectors are stored)
        and they are widened for the comparison, so a threshold finer than the
        ``float32`` resolution around a score is honoured instead of being
        rounded onto it. Cast the score, never the caller's floor.

        The results are re-validated against the live corpus before they are
        returned - see :meth:`_revalidated`.
        """
        if top_k <= 0:
            return []
        query = np.asarray(list(vector), dtype=np.float32).ravel()
        if query.size == 0:
            return []
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0.0:
            return []
        unit_query = query / query_norm
        return self._revalidated(
            lambda: self._dense_hits(unit_query, top_k, document_ids, min_score)
        )

    def _dense_hits(
        self,
        query: np.ndarray,
        top_k: int,
        document_ids: list[str] | None,
        min_score: float,
    ) -> tuple[int, list[RetrievedChunk]]:
        """Score ``query`` against one snapshot; returns ``(version, hits)``."""
        corpus = self._corpus()
        if not len(corpus):
            return corpus.version, []

        scores = corpus.dense_scores(query)
        mask = corpus.scope_mask(document_ids)
        scores = np.where(mask, scores, -np.inf)
        comparable = scores.astype(np.float64)
        candidates = np.flatnonzero((comparable >= min_score) & np.isfinite(comparable))
        if not candidates.size:
            return corpus.version, []
        ordered = _rank(corpus, candidates, scores[candidates])[:top_k]
        return corpus.version, [
            self._to_retrieved(
                corpus.rows[position],
                score=float(scores[position]),
                dense_score=float(scores[position]),
            )
            for position in ordered
        ]

    def keyword_search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """IDF-weighted lexical search over chunk text (no vector needed).

        The results are re-validated against the live corpus exactly as
        :meth:`search` does - see :meth:`_revalidated`.
        """
        if top_k <= 0:
            return []
        query_terms = list(dict.fromkeys(_tokenise(query)))
        if not query_terms:
            return []
        return self._revalidated(lambda: self._keyword_hits(query_terms, top_k, document_ids))

    def _keyword_hits(
        self,
        query_terms: list[str],
        top_k: int,
        document_ids: list[str] | None,
    ) -> tuple[int, list[RetrievedChunk]]:
        """Score ``query_terms`` against one snapshot; returns ``(version, hits)``."""
        corpus = self._corpus()
        total = len(corpus)
        if not total:
            return corpus.version, []

        mask = corpus.scope_mask(document_ids)
        in_scope = int(mask.sum())
        if not in_scope:
            return corpus.version, []

        weights: dict[str, float] = {}
        for term in query_terms:
            postings = corpus.postings.get(term)
            if postings is None:
                continue
            document_frequency = int(mask[postings[0]].sum())
            if document_frequency:
                # A function word still breaks ties, but "when does the ... and
                # what if it" must never outweigh the one word that matters:
                # a long book matches them everywhere, a short note once.
                weight = _idf(document_frequency, in_scope)
                weights[term] = weight * STOPWORD_WEIGHT if term in STOPWORDS else weight
        if sum(weights.values()) <= 0:
            return corpus.version, []

        matched = np.zeros(total, dtype=np.float64)
        for term in query_terms:
            weight = weights.get(term)
            if weight is None:
                continue
            positions, frequencies = corpus.postings[term]
            keep = mask[positions]
            if not keep.any():
                continue
            # sublinear tf: a term repeated 10x is not 10x as relevant
            matched[positions[keep]] += weight * np.minimum(
                1.0, 1.0 + np.log1p(frequencies[keep]) / 4.0
            )

        candidates = np.flatnonzero(matched > 0.0)
        if not candidates.size:
            return corpus.version, []
        # Normalise by the best match in this query. Dividing by
        # ``sum(weights)`` clipped every chunk that covered the whole query to
        # exactly 1.0, so a term appearing ten times scored the same as one
        # appearance and the ordering fell back to ordinal.
        best = float(matched[candidates].max())
        normalised = np.minimum(1.0, matched / best)
        ordered = _rank(corpus, candidates, normalised[candidates])[:top_k]
        return corpus.version, [
            self._to_retrieved(
                corpus.rows[position],
                score=float(normalised[position]),
                lexical_score=float(normalised[position]),
            )
            for position in ordered
        ]

    # ------------------------------------------------------------------ #
    # retrieval index
    # ------------------------------------------------------------------ #
    def _revalidated(
        self,
        produce: Callable[[], tuple[int, list[RetrievedChunk]]],
    ) -> list[RetrievedChunk]:
        """Return hits scored on a snapshot that is still the live corpus.

        ``produce`` scores one snapshot and reports the version it used. The
        contract is that no hit outlives the snapshot it was scored on: if a
        delete (or an insert) committed while we were scoring, the snapshot is
        stale and we re-score against the new version, up to
        ``_SNAPSHOT_RETRIES`` times. If the corpus is *still* moving after that,
        the hits are filtered against the live ``chunks`` table, so a chunk id
        that a completed delete removed is never handed back.

        This is the "delete while a read is in flight" guarantee: a caller can
        always resolve every returned ``chunk_id``, and a question asked while
        its document is being deleted cannot be grounded in that document.
        """
        results: list[RetrievedChunk] = []
        for _ in range(_SNAPSHOT_RETRIES):
            version, results = produce()
            if self._is_live(version):
                return results
        return self._drop_deleted(results)

    def _is_live(self, version: int) -> bool:
        """True when ``version`` is still the committed corpus version."""
        with self._lock:
            return self._read_generation() == version

    def _drop_deleted(self, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Drop the hits whose ``chunks`` row is gone (last-resort re-check)."""
        if not results:
            return []
        chunk_ids = list(dict.fromkeys(result.chunk_id for result in results))
        placeholders = ", ".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM chunks WHERE id IN ({placeholders})", chunk_ids
            ).fetchall()
        live = {row["id"] for row in rows}
        return [result for result in results if result.chunk_id in live]

    def _corpus(self) -> _CorpusIndex:
        """The cached corpus snapshot, rebuilt only when the version moves."""
        cached = self._index
        if cached is not None:
            with self._lock:
                if self._read_generation() == cached.version:
                    return cached

        # Re-check inside the build lock: ten concurrent cold requests used to
        # build the whole index ten times (867 ms wall for a burst that needs one).
        with self._index_lock:
            current = self._index
            if current is not None and current.version == self._read_generation():
                return current
            with self._lock:  # fetch only; scoring happens outside the lock
                version = self._read_generation()
                rows = self._conn.execute(
                    _CHUNK_SELECT + " ORDER BY c.document_id, c.ordinal"
                ).fetchall()
            self._index = _CorpusIndex(version, rows)
            return self._index

    # ------------------------------------------------------------------ #
    # conversations
    # ------------------------------------------------------------------ #
    def create_conversation(self, title: str = "New conversation") -> str:
        """Create a conversation and return its id."""
        conversation_id = _new_id()
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    conversation_id,
                    _as_text(title, "New conversation") or "New conversation",
                    now,
                    now,
                ),
            )
        return conversation_id

    def list_conversations(self) -> list[dict]:
        """All conversations with message counts, most recently active first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id AS id, c.title AS title, c.created_at AS created_at,
                       c.updated_at AS updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id)
                           AS message_count
                  FROM conversations c
                 ORDER BY c.updated_at DESC, c.created_at DESC
                """
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "message_count": int(row["message_count"]),
            }
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> dict | None:
        """One conversation with its messages in chronological order."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (_as_text(conversation_id),),
            ).fetchone()
            if row is None:
                return None
            message_rows = self._conn.execute(
                f"""
                SELECT id, conversation_id, role, content, citations, created_at
                  FROM messages
                 WHERE conversation_id = ?
                 ORDER BY created_at ASC, {self._rowid} ASC
                """,
                (_as_text(conversation_id),),
            ).fetchall()

        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": [self._message_dict(message) for message in message_rows],
        }

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[dict] | None = None,
    ) -> str:
        """Append a message to a conversation and return its id."""
        with self._lock:
            if not self._conversation_exists(conversation_id):
                raise ValueError(f"unknown conversation_id: {conversation_id!r}")
            with self._conn:
                return self._insert_message(conversation_id, role, content, citations)

    def add_turn(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        citations: list[dict] | None = None,
    ) -> str | None:
        """Append a question and its answer together; returns the answer's id.

        One transaction under one lock: simultaneous turns in a conversation
        cannot interleave, and a failed write leaves no question without its
        answer. ``None`` when the conversation does not exist.
        """
        with self._lock:
            if not self._conversation_exists(conversation_id):
                return None
            with self._conn:
                self._insert_message(conversation_id, "user", question)
                return self._insert_message(conversation_id, "assistant", answer, citations)

    def _conversation_exists(self, conversation_id: str) -> bool:
        """The caller must hold ``self._lock``."""
        row = self._conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (_as_text(conversation_id),)
        ).fetchone()
        return row is not None

    def _insert_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[dict] | None = None,
    ) -> str:
        """Write one message. The caller must hold the lock and a transaction."""
        message_id = _new_id()
        now = _utc_now()
        self._conn.execute(
            """
            INSERT INTO messages
                (id, conversation_id, role, content, citations, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                _as_text(conversation_id),
                _as_text(role, "user"),
                content or "",
                json.dumps(list(citations or []), ensure_ascii=False),
                now,
            ),
        )
        self._conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, _as_text(conversation_id)),
        )
        return message_id

    def touch_conversation_title(self, conversation_id: str, title: str) -> bool:
        """Rename a conversation; ``False`` when it is unknown or the title is blank.

        ``updated_at`` is left alone: it orders the list by last message, and a
        rename is not a message.
        """
        cleaned = (title or "").strip()
        if not cleaned:
            return False
        with self._lock, self._conn:
            return (
                self._conn.execute(
                    "UPDATE conversations SET title = ? WHERE id = ?",
                    (cleaned[:120], _as_text(conversation_id)),
                ).rowcount
                > 0
            )

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation; its messages and their feedback cascade away."""
        with self._lock, self._conn:
            return (
                self._conn.execute(
                    "DELETE FROM conversations WHERE id = ?", (_as_text(conversation_id),)
                ).rowcount
                > 0
            )

    def add_feedback(self, message_id: str, rating: str, comment: str | None) -> None:
        """Record a thumbs up/down on an assistant message."""
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM messages WHERE id = ?", (_as_text(message_id),)
            ).fetchone()
            if exists is None:
                raise ValueError(f"unknown message_id: {message_id!r}")
            with self._conn:
                self._conn.execute(
                    "INSERT INTO feedback (id, message_id, rating, comment, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (_new_id(), _as_text(message_id), _as_text(rating, "up"), comment, _utc_now()),
                )

    # ------------------------------------------------------------------ #
    # row helpers
    # ------------------------------------------------------------------ #
    def _document_dict(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "title": row["title"],
            "mime": row["mime"],
            "size_bytes": int(row["size_bytes"]),
            "pages": int(row["pages"]),
            "chunk_count": int(row["chunk_count"]),
            "created_at": row["created_at"],
            "source": row["source"],
            "status": row["status"],
            "has_file": self._stored_file(row["stored_path"]) is not None,
        }

    @staticmethod
    def _chunk_row_dict(row: sqlite3.Row, include_vector: bool = False) -> dict:
        data = {
            "id": row["id"],
            "chunk_id": row["id"],
            "document_id": row["document_id"],
            "document_title": row["document_title"],
            "ordinal": int(row["ordinal"]),
            "page": row["page"],
            "heading": row["heading"],
            "text": row["text"],
        }
        if include_vector:
            data["vector"] = row["vector"]
        return data

    @staticmethod
    def _to_retrieved(
        row: dict,
        score: float,
        dense_score: float = 0.0,
        lexical_score: float = 0.0,
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=row["id"],
            document_id=row["document_id"],
            document_title=row.get("document_title") or "Untitled document",
            text=row.get("text") or "",
            ordinal=int(row.get("ordinal") or 0),
            page=row.get("page"),
            heading=row.get("heading"),
            score=float(score),
            dense_score=float(dense_score),
            lexical_score=float(lexical_score),
        )

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> dict:
        try:
            citations = json.loads(row["citations"] or "[]")
        except (json.JSONDecodeError, TypeError):
            citations = []
        if not isinstance(citations, list):
            citations = []
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "citations": citations,
            "created_at": row["created_at"],
        }


def _idf(document_frequency: int, total: int) -> float:
    """Smoothed inverse document frequency, always >= 1 for present terms."""
    return 1.0 + float(np.log((total + 1.0) / (document_frequency + 1.0)))
