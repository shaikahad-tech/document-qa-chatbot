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
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .types import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

__all__ = ["VectorStore"]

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
_UNIQUE_SHA_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_sha256 "
    "ON documents(sha256) WHERE sha256 IS NOT NULL"
)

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

#: The lexical tokeniser: runs of lower-case letters and digits. It must stay
#: identical to the hashing embedder's tokeniser, or the dense and lexical
#: sides of a hybrid query would be looking at different words.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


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


def _tokenise(text: str) -> list[str]:
    """Lowercase alphanumeric tokens - identical to the hashing embedder's."""
    return _TOKEN_RE.findall((text or "").lower())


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

    __slots__ = ("document_ids", "matrix", "norms", "ordinals", "postings", "rows", "version")

    def __init__(self, version: int, rows: list[Any]) -> None:
        self.version = version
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
        """Cosine similarity of every row against a unit-norm ``query``."""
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
    """Truncate or zero-pad a matrix to ``dim`` columns (dimension migration)."""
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


class VectorStore:
    """Persistence + similarity search for the whole RAG engine."""

    #: Directory that ``stored_path`` values are allowed to live in. Set by the
    #: ingestor (the component that writes those files); when it is ``None``
    #: nothing is ever unlinked.
    upload_dir: Path | None = None

    def __init__(self, db_path: Path | str) -> None:
        raw_path = str(db_path)
        self._in_memory = raw_path == ":memory:"
        self.db_path = Path(raw_path) if not self._in_memory else Path(":memory:")
        if not self._in_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._index_lock = threading.Lock()
        self._index: _CorpusIndex | None = None
        self._conn = sqlite3.connect(
            ":memory:" if self._in_memory else str(self.db_path),
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self.init_schema()

    # ------------------------------------------------------------------ #
    # setup
    # ------------------------------------------------------------------ #
    def _configure(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")

    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist (idempotent)."""
        with self._lock, self._conn:  # single transaction
            self._conn.executescript(_SCHEMA)
        self._migrate()
        try:
            with self._lock, self._conn:
                self._conn.execute(_UNIQUE_SHA_INDEX)
        except sqlite3.IntegrityError:
            # A database written before the index existed can already hold
            # duplicates; creating the index would fail. Keep serving and say so.
            logger.warning(
                "documents.sha256 already contains duplicates: duplicate-upload "
                "protection is inactive until they are removed"
            )

    def _migrate(self) -> None:
        """Add the columns a database written by an older version is missing."""
        with self._lock:
            columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
            }
        if "stored_path" not in columns:
            with self._lock, self._conn:
                self._conn.execute("ALTER TABLE documents ADD COLUMN stored_path TEXT")

    def ping(self) -> bool:
        """Cheap liveness probe: the file still exists and answers a query.

        SQLite keeps serving a deleted file through its open handle, so the
        existence check is what catches ``rm db.sqlite3`` while the app runs —
        otherwise health reported "ok" for a database that was gone.
        """
        try:
            if not Path(self.db_path).exists():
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
            except sqlite3.Error as exc:  # pragma: no cover - close is best effort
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
        """Bump the counter. The caller must hold ``self._lock`` and a transaction."""
        self._conn.execute(
            "UPDATE corpus_generation SET generation = generation + 1 WHERE id = 1"
        )

    # ------------------------------------------------------------------ #
    # documents + chunks
    # ------------------------------------------------------------------ #
    def add_document(
        self,
        meta: dict,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> str:
        """Insert a document with its chunks and vectors; returns the document id.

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
            _as_text(meta.get("stored_path")) or None,
        )

        chunk_rows: list[tuple[Any, ...]] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk_id = chunk.id or _new_id()
            chunk.id = chunk_id
            chunk.document_id = document_id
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
                "ORDER BY created_at DESC, rowid DESC"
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
        """Remove an upload file, but only if it really lives under ``upload_dir``."""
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
        """Brute-force cosine similarity search over the (filtered) index."""
        if top_k <= 0:
            return []
        query = np.asarray(list(vector), dtype=np.float32).ravel()
        if query.size == 0:
            return []
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0.0:
            return []
        query = query / query_norm

        corpus = self._corpus()
        if not len(corpus):
            return []

        scores = corpus.dense_scores(query)
        mask = corpus.scope_mask(document_ids)
        scores = np.where(mask, scores, -np.inf)
        candidates = np.flatnonzero((scores >= min_score) & np.isfinite(scores))
        if not candidates.size:
            return []
        ordered = _rank(corpus, candidates, scores[candidates])[:top_k]
        return [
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
        """IDF-weighted lexical search over chunk text (no vector needed)."""
        if top_k <= 0:
            return []
        query_terms = list(dict.fromkeys(_tokenise(query)))
        if not query_terms:
            return []

        corpus = self._corpus()
        total = len(corpus)
        if not total:
            return []

        mask = corpus.scope_mask(document_ids)
        in_scope = int(mask.sum())
        if not in_scope:
            return []

        weights: dict[str, float] = {}
        for term in query_terms:
            postings = corpus.postings.get(term)
            if postings is None:
                continue
            document_frequency = int(mask[postings[0]].sum())
            if document_frequency:
                weights[term] = _idf(document_frequency, in_scope)
        weight_total = sum(weights.values())
        if weight_total <= 0:
            return []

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
            return []
        # Normalise by the best match in this query. Dividing by ``weight_total``
        # clipped every chunk that covered the whole query to exactly 1.0, so a
        # term appearing ten times scored the same as one appearance and the
        # ordering fell back to ordinal.
        best = float(matched[candidates].max()) or 1.0
        scores = np.minimum(1.0, matched[candidates] / best)
        ordered = _rank(corpus, candidates, scores)[:top_k]
        return [
            self._to_retrieved(
                corpus.rows[position],
                score=float(np.minimum(1.0, matched[position] / best)),
                lexical_score=float(np.minimum(1.0, matched[position] / best)),
            )
            for position in ordered
        ]

    # ------------------------------------------------------------------ #
    # retrieval index
    # ------------------------------------------------------------------ #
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
                """
                SELECT id, conversation_id, role, content, citations, created_at
                  FROM messages
                 WHERE conversation_id = ?
                 ORDER BY created_at ASC, rowid ASC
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
        message_id = _new_id()
        now = _utc_now()
        payload = json.dumps(list(citations or []), ensure_ascii=False)
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (_as_text(conversation_id),)
            ).fetchone()
            if exists is None:
                raise ValueError(f"unknown conversation_id: {conversation_id!r}")
            with self._conn:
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
                        payload,
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, _as_text(conversation_id)),
                )
        return message_id

    def touch_conversation_title(self, conversation_id: str, title: str) -> None:
        """Rename a conversation."""
        cleaned = (title or "").strip()
        if not cleaned:
            return
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (cleaned[:120], _utc_now(), _as_text(conversation_id)),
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
    @staticmethod
    def _document_dict(row: sqlite3.Row) -> dict:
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
