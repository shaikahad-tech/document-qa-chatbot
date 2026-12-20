"""SQLite-backed vector store.

One file, one connection, no external services. Everything the RAG engine
needs to persist lives here: documents, their chunks and float32 vectors,
conversations, messages and feedback.

Concurrency model: a single ``sqlite3`` connection opened with
``check_same_thread=False`` (FastAPI runs handlers on a worker pool) plus one
re-entrant lock that serialises access. Writes are always locked; the same
lock covers reads because a connection shared between threads is not safe for
interleaved cursors, and at this scale the lock is free.

Vectors are stored as raw ``float32`` BLOBs - 4 bytes per dimension, no JSON
overhead - and similarity is brute-force cosine over the candidate set with
numpy, which is exact and more than fast enough for a document QA workload.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .types import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

__all__ = ["VectorStore"]

_TOKEN_RE_DOC = "abcdefghijklmnopqrstuvwxyz0123456789"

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
    sha256       TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal      INTEGER NOT NULL DEFAULT 0,
    page         INTEGER,
    heading      TEXT,
    text         TEXT NOT NULL,
    token_count  INTEGER NOT NULL DEFAULT 0,
    vector       BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_ordinal ON chunks(document_id, ordinal);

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

_CHUNK_SELECT = """
SELECT c.id            AS id,
       c.document_id   AS document_id,
       c.ordinal       AS ordinal,
       c.page          AS page,
       c.heading       AS heading,
       c.text          AS text,
       c.token_count   AS token_count,
       c.vector        AS vector,
       d.title         AS document_title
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


def _tokenise(text: str) -> list[str]:
    """Lowercase alphanumeric tokens - identical to the hashing embedder's."""
    lowered = (text or "").lower()
    token: list[str] = []
    tokens: list[str] = []
    for char in lowered:
        if char in _TOKEN_RE_DOC:
            token.append(char)
        elif token:
            tokens.append("".join(token))
            token = []
    if token:
        tokens.append("".join(token))
    return tokens


def _encode_vector(vector: Iterable[float]) -> bytes:
    return np.asarray(list(vector), dtype=np.float32).tobytes()


def _decode_vector(blob: bytes | memoryview | None) -> np.ndarray:
    if not blob:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(bytes(blob), dtype=np.float32)


class VectorStore:
    """Persistence + similarity search for the whole RAG engine."""

    def __init__(self, db_path: Path | str) -> None:
        raw_path = str(db_path)
        self._in_memory = raw_path == ":memory:"
        self.db_path = Path(raw_path) if not self._in_memory else Path(":memory:")
        if not self._in_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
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

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:  # pragma: no cover - close is best effort
                logger.debug("error closing store: %s", exc)

    # ------------------------------------------------------------------ #
    # documents + chunks
    # ------------------------------------------------------------------ #
    def add_document(
        self,
        meta: dict,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> str:
        """Insert a document with its chunks and vectors; returns the document id."""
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
                    max(1, len(chunk.text.split())),
                    _encode_vector(vector),
                )
            )

        with self._lock, self._conn:
            self._conn.execute(
                """
                    INSERT INTO documents
                        (id, filename, title, mime, size_bytes, pages, chunk_count,
                         created_at, source, status, sha256)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                document_row,
            )
            self._conn.executemany(
                """
                    INSERT INTO chunks
                        (id, document_id, ordinal, page, heading, text, token_count, vector)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                chunk_rows,
            )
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
        """Delete a document and (via FK cascade) all of its chunks."""
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE id = ?", (_as_text(document_id),)
            )
            deleted = cursor.rowcount > 0
        if deleted:
            logger.info("deleted document %s", document_id)
        return deleted

    def count_chunks(self) -> int:
        """Total number of chunks in the index."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"]) if row else 0

    def count_documents(self) -> int:
        """Total number of documents."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()
        return int(row["n"]) if row else 0

    def get_chunk(self, chunk_id: str) -> dict | None:
        """One chunk (without its vector) by id, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT c.id AS id, c.document_id AS document_id, c.ordinal AS ordinal,
                       c.page AS page, c.heading AS heading, c.text AS text,
                       c.token_count AS token_count, d.title AS document_title
                  FROM chunks c
                  JOIN documents d ON d.id = c.document_id
                 WHERE c.id = ?
                """,
                (_as_text(chunk_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "chunk_id": row["id"],
            "document_id": row["document_id"],
            "document_title": row["document_title"],
            "ordinal": int(row["ordinal"]),
            "page": row["page"],
            "heading": row["heading"],
            "text": row["text"],
            "token_count": int(row["token_count"]),
        }

    def all_chunks(self, document_ids: list[str] | None = None) -> list[dict]:
        """Every chunk, optionally restricted to some documents, with vectors."""
        query = _CHUNK_SELECT
        params: list[Any] = []
        if document_ids:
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

        rows = self.all_chunks(document_ids)
        if not rows:
            return []

        scored: list[tuple[float, dict]] = []
        for row in rows:
            candidate = _decode_vector(row.get("vector"))
            if candidate.size != query.size:
                candidate = _fit(candidate, query.size)
            candidate_norm = float(np.linalg.norm(candidate))
            if candidate_norm == 0.0:
                continue
            score = float(np.dot(candidate / candidate_norm, query))
            if score >= min_score:
                scored.append((score, row))

        scored.sort(key=lambda item: (-item[0], item[1]["ordinal"]))
        return [
            self._to_retrieved(row, score=score, dense_score=score)
            for score, row in scored[:top_k]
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

        rows = self.all_chunks(document_ids)
        if not rows:
            return []

        token_counts: list[dict[str, int]] = []
        for row in rows:
            counts: dict[str, int] = {}
            for token in _tokenise(row.get("text", "")):
                counts[token] = counts.get(token, 0) + 1
            token_counts.append(counts)

        total = len(rows)
        document_frequency: dict[str, int] = {}
        for term in query_terms:
            document_frequency[term] = sum(1 for counts in token_counts if term in counts)

        weights = {
            term: _idf(document_frequency[term], total) for term in query_terms
        }
        weight_total = sum(weights.values())
        if weight_total <= 0:
            return []

        scored: list[tuple[float, dict]] = []
        for row, counts in zip(rows, token_counts, strict=True):
            matched = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency:
                    # sublinear tf: a term repeated 10x is not 10x as relevant
                    matched += weights[term] * min(1.0, 1.0 + np.log1p(frequency) / 4.0)
            if matched <= 0.0:
                continue
            score = min(1.0, matched / weight_total)
            scored.append((score, row))

        scored.sort(key=lambda item: (-item[0], item[1]["ordinal"]))
        return [
            self._to_retrieved(row, score=score, lexical_score=score)
            for score, row in scored[:top_k]
        ]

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
                    (conversation_id, _as_text(title, "New conversation") or "New conversation", now, now),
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
                    (message_id, _as_text(conversation_id), _as_text(role, "user"), content or "", payload, now),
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
            "token_count": int(row["token_count"]),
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


def _fit(vector: np.ndarray, dim: int) -> np.ndarray:
    """Truncate or zero-pad a stored vector to ``dim`` (dimension migration)."""
    flat = np.asarray(vector, dtype=np.float32).ravel()
    if flat.size == dim:
        return flat
    if flat.size > dim:
        return flat[:dim].copy()
    padded = np.zeros(dim, dtype=np.float32)
    padded[: flat.size] = flat
    return padded


def _idf(document_frequency: int, total: int) -> float:
    """Smoothed inverse document frequency, always >= 1 for present terms."""
    return 1.0 + float(np.log((total + 1.0) / (document_frequency + 1.0)))
