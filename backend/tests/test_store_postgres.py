"""The store on Postgres, which is what a serverless host runs.

These only run when ``TEST_DATABASE_URL`` names a reachable server, so the
default suite stays offline and needs nothing installed:

    docker run -d --name docqa-pg -e POSTGRES_PASSWORD=dev \
        -e POSTGRES_DB=docqa -p 55432:5432 postgres:16-alpine
    TEST_DATABASE_URL=postgresql://postgres:dev@127.0.0.1:55432/docqa \
        python -m pytest backend/tests/test_store_postgres.py

The point is the dialect, not the retrieval maths: every query the store sends
has to be valid in both dialects, and the two that are not (``rowid`` and
``GLOB``) are the ones most likely to rot.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.rag.store import VectorStore
from backend.app.rag.types import Chunk

DSN = os.getenv("TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL is not set")


@pytest.fixture
def store() -> VectorStore:
    """A store on an empty schema, dropped again afterwards."""
    pytest.importorskip("psycopg")
    opened = VectorStore(DSN)
    for table in ("feedback", "messages", "conversations", "chunks", "documents"):
        opened._conn.execute(f"DELETE FROM {table}")
    opened._conn.commit()
    try:
        yield opened
    finally:
        opened.close()


def _add(store: VectorStore, title: str, texts: list[str], sha: str) -> str:
    chunks = [Chunk(text=text, ordinal=i, page=1, heading=None) for i, text in enumerate(texts)]
    vectors = [np.full(8, 1.0 / (i + 1), dtype=np.float32) for i in range(len(texts))]
    return store.add_document(
        {
            "filename": f"{title}.txt",
            "title": title,
            "mime": "text/plain",
            "size_bytes": sum(len(t) for t in texts),
            "pages": 1,
            "source": "upload",
            "sha256": sha,
        },
        chunks,
        vectors,
    )


def test_it_opens_a_managed_database_and_reports_the_dialect(store: VectorStore) -> None:
    assert store.is_postgres is True
    assert store.ping() is True


def test_a_document_survives_a_round_trip(store: VectorStore) -> None:
    document_id = _add(store, "Note", ["Harvest begins on 12 September."], "sha-one")

    documents = store.list_documents()

    assert [d["title"] for d in documents] == ["Note"]
    assert store.get_document(document_id)["filename"] == "Note.txt"
    assert store.count_chunks() == 1


def test_vectors_come_back_as_they_went_in(store: VectorStore) -> None:
    """BYTEA is not BLOB: a float32 vector must survive the column type."""
    _add(store, "Note", ["Harvest begins on 12 September."], "sha-two")

    text, vector = store.sample_chunk()

    assert text.startswith("Harvest")
    assert vector.dtype == np.float32
    assert np.allclose(vector, np.ones(8, dtype=np.float32))


def test_both_searches_answer(store: VectorStore) -> None:
    _add(store, "Note", ["Harvest begins on 12 September.", "Parking is four pounds."], "sha-3")

    dense = store.search(np.ones(8, dtype=np.float32), top_k=2)
    lexical = store.keyword_search("harvest", top_k=2)

    assert len(dense) == 2
    assert [hit.text for hit in lexical] == ["Harvest begins on 12 September."]


def test_documents_are_ordered_newest_first(store: VectorStore) -> None:
    """Postgres has no rowid; the identity column has to break the tie."""
    _add(store, "First", ["one"], "sha-a")
    _add(store, "Second", ["two"], "sha-b")

    assert [d["title"] for d in store.list_documents()] == ["Second", "First"]


def test_a_duplicate_upload_is_refused_by_the_unique_index(store: VectorStore) -> None:
    _add(store, "Note", ["Harvest begins on 12 September."], "same-hash")

    with pytest.raises(store.integrity_error):
        _add(store, "Copy", ["Harvest begins on 12 September."], "same-hash")


def test_non_ascii_text_is_detected_without_glob(store: VectorStore) -> None:
    """``GLOB`` is SQLite's; the Postgres branch uses a regex instead."""
    assert store.has_non_ascii_text() is False

    _add(store, "Menu", ["Rogan josh, gushtaba — Kashmiri Wazwan."], "sha-utf8")

    assert store.has_non_ascii_text() is True


def test_a_conversation_keeps_its_messages_in_order(store: VectorStore) -> None:
    conversation_id = store.create_conversation("Chat")
    store.add_message(conversation_id, "user", "when is the harvest?")
    store.add_message(conversation_id, "assistant", "12 September.", [])

    conversation = store.get_conversation(conversation_id)

    assert [m["role"] for m in conversation["messages"]] == ["user", "assistant"]


def test_deleting_a_document_takes_its_chunks(store: VectorStore) -> None:
    document_id = _add(store, "Note", ["one", "two"], "sha-del")
    assert store.count_chunks() == 2

    assert store.delete_document(document_id) is True

    assert store.count_chunks() == 0
    assert store.list_documents() == []


def test_the_corpus_version_moves_with_every_write(store: VectorStore) -> None:
    before = store.corpus_version()

    document_id = _add(store, "Note", ["one"], "sha-gen")
    after_add = store.corpus_version()
    store.delete_document(document_id)

    assert after_add > before
    assert store.corpus_version() > after_add
