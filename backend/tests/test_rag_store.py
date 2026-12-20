"""Unit tests for the sqlite3 + numpy vector store (no network, tmp_path db)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from app.rag.store import VectorStore
from app.rag.types import Chunk

DOC_KEYS = {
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
}


def _store(tmp_path: Path) -> VectorStore:
    store = VectorStore(tmp_path / "rag.sqlite3")
    store.init_schema()  # idempotent
    return store


def _chunks(texts: list[str], page_start: int = 1) -> list[Chunk]:
    return [
        Chunk(text=text, ordinal=index, page=page_start + index, heading=None)
        for index, text in enumerate(texts)
    ]


def _add(
    store: VectorStore,
    texts: list[str],
    vectors: list[list[float]],
    *,
    document_id: str | None = None,
    title: str = "Doc",
    created_at: str | None = None,
) -> str:
    meta: dict = {
        "filename": f"{title.lower().replace(' ', '_')}.txt",
        "title": title,
        "mime": "text/plain",
        "size_bytes": 1234,
        "pages": len(texts),
        "source": "upload",
        "status": "ready",
    }
    if document_id:
        meta["id"] = document_id
    if created_at:
        meta["created_at"] = created_at
    return store.add_document(meta, _chunks(texts), vectors)


def _unit(*values: float) -> list[float]:
    vector = np.asarray(values, dtype=np.float32)
    return (vector / np.linalg.norm(vector)).tolist()


# --------------------------------------------------------------------------- #
# documents + chunks
# --------------------------------------------------------------------------- #
def test_add_document_returns_id_and_document_shape(tmp_path: Path) -> None:
    store = _store(tmp_path)
    document_id = _add(store, ["alpha beta gamma"], [_unit(1, 0, 0, 0)], title="Alpha Doc")

    assert document_id
    document = store.get_document(document_id)
    assert document is not None
    assert set(document) == DOC_KEYS
    assert document["id"] == document_id
    assert document["title"] == "Alpha Doc"
    assert document["chunk_count"] == 1
    assert document["pages"] == 1
    assert document["status"] == "ready"


def test_add_document_rejects_mismatched_vectors(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.add_document(
            {"title": "Bad"},
            _chunks(["one", "two"]),
            [_unit(1, 0, 0, 0)],
        )


def test_list_documents_is_newest_first(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["old"], [_unit(1, 0, 0, 0)], title="Old", created_at="2024-01-01T00:00:00+00:00")
    _add(store, ["new"], [_unit(0, 1, 0, 0)], title="New", created_at="2024-06-01T00:00:00+00:00")

    titles = [document["title"] for document in store.list_documents()]
    assert titles == ["New", "Old"]


def test_count_chunks_and_get_chunk(tmp_path: Path) -> None:
    store = _store(tmp_path)
    document_id = _add(
        store,
        ["first chunk text", "second chunk text"],
        [_unit(1, 0, 0, 0), _unit(0, 1, 0, 0)],
    )
    assert store.count_chunks() == 2
    assert store.count_documents() == 1

    chunk_id = store.all_chunks()[1]["id"]
    chunk = store.get_chunk(chunk_id)
    assert chunk is not None
    assert chunk["document_id"] == document_id
    assert chunk["text"] == "second chunk text"
    assert chunk["ordinal"] == 1
    assert store.get_chunk("does-not-exist") is None


def test_vectors_are_stored_as_float32_blobs(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["one"], [_unit(1, 0, 0, 0)])

    raw = store.all_chunks()[0]["vector"]
    assert isinstance(raw, (bytes, memoryview))
    assert len(bytes(raw)) == 4 * 4  # 4 dims * 4 bytes
    decoded = np.frombuffer(bytes(raw), dtype=np.float32)
    assert decoded.shape == (4,)


def test_all_chunks_filters_by_document(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _add(store, ["a1", "a2"], [_unit(1, 0, 0, 0), _unit(1, 0, 0, 0)], title="A")
    second = _add(store, ["b1"], [_unit(0, 1, 0, 0)], title="B")

    assert len(store.all_chunks()) == 3
    assert len(store.all_chunks([first])) == 2
    assert len(store.all_chunks([first, second])) == 3
    assert store.all_chunks(["missing"]) == []


def test_get_document_returns_none_for_unknown(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.get_document("nope") is None


def test_document_lookup_by_sha256(tmp_path: Path) -> None:
    store = _store(tmp_path)
    document_id = store.add_document(
        {"title": "Hashed", "sha256": "deadbeef"},
        _chunks(["text"]),
        [_unit(1, 0, 0, 0)],
    )
    found = store.get_document_by_sha256("deadbeef")
    assert found is not None
    assert found["id"] == document_id
    assert store.get_document_by_sha256("other") is None


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def test_search_orders_by_cosine_similarity(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(
        store,
        ["exact match", "partial match", "orthogonal"],
        [_unit(1, 0, 0, 0), _unit(0.7, 0.7, 0, 0), _unit(0, 0, 1, 0)],
    )

    results = store.search(_unit(1, 0, 0, 0), top_k=3)

    assert [result.text for result in results] == ["exact match", "partial match", "orthogonal"]
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1.0, abs=1e-5)
    assert results[0].dense_score == pytest.approx(results[0].score)


def test_search_respects_top_k(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["one", "two", "three"], [_unit(1, 0), _unit(1, 0), _unit(1, 0)])
    assert len(store.search(_unit(1, 0), top_k=2)) == 2
    assert store.search(_unit(1, 0), top_k=0) == []


def test_search_filters_by_document_ids(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _add(store, ["from first"], [_unit(1, 0, 0, 0)], title="First")
    _add(store, ["from second"], [_unit(1, 0, 0, 0)], title="Second")

    results = store.search(_unit(1, 0, 0, 0), top_k=5, document_ids=[first])
    assert [result.text for result in results] == ["from first"]


def test_search_applies_min_score(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["weak"], [_unit(0, 0, 1, 0)])
    assert store.search(_unit(1, 0, 0, 0), top_k=5, min_score=0.1) == []


def test_search_on_empty_index_returns_empty(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.search(_unit(1, 0, 0, 0)) == []


def test_search_ignores_zero_vectors(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["zero"], [[0.0, 0.0, 0.0, 0.0]])
    assert store.search(_unit(1, 0, 0, 0)) == []


# --------------------------------------------------------------------------- #
# keyword search
# --------------------------------------------------------------------------- #
def test_keyword_search_ranks_by_overlap(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(
        store,
        [
            "photosynthesis converts light energy into chemical energy",
            "the stock market fell on tuesday",
            "light energy and photosynthesis",
        ],
        [_unit(1, 0), _unit(0, 1), _unit(1, 0)],
    )

    results = store.keyword_search("photosynthesis light energy", top_k=3)

    assert results
    assert "photosynthesis" in results[0].text
    assert all(result.lexical_score > 0 for result in results)
    assert [result.score for result in results] == sorted(
        (result.score for result in results), reverse=True
    )


def test_keyword_search_without_match_returns_empty(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["alpha beta"], [_unit(1, 0)])
    assert store.keyword_search("zzzz") == []
    assert store.keyword_search("   ") == []


def test_keyword_search_filters_by_document_ids(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _add(store, ["shared token alpha"], [_unit(1, 0)], title="First")
    _add(store, ["shared token beta"], [_unit(1, 0)], title="Second")

    results = store.keyword_search("shared token", document_ids=[first])
    assert [result.document_id for result in results] == [first]


# --------------------------------------------------------------------------- #
# delete + cascade
# --------------------------------------------------------------------------- #
def test_delete_document_cascades_to_chunks(tmp_path: Path) -> None:
    store = _store(tmp_path)
    document_id = _add(
        store,
        ["first chunk", "second chunk"],
        [_unit(1, 0, 0, 0), _unit(0, 1, 0, 0)],
    )
    chunk_ids = [chunk["id"] for chunk in store.all_chunks()]
    assert store.count_chunks() == 2

    assert store.delete_document(document_id) is True

    assert store.count_chunks() == 0
    assert store.get_document(document_id) is None
    assert all(store.get_chunk(chunk_id) is None for chunk_id in chunk_ids)
    assert store.search(_unit(1, 0, 0, 0)) == []


def test_delete_unknown_document_returns_false(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.delete_document("missing") is False


def test_delete_one_document_leaves_the_other(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _add(store, ["keep me"], [_unit(1, 0)], title="Keep")
    second = _add(store, ["drop me"], [_unit(0, 1)], title="Drop")

    assert store.delete_document(second) is True
    assert store.count_chunks() == 1
    assert store.get_document(first) is not None


# --------------------------------------------------------------------------- #
# conversations, messages, feedback
# --------------------------------------------------------------------------- #
def test_conversation_lifecycle(tmp_path: Path) -> None:
    store = _store(tmp_path)
    conversation_id = store.create_conversation("First chat")

    assert store.get_conversation(conversation_id) is not None
    conversation = store.get_conversation(conversation_id)
    assert conversation["title"] == "First chat"
    assert conversation["messages"] == []

    user_message = store.add_message(conversation_id, "user", "What is relativity?")
    assistant_message = store.add_message(
        conversation_id,
        "assistant",
        "It is about spacetime [1].",
        [{"index": 1, "chunk_id": "c1", "document_id": "d1", "document_title": "Doc",
          "page": 1, "heading": None, "snippet": "spacetime", "score": 0.9}],
    )

    assert user_message != assistant_message
    conversation = store.get_conversation(conversation_id)
    assert [message["role"] for message in conversation["messages"]] == ["user", "assistant"]
    assert conversation["messages"][1]["citations"][0]["chunk_id"] == "c1"

    summaries = store.list_conversations()
    assert len(summaries) == 1
    assert summaries[0]["message_count"] == 2


def test_add_message_to_unknown_conversation_raises(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.add_message("missing-conversation", "user", "hello")


def test_touch_conversation_title(tmp_path: Path) -> None:
    store = _store(tmp_path)
    conversation_id = store.create_conversation()
    store.touch_conversation_title(conversation_id, "Renamed chat")

    conversation = store.get_conversation(conversation_id)
    assert conversation["title"] == "Renamed chat"

    store.touch_conversation_title(conversation_id, "   ")  # ignored
    assert store.get_conversation(conversation_id)["title"] == "Renamed chat"


def test_feedback_requires_a_known_message(tmp_path: Path) -> None:
    store = _store(tmp_path)
    conversation_id = store.create_conversation()
    message_id = store.add_message(conversation_id, "assistant", "answer")

    store.add_feedback(message_id, "up", "helpful")
    with pytest.raises(ValueError):
        store.add_feedback("missing-message", "down", None)


def test_get_conversation_returns_none_for_unknown(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.get_conversation("nope") is None


def test_reopening_the_same_db_file_keeps_data(tmp_path: Path) -> None:
    path = tmp_path / "persist.sqlite3"
    first = VectorStore(path)
    document_id = first.add_document({"title": "Persisted"}, _chunks(["text"]), [_unit(1, 0)])
    first.close()

    second = VectorStore(path)
    assert second.get_document(document_id) is not None
    assert second.count_chunks() == 1
    second.close()


# --------------------------------------------------------------------------- #
# concurrency
# --------------------------------------------------------------------------- #
def test_concurrent_writes_are_serialised(tmp_path: Path) -> None:
    """The write lock must keep a shared connection consistent under threads."""
    store = _store(tmp_path)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            store.add_document(
                {"title": f"Doc {index}"},
                _chunks([f"content of document {index}"]),
                [_unit(1.0, float(index % 3))],
            )
            store.count_chunks()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert store.count_documents() == 8
    assert store.count_chunks() == 8
    assert len(store.search(_unit(1.0, 0.0), top_k=10)) == 8
