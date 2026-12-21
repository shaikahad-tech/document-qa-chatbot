"""Unit tests for the sqlite3 + numpy vector store (no network, tmp_path db)."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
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
    "has_file",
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


def test_count_chunks(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(
        store,
        ["first chunk text", "second chunk text"],
        [_unit(1, 0, 0, 0), _unit(0, 1, 0, 0)],
    )
    assert store.count_chunks() == 2
    assert len(store.list_documents()) == 1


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


def test_a_questions_function_words_do_not_outrank_its_subject(tmp_path: Path) -> None:
    """A long text matching "when/does/the/and/what/if/it" everywhere used to win."""
    store = _store(tmp_path)
    filler = "when does the day end and what if it is late " * 12
    _add(
        store,
        ["Harvest begins on 12 September.", filler, filler + "and so it goes"],
        [_unit(1, 0), _unit(0, 1), _unit(0, 1)],
    )

    results = store.keyword_search("When does the harvest begin and what if it rains?", top_k=3)

    assert "Harvest" in results[0].text, [r.text[:40] for r in results]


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
    assert [chunk["id"] for chunk in store.all_chunks()] == []
    assert len(chunk_ids) == 2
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
    assert len(store.list_documents()) == 8
    assert store.count_chunks() == 8
    assert len(store.search(_unit(1.0, 0.0), top_k=10)) == 8


# --------------------------------------------------------------------------- #
# corpus version (cache invalidation)
# --------------------------------------------------------------------------- #
def test_corpus_version_bumps_on_add_and_on_delete(tmp_path: Path) -> None:
    store = _store(tmp_path)
    start = store.corpus_version()

    document_id = _add(store, ["alpha"], [_unit(1, 0, 0, 0)])
    after_add = store.corpus_version()
    assert after_add > start

    assert store.delete_document(document_id) is True
    assert store.corpus_version() > after_add


def test_corpus_version_bumps_on_a_delete_alone(tmp_path: Path) -> None:
    store = _store(tmp_path)
    document_id = _add(store, ["alpha"], [_unit(1, 0)])
    version = store.corpus_version()

    store.delete_document(document_id)

    assert store.corpus_version() > version


def test_corpus_version_tells_a_swap_apart_from_no_change(tmp_path: Path) -> None:
    """The bug the chunk count could not see: delete A, ingest B, same size."""
    store = _store(tmp_path)
    first = _add(store, ["alpha one", "alpha two"], [_unit(1, 0), _unit(1, 0)], title="A")
    before = store.corpus_version()

    store.delete_document(first)
    _add(store, ["beta one", "beta two"], [_unit(0, 1), _unit(0, 1)], title="B")

    assert store.count_chunks() == 2  # identical size...
    assert store.corpus_version() != before  # ...different corpus


def test_corpus_version_is_persisted_across_reopens(tmp_path: Path) -> None:
    path = tmp_path / "versioned.sqlite3"
    first = VectorStore(path)
    _add(first, ["alpha"], [_unit(1, 0)])
    version = first.corpus_version()
    first.close()

    second = VectorStore(path)
    assert second.corpus_version() == version
    _add(second, ["beta"], [_unit(0, 1)])
    assert second.corpus_version() > version
    second.close()


def test_failed_insert_does_not_bump_the_corpus_version(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_document({"title": "A", "sha256": "same"}, _chunks(["one"]), [_unit(1, 0)])
    version = store.corpus_version()

    with pytest.raises(sqlite3.IntegrityError):
        store.add_document({"title": "B", "sha256": "same"}, _chunks(["two"]), [_unit(0, 1)])

    assert store.corpus_version() == version
    assert store.count_chunks() == 1
    assert [document["title"] for document in store.list_documents()] == ["A"]


def test_deleting_an_unknown_document_does_not_bump_the_version(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["alpha"], [_unit(1, 0)])
    version = store.corpus_version()

    assert store.delete_document("missing") is False
    assert store.corpus_version() == version


# --------------------------------------------------------------------------- #
# duplicate detection (unique index)
# --------------------------------------------------------------------------- #
def test_sha256_is_unique_across_documents(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_document({"title": "A", "sha256": "abc"}, _chunks(["one"]), [_unit(1, 0)])

    with pytest.raises(sqlite3.IntegrityError):
        store.add_document({"title": "B", "sha256": "abc"}, _chunks(["two"]), [_unit(0, 1)])

    assert len(store.list_documents()) == 1


def test_documents_without_a_sha256_are_not_constrained(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["one"], [_unit(1, 0)], title="A")
    _add(store, ["two"], [_unit(0, 1)], title="B")
    assert len(store.list_documents()) == 2


# --------------------------------------------------------------------------- #
# upload files are removed with the document
# --------------------------------------------------------------------------- #
def test_delete_document_removes_its_stored_upload(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    blob = uploads / "abc123.txt"
    blob.write_text("hello", encoding="utf-8")

    store = _store(tmp_path)
    store.upload_dir = uploads
    document_id = store.add_document(
        {"title": "Uploaded", "stored_path": str(blob)},
        _chunks(["hello"]),
        [_unit(1, 0)],
    )

    assert store.delete_document(document_id) is True
    assert not blob.exists()


def test_delete_document_never_deletes_outside_the_upload_dir(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    outside = tmp_path / "important.txt"
    outside.write_text("keep me", encoding="utf-8")

    store = _store(tmp_path)
    store.upload_dir = uploads
    document_id = store.add_document(
        {"title": "Imported", "stored_path": str(outside)},
        _chunks(["keep me"]),
        [_unit(1, 0)],
    )

    assert store.delete_document(document_id) is True
    assert outside.exists()


def test_delete_document_survives_a_missing_upload(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()

    store = _store(tmp_path)
    store.upload_dir = uploads
    document_id = store.add_document(
        {"title": "Gone", "stored_path": str(uploads / "never-written.txt")},
        _chunks(["text"]),
        [_unit(1, 0)],
    )

    assert store.delete_document(document_id) is True


def test_delete_without_a_registered_upload_dir_keeps_the_file(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    blob = uploads / "kept.txt"
    blob.write_text("hello", encoding="utf-8")

    store = _store(tmp_path)  # upload_dir never set: nothing may be unlinked
    document_id = store.add_document(
        {"title": "A", "stored_path": str(blob)},
        _chunks(["hello"]),
        [_unit(1, 0)],
    )

    assert store.delete_document(document_id) is True
    assert blob.exists()


# --------------------------------------------------------------------------- #
# fast retrieval must agree with the per-chunk loop it replaced
# --------------------------------------------------------------------------- #
def _slow_search(
    store: VectorStore,
    vector: list[float],
    top_k: int = 5,
    document_ids: list[str] | None = None,
    min_score: float = 0.0,
) -> list[tuple[str, float]]:
    """Reference dense search: decode and score every chunk in Python."""
    query = np.asarray(list(vector), dtype=np.float32).ravel()
    if query.size == 0:
        return []
    norm = float(np.linalg.norm(query))
    if norm == 0.0:
        return []
    query = query / norm

    scored: list[tuple[float, dict]] = []
    for row in store.all_chunks(document_ids):
        candidate = np.frombuffer(bytes(row["vector"]), dtype=np.float32)
        if candidate.size != query.size:
            fitted = np.zeros(query.size, dtype=np.float32)
            fitted[: min(candidate.size, query.size)] = candidate[: query.size]
            candidate = fitted
        candidate_norm = float(np.linalg.norm(candidate))
        if candidate_norm == 0.0:
            continue
        score = float(np.dot(candidate / candidate_norm, query))
        if score >= min_score:
            scored.append((score, row))

    scored.sort(key=lambda item: (-item[0], item[1]["ordinal"]))
    return [(row["id"], score) for score, row in scored[:top_k]]


def _slow_keyword_search(
    store: VectorStore,
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> list[tuple[str, float]]:
    """Reference lexical search: tokenise every chunk on every call."""
    from app.rag.store import _idf, _tokenise

    terms = list(dict.fromkeys(_tokenise(query)))
    rows = store.all_chunks(document_ids)
    if not terms or not rows:
        return []

    counts = []
    for row in rows:
        per_row: dict[str, int] = {}
        for token in _tokenise(row["text"]):
            per_row[token] = per_row.get(token, 0) + 1
        counts.append(per_row)

    total = len(rows)
    weights = {}
    for term in terms:
        frequency = sum(1 for per_row in counts if term in per_row)
        if frequency:
            weights[term] = _idf(frequency, total)
    weight_total = sum(weights.values())
    if weight_total <= 0:
        return []

    scored: list[tuple[float, dict]] = []
    for row, per_row in zip(rows, counts, strict=True):
        matched = 0.0
        for term in terms:
            frequency = per_row.get(term, 0)
            if frequency:
                matched += weights[term] * min(1.0, 1.0 + np.log1p(frequency) / 4.0)
        if matched <= 0.0:
            continue
        scored.append((min(1.0, matched / weight_total), row))

    scored.sort(key=lambda item: (-item[0], item[1]["ordinal"]))
    return [(row["id"], score) for score, row in scored[:top_k]]


def _varied_corpus(store: VectorStore) -> None:
    _add(
        store,
        [
            "photosynthesis converts light energy into chemical energy",
            "the stock market fell on tuesday after the rate decision",
            "light energy and photosynthesis in the chloroplast",
            "relativity: the speed of light is constant for every observer",
            "gravitational lensing bends light around a massive cluster",
        ],
        [
            _unit(1, 0, 0, 0),
            _unit(0, 1, 0, 0),
            _unit(0.9, 0.1, 0, 0),
            _unit(0.6, 0.8, 0, 0),
            [0.0, 0.0, 0.0, 0.0],  # zero vector: never a match
        ],
        title="Varied",
    )
    _add(
        store,
        [
            "energy markets and the price of light crude oil",
            "the chloroplast is where light reactions happen",
        ],
        [_unit(0, 0, 1, 0), _unit(0.2, 0.2, 0.2, 0.2)],
        title="Second",
    )


def test_fast_dense_search_matches_the_per_chunk_loop(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _varied_corpus(store)

    for query in (_unit(1, 0, 0, 0), _unit(0.3, 0.9, 0.1, 0), _unit(0, 0, 0, 1)):
        for top_k in (1, 3, 10):
            fast = [(hit.chunk_id, hit.score) for hit in store.search(query, top_k=top_k)]
            slow = _slow_search(store, query, top_k=top_k)
            assert [chunk_id for chunk_id, _ in fast] == [chunk_id for chunk_id, _ in slow]
            assert [score for _, score in fast] == pytest.approx(
                [score for _, score in slow], abs=1e-5
            )


def test_fast_dense_search_matches_the_per_chunk_loop_with_filters(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _varied_corpus(store)
    document_ids = [store.list_documents()[0]["id"]]

    for min_score in (0.0, 0.5):
        fast = [
            (hit.chunk_id, hit.score)
            for hit in store.search(_unit(0.8, 0.2, 0, 0), top_k=5, min_score=min_score)
        ]
        slow = _slow_search(store, _unit(0.8, 0.2, 0, 0), top_k=5, min_score=min_score)
        assert [chunk_id for chunk_id, _ in fast] == [chunk_id for chunk_id, _ in slow]

        filtered = [
            hit.chunk_id
            for hit in store.search(
                _unit(0.8, 0.2, 0, 0), top_k=5, document_ids=document_ids
            )
        ]
        expected = [
            chunk_id
            for chunk_id, _ in _slow_search(
                store, _unit(0.8, 0.2, 0, 0), top_k=5, document_ids=document_ids
            )
        ]
        assert filtered == expected


def test_fast_lexical_search_matches_the_per_chunk_loop(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _varied_corpus(store)

    for query in ("light energy", "photosynthesis light energy", "relativity observer", "zzz"):
        for top_k in (1, 3, 10):
            fast = [
                (hit.chunk_id, hit.lexical_score)
                for hit in store.keyword_search(query, top_k=top_k)
            ]
            slow = _slow_keyword_search(store, query, top_k=top_k)
            assert [chunk_id for chunk_id, _ in fast] == [chunk_id for chunk_id, _ in slow]
            assert [score for _, score in fast] == pytest.approx(
                [score for _, score in slow], abs=1e-9
            )


def test_fast_lexical_search_matches_the_per_chunk_loop_with_filters(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _varied_corpus(store)
    document_ids = [store.list_documents()[-1]["id"]]

    fast = [hit.chunk_id for hit in store.keyword_search("light energy", document_ids=document_ids)]
    slow = [
        chunk_id
        for chunk_id, _ in _slow_keyword_search(
            store, "light energy", document_ids=document_ids
        )
    ]
    assert fast == slow


def test_the_retrieval_index_is_rebuilt_when_the_corpus_changes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _add(store, ["alpha"], [_unit(1, 0)])
    assert len(store.search(_unit(1, 0))) == 1

    # Warm the cache, then change the corpus: a stale matrix would still say 1.
    _add(store, ["beta"], [_unit(1, 0)])
    assert len(store.search(_unit(1, 0))) == 2

    store.delete_document(store.list_documents()[0]["id"])
    assert len(store.search(_unit(1, 0))) == 1


def test_search_and_keyword_search_do_not_hold_the_store_lock_while_scoring(
    tmp_path: Path,
) -> None:
    """A slow scorer must not block another thread's write."""
    store = _store(tmp_path)
    _varied_corpus(store)
    store.search(_unit(1, 0, 0, 0))  # build the index once

    blocked: list[float] = []

    def writer() -> None:
        started = time.perf_counter()
        _add(store, ["gamma"], [_unit(0, 1)])
        blocked.append(time.perf_counter() - started)

    thread = threading.Thread(target=writer)
    thread.start()
    store.search(_unit(1, 0, 0, 0))
    thread.join()

    assert blocked and blocked[0] < 1.0


def test_the_corpus_matrix_is_built_once_for_many_queries(
    tmp_path: Path, monkeypatch
) -> None:
    """The old implementation decoded every BLOB on every query."""
    from app.rag import store as store_module

    builds: list[int] = []
    original = store_module._stack

    def counting(blobs):
        builds.append(1)
        return original(blobs)

    monkeypatch.setattr(store_module, "_stack", counting)
    store = _store(tmp_path)
    _varied_corpus(store)

    for _ in range(3):
        store.search(_unit(1, 0, 0, 0))
        store.keyword_search("light energy")

    assert len(builds) == 1


def test_an_older_database_gains_the_stored_path_column(tmp_path: Path) -> None:
    """A database created before upload tracking existed must still work."""
    path = tmp_path / "legacy.sqlite3"
    legacy = sqlite3.connect(path)
    _legacy_documents_table(legacy, with_stored_path=False)
    legacy.commit()
    legacy.close()

    store = VectorStore(path)
    document_id = store.add_document(
        {"title": "Legacy", "stored_path": str(tmp_path / "uploads" / "old.txt")},
        _chunks(["old text"]),
        [_unit(1, 0)],
    )

    assert store.get_document(document_id)["title"] == "Legacy"
    assert store.corpus_version() >= 1
    store.close()

# --------------------------------------------------------------------------- #
# a read that races a write (delete while a question is in flight)
# --------------------------------------------------------------------------- #
def test_a_read_that_races_a_delete_never_returns_deleted_chunk_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An in-flight read must not hand back ids a completed delete removed."""
    store = _store(tmp_path)
    victim = _add(store, ["victim one", "victim two"], [_unit(1, 0, 0, 0)] * 2, title="Victim")
    keeper = _add(store, ["keeper"], [_unit(1, 0, 0, 0)], title="Keeper")

    stale = store._corpus()  # the snapshot a read took just before the delete
    monkeypatch.setattr(store, "_corpus", lambda: stale)
    assert store.delete_document(victim) is True

    hits = store.search(_unit(1, 0, 0, 0), top_k=10, min_score=-2.0)
    assert [hit.document_id for hit in hits] == [keeper]

    lexical = store.keyword_search("victim keeper", top_k=10)
    assert {hit.document_id for hit in lexical} == {keeper}


def test_a_read_re_scores_when_the_corpus_moved_while_it_was_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contract is "re-score", not just "drop": new documents show up."""
    store = _store(tmp_path)
    alpha = _add(store, ["alpha"], [_unit(1, 0, 0, 0)], title="Alpha")
    stale = store._corpus()
    beta = _add(store, ["beta"], [_unit(1, 0, 0, 0)], title="Beta")

    real = store._corpus
    calls = {"n": 0}

    def first_snapshot_is_stale():
        calls["n"] += 1
        return stale if calls["n"] == 1 else real()

    monkeypatch.setattr(store, "_corpus", first_snapshot_is_stale)

    hits = store.search(_unit(1, 0, 0, 0), top_k=10, min_score=-2.0)
    assert calls["n"] >= 2  # it re-scored instead of serving the stale hits
    assert {hit.document_id for hit in hits} == {alpha, beta}


# --------------------------------------------------------------------------- #
# the corpus version counter heals itself
# --------------------------------------------------------------------------- #
def test_a_missing_corpus_generation_row_is_recreated_by_the_next_write(
    tmp_path: Path,
) -> None:
    """The counter is the only invalidation path: losing its row must not freeze it."""
    store = _store(tmp_path)
    alpha = _add(store, ["alpha"], [_unit(1, 0)], title="Alpha")
    with store._lock, store._conn:
        store._conn.execute("DELETE FROM corpus_generation")

    assert store.corpus_version() == 0
    store.search(_unit(1, 0), top_k=5, min_score=-2.0)  # warm the cache at version 0

    beta = _add(store, ["beta"], [_unit(1, 0)], title="Beta")

    assert store.corpus_version() >= 1
    found = {hit.document_id for hit in store.search(_unit(1, 0), top_k=10, min_score=-2.0)}
    assert found == {alpha, beta}
    assert {hit.document_id for hit in store.keyword_search("beta", top_k=10)} == {beta}


# --------------------------------------------------------------------------- #
# the caller's Chunk objects
# --------------------------------------------------------------------------- #
def test_a_failed_insert_leaves_the_callers_chunks_untouched(tmp_path: Path) -> None:
    """Ids are assigned only after the commit: a rollback must not leave phantoms."""
    store = _store(tmp_path)
    chunks = _chunks(["fine", "broken"])
    chunks[1].text = None  # type: ignore[assignment]  # NOT NULL violation on insert

    with pytest.raises(sqlite3.IntegrityError):
        store.add_document({"title": "Broken"}, chunks, [_unit(1, 0), _unit(0, 1)])

    assert store.list_documents() == []
    assert [chunk.id for chunk in chunks] == [None, None]
    assert [chunk.document_id for chunk in chunks] == [None, None]

    committed = _chunks(["fine"])
    document_id = store.add_document({"title": "Fine"}, committed, [_unit(1, 0)])
    assert committed[0].id
    assert committed[0].document_id == document_id


# --------------------------------------------------------------------------- #
# stored upload paths are absolute
# --------------------------------------------------------------------------- #
def test_a_relative_stored_path_is_stored_absolute_so_a_chdir_cannot_orphan_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delete must not resolve the upload path against whatever cwd it finds."""
    monkeypatch.chdir(tmp_path)
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    blob = uploads / "rel.txt"
    blob.write_text("x", encoding="utf-8")

    db = tmp_path / "rag.sqlite3"
    store = VectorStore(db)
    store.upload_dir = uploads
    document_id = store.add_document(
        {"title": "Relative", "stored_path": "uploads/rel.txt"},
        _chunks(["x"]),
        [_unit(1, 0)],
    )

    raw = sqlite3.connect(db)
    try:
        stored = raw.execute(
            "SELECT stored_path FROM documents WHERE id = ?", (document_id,)
        ).fetchone()[0]
    finally:
        raw.close()
    assert Path(stored).is_absolute()
    assert Path(stored) == blob

    monkeypatch.chdir(uploads)  # the working directory changed since ingestion
    assert store.delete_document(document_id) is True
    assert not blob.exists()


# --------------------------------------------------------------------------- #
# min_score is a float64 floor
# --------------------------------------------------------------------------- #
def test_min_score_is_compared_in_float64_not_float32(tmp_path: Path) -> None:
    """A floor just above a float32 score used to round onto it and match."""
    store = _store(tmp_path)
    _add(store, ["exact"], [_unit(1, 0, 0, 0)])

    assert len(store.search(_unit(1, 0, 0, 0), top_k=5, min_score=1.0)) == 1  # inclusive
    assert store.search(_unit(1, 0, 0, 0), top_k=5, min_score=1.0 + 1e-9) == []


# --------------------------------------------------------------------------- #
# a dimension change is not silent
# --------------------------------------------------------------------------- #
def test_a_dimension_mismatch_warns_once_per_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _store(tmp_path)
    _add(store, ["alpha"], [_unit(1, 0, 0, 0)])

    with caplog.at_level(logging.WARNING, logger="app.rag.store"):
        assert len(store.search(_unit(1, 0), top_k=5, min_score=-2.0)) == 1
        assert len(store.search(_unit(0, 1), top_k=5, min_score=-2.0)) == 1

    warnings = [
        record.getMessage() for record in caplog.records if "dimensions" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "2" in warnings[0]
    assert "4" in warnings[0]
    assert "re-ingest" in warnings[0]


# --------------------------------------------------------------------------- #
# an unusable database fails with an actionable message
# --------------------------------------------------------------------------- #
def test_an_unwritable_database_raises_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "readonly.sqlite3"
    VectorStore(path).close()
    path.chmod(0o444)

    with pytest.raises(RuntimeError) as caught:
        VectorStore(path)
    assert "readonly.sqlite3" in str(caught.value)
    assert "writable" in str(caught.value)


def test_a_database_in_an_unwritable_directory_raises_a_clear_error(tmp_path: Path) -> None:
    read_only_dir = tmp_path / "locked"
    read_only_dir.mkdir()
    read_only_dir.chmod(0o555)

    with pytest.raises(RuntimeError) as caught:
        VectorStore(read_only_dir / "docqa.sqlite3")
    assert "locked" in str(caught.value)
    assert "writable" in str(caught.value)


# --------------------------------------------------------------------------- #
# legacy databases
# --------------------------------------------------------------------------- #
def _legacy_documents_table(
    conn: sqlite3.Connection, *, with_sha256: bool = True, with_stored_path: bool = True
) -> None:
    """Create the ``documents`` table as an older release left it."""
    columns = [
        "id           TEXT PRIMARY KEY",
        "filename     TEXT NOT NULL DEFAULT ''",
        "title        TEXT NOT NULL DEFAULT ''",
        "mime         TEXT NOT NULL DEFAULT 'text/plain'",
        "size_bytes   INTEGER NOT NULL DEFAULT 0",
        "pages        INTEGER NOT NULL DEFAULT 0",
        "chunk_count  INTEGER NOT NULL DEFAULT 0",
        "created_at   TEXT NOT NULL",
        "source       TEXT NOT NULL DEFAULT 'upload'",
        "status       TEXT NOT NULL DEFAULT 'ready'",
    ]
    if with_sha256:
        columns.append("sha256       TEXT")
    if with_stored_path:
        columns.append("stored_path  TEXT")
    conn.execute("CREATE TABLE documents (\n    " + ",\n    ".join(columns) + "\n)")


def test_a_database_without_the_sha256_column_is_migrated(tmp_path: Path) -> None:
    """The unique index references ``sha256``: a missing column used to crash."""
    path = tmp_path / "ancient.sqlite3"
    legacy = sqlite3.connect(path)
    _legacy_documents_table(legacy, with_sha256=False)
    legacy.execute(
        "INSERT INTO documents (id, filename, title, created_at) "
        "VALUES ('old', 'old.txt', 'Old', '2023-01-01T00:00:00+00:00')"
    )
    legacy.commit()
    legacy.close()

    store = VectorStore(path)
    assert [document["title"] for document in store.list_documents()] == ["Old"]

    store.add_document({"title": "New", "sha256": "abc"}, _chunks(["text"]), [_unit(1, 0)])
    with pytest.raises(sqlite3.IntegrityError):
        store.add_document({"title": "Dup", "sha256": "abc"}, _chunks(["more"]), [_unit(0, 1)])
    store.close()


def test_a_legacy_database_with_duplicate_hashes_regains_duplicate_protection(
    tmp_path: Path,
) -> None:
    """Duplicate protection used to be silently off for good on such a database."""
    path = tmp_path / "dupes.sqlite3"
    legacy = sqlite3.connect(path)
    _legacy_documents_table(legacy)
    for document_id, title, sha256 in (("a", "A", "dupe"), ("b", "B", "dupe"), ("c", "C", None)):
        legacy.execute(
            "INSERT INTO documents (id, filename, title, created_at, sha256) "
            "VALUES (?, ?, ?, '2023-01-01T00:00:00+00:00', ?)",
            (document_id, f"{document_id}.txt", title, sha256),
        )
    legacy.commit()
    legacy.close()

    store = VectorStore(path)

    # The newest row per hash survives, so the lookup dedupe depends on is exact.
    assert {document["id"] for document in store.list_documents()} == {"b", "c"}
    assert store.get_document_by_sha256("dupe")["id"] == "b"
    with pytest.raises(sqlite3.IntegrityError):
        store.add_document({"title": "Third", "sha256": "dupe"}, _chunks(["x"]), [_unit(1, 0)])
    store.close()
