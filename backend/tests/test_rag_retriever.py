"""Unit tests for the hybrid retriever (offline hashing embedder, tmp_path db)."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.rag.embeddings import HashingEmbedder
from app.rag.retriever import DENSE_WEIGHT, LEXICAL_WEIGHT, Retriever
from app.rag.store import VectorStore
from app.rag.types import Chunk

PHOTOSYNTHESIS = (
    "Photosynthesis is the process by which chloroplasts convert light energy "
    "into chemical energy stored as glucose inside the plant cell."
)
ECONOMICS = (
    "Quarterly revenue rose while the stock market fell, and buybacks lifted the "
    "share price for investors."
)
RELATIVITY = (
    "Special relativity states that the speed of light is constant for every "
    "observer, and gravity curves spacetime around mass."
)

DOCUMENTS = [
    ("doc-bio", "Biology", [PHOTOSYNTHESIS]),
    ("doc-econ", "Economics", [ECONOMICS]),
    ("doc-phys", "Physics", [RELATIVITY]),
]


def _settings(**overrides: object) -> Settings:
    base: dict = {
        "gemini_api_key": None,
        "embed_dim": 256,
        "top_k": 3,
        "min_score": 0.0,
        "hybrid_search": True,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _build(tmp_path: Path, **overrides: object) -> tuple[Retriever, VectorStore, Settings]:
    settings = _settings(**overrides)
    store = VectorStore(tmp_path / "rag.sqlite3")
    embedder = HashingEmbedder(dim=settings.embed_dim)
    for document_id, title, texts in DOCUMENTS:
        chunks = [Chunk(text=text, ordinal=index) for index, text in enumerate(texts)]
        vectors = embedder.embed_documents([chunk.text for chunk in chunks])
        store.add_document({"id": document_id, "title": title, "pages": len(texts)}, chunks, vectors)
    return Retriever(embedder=embedder, store=store, settings=settings), store, settings


# --------------------------------------------------------------------------- #
# basic retrieval
# --------------------------------------------------------------------------- #
def test_retrieve_finds_the_relevant_document(tmp_path: Path) -> None:
    retriever, _store, _unused_settings = _build(tmp_path)

    results = retriever.retrieve("how do chloroplasts convert light energy")

    assert results
    assert "Photosynthesis" in results[0].text
    assert results[0].document_title == "Biology"


def test_scores_are_sorted_descending(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)
    results = retriever.retrieve("light energy spacetime revenue", top_k=3)
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_score_is_a_blend_of_dense_and_lexical(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)
    results = retriever.retrieve("chloroplasts light energy glucose", top_k=1)

    top = results[0]
    assert top.dense_score > 0
    assert top.lexical_score >= 0
    assert pytest.approx(0.75) == DENSE_WEIGHT
    assert pytest.approx(0.25) == LEXICAL_WEIGHT
    assert top.score <= 1.0 + 1e-6


def test_results_are_deduplicated_by_chunk_id(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)

    results = retriever.retrieve("light energy chloroplasts photosynthesis", top_k=5)

    chunk_ids = [result.chunk_id for result in results]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert results


def test_duplicate_chunk_id_wins_once_when_both_signals_match(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)
    results = retriever.retrieve("photosynthesis", top_k=5)

    matching = [result for result in results if "Photosynthesis" in result.text]
    assert len(matching) == 1
    # both signals contributed to the fused score for that single row
    assert matching[0].dense_score > 0
    assert matching[0].lexical_score > 0


def test_top_k_is_respected(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)
    assert len(retriever.retrieve("light energy", top_k=2)) <= 2
    assert len(retriever.retrieve("light energy", top_k=10)) <= 3


def test_document_id_filter(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)
    results = retriever.retrieve("light energy revenue", document_ids=["doc-phys"])
    assert [result.document_id for result in results] == ["doc-phys"]


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
def test_last_debug_shape(tmp_path: Path) -> None:
    retriever, _store, settings = _build(tmp_path)
    retriever.retrieve("light energy", top_k=2)
    debug = retriever.last_debug()

    assert set(debug) >= {"strategy", "embedder", "candidates", "top_k", "min_score", "scores"}
    assert debug["strategy"] == "hybrid"
    assert debug["embedder"] == "hashing"
    assert debug["top_k"] == 2
    assert debug["min_score"] == settings.min_score
    assert debug["candidates"] > 0
    assert isinstance(debug["scores"], list)
    assert isinstance(debug["latency_ms"], int)


def test_last_debug_reports_dense_strategy_when_hybrid_disabled(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path, hybrid_search=False)
    retriever.retrieve("light energy")
    assert retriever.last_debug()["strategy"] == "dense"


def test_dense_only_mode_has_no_lexical_contribution(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path, hybrid_search=False)
    results = retriever.retrieve("light energy")
    assert results
    assert all(result.lexical_score == 0.0 for result in results)


# --------------------------------------------------------------------------- #
# degenerate inputs
# --------------------------------------------------------------------------- #
def test_empty_index_returns_empty_list(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "empty.sqlite3")
    settings = _settings()
    retriever = Retriever(embedder=HashingEmbedder(dim=64), store=store, settings=settings)

    assert retriever.retrieve("anything at all") == []
    assert retriever.last_debug()["candidates"] == 0


def test_blank_question_returns_empty_list(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path)
    assert retriever.retrieve("   ") == []
    assert retriever.last_debug()["notes"] == ["blank question"]


def test_min_score_filters_everything(tmp_path: Path) -> None:
    retriever, _store, _ = _build(tmp_path, min_score=0.99)
    assert retriever.retrieve("light energy") == []


def test_retrieve_never_raises_when_the_embedder_fails(tmp_path: Path) -> None:
    class BrokenEmbedder:
        name = "broken"
        dim = 64

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("nope")

        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("nope")

    store = VectorStore(tmp_path / "broken.sqlite3")
    retriever = Retriever(embedder=BrokenEmbedder(), store=store, settings=_settings())

    assert retriever.retrieve("does this crash?") == []
    assert "retrieval error" in retriever.last_debug()["notes"][0]


def test_lexical_signal_alone_can_surface_a_chunk(tmp_path: Path) -> None:
    """A chunk with no vector match but an exact rare term must still appear."""
    store = VectorStore(tmp_path / "lexical.sqlite3")
    settings = _settings(hybrid_search=True, min_score=0.0)
    embedder = HashingEmbedder(dim=64)
    texts = ["unrelated filler words only", "zygomorphic floral symmetry appears here"]
    chunks = [Chunk(text=text, ordinal=index) for index, text in enumerate(texts)]
    store.add_document(
        {"id": "doc-x", "title": "Lexical"},
        chunks,
        embedder.embed_documents([chunk.text for chunk in chunks]),
    )
    retriever = Retriever(embedder=embedder, store=store, settings=settings)

    results = retriever.retrieve("zygomorphic", top_k=2)

    surfaced = [result for result in results if "zygomorphic" in result.text]
    assert surfaced, "the lexical signal must surface the exact-term chunk"
    assert surfaced[0].lexical_score == max(result.lexical_score for result in results)
