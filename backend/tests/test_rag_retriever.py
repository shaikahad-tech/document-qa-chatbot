"""Unit tests for the hybrid retriever (offline hashing embedder, tmp_path db)."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.rag.embeddings import HashingEmbedder
from app.rag.retriever import Retriever
from app.rag.store import VectorStore
from app.rag.types import Chunk, RetrievedChunk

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
        store.add_document(
            {"id": document_id, "title": title, "pages": len(texts)}, chunks, vectors
        )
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


def test_ranking_is_actually_applied_to_the_results(tmp_path: Path) -> None:
    """Ordering is by the dense/lexical blend, not by the cosine.

    This replaces ``test_scores_are_sorted_descending``, which asserted that
    ``score`` is monotone -- an invariant the module docstring explicitly
    denies, because ordering uses ``rank_score``. It passed on the fixture
    corpus only because the hashing embedder correlates term overlap with
    cosine, so it stayed green with the ranking deleted. Here the two signals
    disagree on purpose: a chunk with a *lower* cosine but a full lexical match
    must come first, so deleting the blend fails this test.
    """
    cosine_leader = _hit("A", "unrelated boilerplate about thermometers", dense=0.90)
    lexical_leader = _hit("B", "quantum entanglement of photon pairs", dense=0.60, lexical=1.0)
    store = _StubStore([cosine_leader, lexical_leader], [lexical_leader])
    retriever = Retriever(
        embedder=_StubEmbedder(), store=store, settings=_settings(min_score=0.0)
    )

    results = retriever.retrieve("quantum entanglement", top_k=2)

    assert [result.chunk_id for result in results] == ["B", "A"]
    ranks = [result.rank_score for result in results]
    assert ranks == sorted(ranks, reverse=True)
    scores = [result.score for result in results]
    assert scores != sorted(scores, reverse=True), (
        "the fixture must disagree: ``score`` is the cosine, not the ordering key"
    )
    for result in results:
        assert result.score == pytest.approx(result.dense_score)


def test_rank_score_is_descending_on_a_real_index(tmp_path: Path) -> None:
    """The same invariant on the fixture corpus, read off the right field."""
    retriever, _store, _ = _build(tmp_path)

    results = retriever.retrieve("light energy spacetime revenue", top_k=3)

    ranks = [result.rank_score for result in results]
    assert ranks == sorted(ranks, reverse=True)
    assert any(result.lexical_score > 0 for result in results)


def test_score_is_the_dense_cosine_and_lexical_is_reported_separately(
    tmp_path: Path,
) -> None:
    """``score`` is the dense cosine - the quantity ``min_score`` floors on."""
    retriever, _store, _ = _build(tmp_path)
    results = retriever.retrieve("chloroplasts light energy glucose", top_k=3)

    assert results
    for result in results:
        assert result.score == pytest.approx(result.dense_score)
        assert -1.0 <= result.score <= 1.0 + 1e-6
    top = results[0]
    assert top.dense_score > 0
    assert top.lexical_score >= 0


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


# --------------------------------------------------------------------------- #
# the min_score floor is a dense (cosine) floor
# --------------------------------------------------------------------------- #
def test_min_score_floor_separates_a_real_query_from_an_unrelated_one(
    tmp_path: Path,
) -> None:
    """At a realistic floor a real query returns hits and a nonsense one returns none."""
    retriever, _store, _ = _build(tmp_path, min_score=0.15)

    related = retriever.retrieve("how do chloroplasts convert light energy")
    assert related
    assert "Photosynthesis" in related[0].text
    assert all(result.score >= 0.15 for result in related)

    assert retriever.retrieve("banana smoothie recipe with mango") == []


class _StubEmbedder:
    """Query embedder with no state: the store answers are fixed below."""

    name = "stub"
    model = "stub"
    dim = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _StubStore:
    """Store whose dense and lexical hits are supplied verbatim."""

    def __init__(
        self,
        dense: list[RetrievedChunk],
        lexical: list[RetrievedChunk],
    ) -> None:
        self._dense = dense
        self._lexical = lexical

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        return list(self._dense)

    def keyword_search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        return list(self._lexical)


def _hit(
    chunk_id: str,
    text: str,
    *,
    dense: float = 0.0,
    lexical: float = 0.0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Doc",
        text=text,
        ordinal=0,
        score=dense,
        dense_score=dense,
        lexical_score=lexical,
    )


def test_a_shared_query_token_alone_does_not_clear_the_floor() -> None:
    """One shared token is not relevance: no embedding similarity, no answer.

    The old fused score gave this chunk the full lexical weight (0.25) and it
    was answered from at the default 0.15 floor.
    """
    store = _StubStore([], [_hit("c1", "a passing mention of photosynthesis", lexical=1.0)])
    retriever = Retriever(embedder=_StubEmbedder(), store=store, settings=_settings(min_score=0.15))

    assert retriever.retrieve("photosynthesis") == []
    # it was a candidate; the floor is what removed it
    assert retriever.last_debug()["candidates"] == 1


def test_a_lexical_only_chunk_is_kept_when_the_floor_allows_it() -> None:
    """With the floor off, hybrid recall still surfaces a term-only match."""
    store = _StubStore([], [_hit("c1", "a passing mention of photosynthesis", lexical=1.0)])
    retriever = Retriever(embedder=_StubEmbedder(), store=store, settings=_settings(min_score=0.0))

    results = retriever.retrieve("photosynthesis")

    assert [result.chunk_id for result in results] == ["c1"]
    assert results[0].score == 0.0
    assert results[0].lexical_score == 1.0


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
