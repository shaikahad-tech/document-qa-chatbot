"""End-to-end offline tests: ingest -> retrieve -> answer -> guardrail.

The whole path runs on ``HashingEmbedder`` + ``ExtractiveGenerator`` with
``offline_mode=True``, so the suite is deterministic and needs no API key.

Answers are asserted loosely on purpose: the offline generator is free to pick
any supporting sentences, so the tests only require that the expected fact is
present *literally* and that the answer is cited with a ``[n]`` marker -- which
is exactly what the guardrails promise.
"""

from __future__ import annotations

import re

import pytest

CITATION_RE = re.compile(r"\[\d+\]")


def _ingest(ingestor, sample_text: str, filename: str = "aurora-7-manual.txt") -> dict:
    """Ingest the sample document through the real Ingestor."""
    return ingestor.ingest_bytes(
        sample_text.encode("utf-8"),
        filename=filename,
        mime="text/plain",
        source="test",
    )


def _ask(pipeline, question: str):
    return pipeline.answer(question, persist=False)


@pytest.fixture
def ingested(pipeline, ingestor, sample_text):
    """The sample document, ingested and ready to query."""
    document = _ingest(ingestor, sample_text)
    assert document["chunk_count"] > 0
    return document


# --------------------------------------------------------------------------- #
# answerable questions
# --------------------------------------------------------------------------- #
def test_ingestion_populates_the_store(pipeline, ingestor, store, sample_text) -> None:
    document = _ingest(ingestor, sample_text)

    assert document["id"]
    assert document["chunk_count"] > 0
    assert store.count_chunks() == document["chunk_count"]
    assert [d["id"] for d in store.list_documents()] == [document["id"]]


@pytest.mark.parametrize(
    "question, expected_keyword",
    [
        (
            "How many litres of potable water does the Aurora-7 produce each day?",
            "1,200",
        ),
        (
            "How often must the carbon block cartridge be replaced?",
            "90 days",
        ),
        (
            "What does an amber status light indicate?",
            "sediment filter is clogged",
        ),
    ],
)
def test_grounded_answers_cite_the_document(
    ingested, pipeline, question: str, expected_keyword: str
) -> None:
    result = _ask(pipeline, question)

    assert result.refused is False, f"unexpected refusal for: {question}"
    assert result.grounded is True
    assert expected_keyword.lower() in result.answer.lower(), (
        f"expected {expected_keyword!r} in answer: {result.answer!r}"
    )
    assert CITATION_RE.search(result.answer), f"answer carries no [n] citation: {result.answer!r}"
    assert result.contexts, "no contexts were retrieved for an answerable question"
    assert result.latency_ms >= 0


def test_answer_reports_usage_and_contexts(ingested, pipeline) -> None:
    result = _ask(pipeline, "How often must the carbon block cartridge be replaced?")

    assert result.contexts
    assert all(ctx.text for ctx in result.contexts)
    assert result.usage is not None
    assert isinstance(result.notes, list)


# --------------------------------------------------------------------------- #
# unanswerable question -> refusal
# --------------------------------------------------------------------------- #
def test_unanswerable_question_refuses(ingested, pipeline) -> None:
    from app.rag.guardrails import REFUSAL

    result = _ask(pipeline, "What is the maximum towing capacity of the trailer hitch?")

    assert result.refused is True
    assert result.grounded is False
    assert result.answer == REFUSAL


def test_refusal_is_returned_for_an_empty_index(tmp_settings, store, retriever, generator) -> None:
    """Asking with nothing ingested must refuse, not raise."""
    from app.rag.guardrails import REFUSAL
    from app.rag.pipeline import RAGPipeline

    empty_pipeline = RAGPipeline(retriever, generator, store, tmp_settings)
    result = empty_pipeline.answer("What does the manual say about the battery?", persist=False)

    assert result.refused is True
    assert result.grounded is False
    assert result.answer == REFUSAL


# --------------------------------------------------------------------------- #
# streaming
# --------------------------------------------------------------------------- #
def test_stream_emits_citations_tokens_then_done(ingested, pipeline) -> None:
    events = list(
        pipeline.stream_answer("How many litres of potable water does the Aurora-7 produce each day?")
    )

    assert events, "stream produced no events"
    types = [event["type"] for event in events]

    assert types[0] == "citations", f"stream must open with citations, got {types[:3]}"
    assert types[-1] == "done", f"stream must close with done, got {types[-3:]}"
    assert types.count("citations") == 1
    assert types.count("done") == 1

    token_positions = [i for i, kind in enumerate(types) if kind == "token"]
    assert token_positions, "stream produced no token events"
    assert token_positions == sorted(token_positions)
    assert all(types.index("citations") < i < types.index("done") for i in token_positions)

    citations = events[0]["citations"]
    assert citations, "citations event carried no citations"

    text = "".join(event["text"] for event in events if event["type"] == "token")
    assert text.strip()
    assert "1,200" in text or "1,200" in " ".join(str(c) for c in citations)

    done = events[-1]
    assert done["grounded"] is True
    assert "usage" in done
    assert done["latency_ms"] >= 0


def test_stream_refuses_on_unanswerable_question(ingested, pipeline) -> None:
    events = list(pipeline.stream_answer("Who won the 1994 football world cup?"))
    types = [event["type"] for event in events]

    assert types[0] == "citations"
    assert types[-1] == "done"
    assert events[-1]["grounded"] is False


# --------------------------------------------------------------------------- #
# idempotent ingestion
# --------------------------------------------------------------------------- #
def test_reingesting_identical_bytes_does_not_duplicate(pipeline, ingestor, store, sample_text) -> None:
    first = _ingest(ingestor, sample_text)
    chunks_after_first = store.count_chunks()

    second = _ingest(ingestor, sample_text)

    assert second["id"] == first["id"], "duplicate detection by sha256 did not return the same document"
    assert len(store.list_documents()) == 1
    assert store.count_chunks() == chunks_after_first


def test_ingesting_different_bytes_creates_a_second_document(ingestor, store, sample_text) -> None:
    first = _ingest(ingestor, sample_text)
    second = _ingest(ingestor, sample_text + "\n\nAppendix: serial numbers.\n", filename="manual-v2.txt")

    assert second["id"] != first["id"]
    assert len(store.list_documents()) == 2


# --------------------------------------------------------------------------- #
# HTTP surface, offline
# --------------------------------------------------------------------------- #
def test_health_endpoint_reports_offline_container(client) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["gemini_enabled"] is False
