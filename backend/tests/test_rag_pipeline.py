"""End-to-end tests for the RAG pipeline, using fakes (no network, no API key).

The store is a real :class:`VectorStore` on ``tmp_path`` because persistence is
part of the contract; only the retriever and generator are faked.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from app.config import Settings
from app.rag import generator as generator_module
from app.rag.generator import ExtractiveGenerator, GeminiGenerator
from app.rag.guardrails import REFUSAL, enforce, strip_invalid_citations
from app.rag.pipeline import MAX_WHOLE_CHUNKS, RAGPipeline, citation_payloads
from app.rag.prompt import SYSTEM_PROMPT, build_prompt, format_contexts
from app.rag.store import VectorStore
from app.rag.types import AnswerResult, Chunk, GeneratedAnswer, RetrievedChunk, Usage

QUESTION = "What does special relativity say about the speed of light?"

CONTEXT_TEXT = (
    "Special relativity states that the speed of light in vacuum is the same for "
    "all observers, independent of the motion of source and observer."
)


def _context(score: float = 0.82, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        document_id="doc-1",
        document_title="Relativity",
        text=CONTEXT_TEXT,
        ordinal=index,
        page=12,
        heading="Special relativity",
        score=score,
        dense_score=score,
        lexical_score=0.5,
    )


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict = {
        "gemini_api_key": None,
        "min_score": 0.15,
        "hybrid_search": True,
        "top_k": 3,
        "max_question_chars": 2000,
        "db_path": tmp_path / "rag.sqlite3",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


class FakeRetriever:
    """Returns a fixed context list and records the questions it saw."""

    def __init__(self, contexts: list[RetrievedChunk]) -> None:
        self.contexts = contexts
        self.questions: list[str] = []
        self.calls = 0

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        self.calls += 1
        self.questions.append(question)
        return list(self.contexts)


class FakeGenerator:
    """Deterministic generator; optionally reports zero usage or degradation."""

    name = "fake"
    model = "fake-1"

    def __init__(
        self,
        text: str,
        *,
        degraded: bool = False,
        report_usage: bool = True,
        explode: bool = False,
    ) -> None:
        self.text = text
        self.degraded = degraded
        self.report_usage = report_usage
        self.explode = explode

    def _usage(self, completion: str) -> Usage:
        if not self.report_usage:
            return Usage(model=self.model)
        return Usage(
            prompt_tokens=100,
            completion_tokens=len(completion.split()),
            total_tokens=100 + len(completion.split()),
            model=self.model,
        )

    def generate(self, question: str, contexts: list[RetrievedChunk], **_options) -> GeneratedAnswer:
        if self.explode:
            raise RuntimeError("provider exploded")
        return GeneratedAnswer(
            text=self.text,
            usage=self._usage(self.text),
            model=self.model,
            degraded=self.degraded,
        )

    def stream(self, question: str, contexts: list[RetrievedChunk], **_options) -> Iterator[str]:
        if self.explode:
            raise RuntimeError("provider exploded")
        words = self.text.split(" ")
        for index, word in enumerate(words):
            yield word if index == 0 else f" {word}"


def _pipeline(
    tmp_path: Path,
    generator: FakeGenerator,
    contexts: list[RetrievedChunk],
    **overrides: object,
) -> tuple[RAGPipeline, VectorStore, FakeRetriever]:
    settings = _settings(tmp_path, **overrides)
    store = VectorStore(settings.db_path)
    store.init_schema()
    retriever = FakeRetriever(contexts)
    pipeline = RAGPipeline(
        retriever=retriever, generator=generator, store=store, settings=settings
    )
    return pipeline, store, retriever


# --------------------------------------------------------------------------- #
# answer()
# --------------------------------------------------------------------------- #
def test_answer_end_to_end(tmp_path: Path) -> None:
    generator = FakeGenerator("The speed of light is constant [1].")
    pipeline, _store, retriever = _pipeline(tmp_path, generator, [_context()])

    result = pipeline.answer(QUESTION)

    assert result.answer == "The speed of light is constant [1]."
    assert result.grounded is True
    assert result.refused is False
    assert result.degraded is False
    assert len(result.contexts) == 1
    assert result.usage.total_tokens > 0
    assert result.latency_ms >= 0
    assert retriever.questions == [QUESTION]

    # retrieval and total latency are both reported
    assert any(note.startswith("retrieval_ms=") for note in result.notes)
    assert any(note.startswith("total_ms=") for note in result.notes)


def test_answer_persists_both_turns(tmp_path: Path) -> None:
    pipeline, store, _retriever = _pipeline(
        tmp_path, FakeGenerator("Answer with citation [1]."), [_context()]
    )

    result = pipeline.answer(QUESTION)

    assert result.message_id
    assert result.conversation_id
    conversation = store.get_conversation(result.conversation_id)
    assert conversation is not None
    roles = [message["role"] for message in conversation["messages"]]
    assert roles == ["user", "assistant"]
    assert conversation["messages"][0]["content"] == QUESTION
    assert conversation["messages"][1]["content"] == "Answer with citation [1]."
    assert conversation["messages"][1]["citations"][0]["index"] == 1
    assert conversation["messages"][1]["id"] == result.message_id
    assert result.answer == "Answer with citation [1]."


def test_answer_creates_conversation_title_from_question(tmp_path: Path) -> None:
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])
    pipeline.answer(QUESTION)

    conversations = store.list_conversations()
    assert len(conversations) == 1
    assert conversations[0]["title"].startswith("What does special relativity")


def test_answer_reuses_a_given_conversation(tmp_path: Path) -> None:
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])
    conversation_id = store.create_conversation("Existing chat")

    pipeline.answer(QUESTION, conversation_id=conversation_id)
    pipeline.answer(QUESTION, conversation_id=conversation_id)

    conversation = store.get_conversation(conversation_id)
    assert len(conversation["messages"]) == 4
    assert conversation["title"] == "Existing chat"


def test_answer_persist_false_writes_nothing(tmp_path: Path) -> None:
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])

    result = pipeline.answer(QUESTION, persist=False)

    assert result.answer == "ok [1]."
    assert store.list_conversations() == []
    assert result.message_id == ""


def test_answer_refuses_when_nothing_is_retrieved(tmp_path: Path) -> None:
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("hallucinated [1]."), [])

    result = pipeline.answer(QUESTION)

    assert result.answer == REFUSAL
    assert result.refused is True
    assert result.grounded is False
    assert result.contexts == []
    assert any("no context retrieved" in note for note in result.notes)
    # the refusal is still persisted, so the conversation shows what happened
    conversation = store.get_conversation(result.conversation_id)
    assert conversation["messages"][1]["content"] == REFUSAL


def test_answer_refuses_when_best_context_is_below_min_score(tmp_path: Path) -> None:
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("confident guess [1]."), [_context(score=0.01)]
    )

    result = pipeline.answer(QUESTION)

    assert result.answer == REFUSAL
    assert result.refused is True
    assert result.grounded is False
    assert any("min_score" in note for note in result.notes)


def test_answer_refuses_on_blank_question(tmp_path: Path) -> None:
    generator = FakeGenerator("should not be used [1].")
    pipeline, store, retriever = _pipeline(tmp_path, generator, [_context()])

    result = pipeline.answer("   ")

    assert result.answer == REFUSAL
    assert result.refused is True
    assert retriever.calls == 0
    assert store.list_conversations() == []


def test_answer_strips_citations_outside_the_context_range(tmp_path: Path) -> None:
    generator = FakeGenerator("Real claim [1] and invented claim [9].")
    pipeline, _store, _ = _pipeline(tmp_path, generator, [_context()])

    result = pipeline.answer(QUESTION)

    assert "[1]" in result.answer
    assert "[9]" not in result.answer
    assert any("outside 1..1" in note for note in result.notes)


def test_answer_flags_degraded_generation(tmp_path: Path) -> None:
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("extractive [1].", degraded=True), [_context()]
    )

    result = pipeline.answer(QUESTION)

    assert result.degraded is True
    assert result.grounded is True


def test_answer_estimates_usage_when_provider_reports_nothing(tmp_path: Path) -> None:
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("estimate me [1].", report_usage=False), [_context()]
    )

    result = pipeline.answer(QUESTION)

    assert result.usage.total_tokens > 0
    assert result.usage.prompt_tokens > 0


def test_answer_survives_a_generator_exception(tmp_path: Path) -> None:
    """A generator that raises must not break the request (extraction covers it)."""
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("unused", explode=True), [_context()]
    )

    result = pipeline.answer(QUESTION)

    assert result.answer  # something useful came back
    assert result.degraded is True


def test_answer_creates_a_conversation_when_the_id_is_unknown(tmp_path: Path) -> None:
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])

    pipeline.answer(QUESTION, conversation_id="does-not-exist")

    conversations = store.list_conversations()
    assert len(conversations) == 1
    assert conversations[0]["id"] != "does-not-exist"


def test_question_is_truncated_to_the_configured_limit(tmp_path: Path) -> None:
    pipeline, _store, retriever = _pipeline(
        tmp_path, FakeGenerator("ok [1]."), [_context()], max_question_chars=20
    )

    pipeline.answer("x" * 500, persist=False)

    assert len(retriever.questions[0]) == 20


# --------------------------------------------------------------------------- #
# stream_answer()
# --------------------------------------------------------------------------- #
def _collect(pipeline: RAGPipeline, **kwargs: object) -> list[dict]:
    return list(pipeline.stream_answer(QUESTION, **kwargs))  # type: ignore[arg-type]


def test_stream_event_ordering(tmp_path: Path) -> None:
    generator = FakeGenerator("The speed of light is constant [1].")
    pipeline, _store, _unused = _pipeline(tmp_path, generator, [_context()])

    events = _collect(pipeline)

    assert events[0]["type"] == "citations"
    assert events[-1]["type"] == "done"
    assert all(event["type"] == "token" for event in events[1:-1])
    assert len(events[1:-1]) > 1

    types = [event["type"] for event in events]
    assert types.count("citations") == 1
    assert types.count("done") == 1
    assert types.index("citations") < types.index("token")
    assert types.index("token") < types.index("done")


def test_stream_citations_payload(tmp_path: Path) -> None:
    contexts = [_context(0.9, 0), _context(0.4, 1)]
    pipeline, _store, _ = _pipeline(tmp_path, FakeGenerator("answer [1][2]."), contexts)

    events = _collect(pipeline)
    citations = events[0]["citations"]

    assert [citation["index"] for citation in citations] == [1, 2]
    assert citations[0]["chunk_id"] == "chunk-0"
    assert citations[0]["document_title"] == "Relativity"
    assert citations[0]["page"] == 12
    assert citations[0]["snippet"].startswith("Special relativity")
    assert {"index", "chunk_id", "document_id", "document_title", "page", "heading",
            "snippet", "score"} == set(citations[0])


def test_stream_done_event_contract(tmp_path: Path) -> None:
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("The speed of light is constant [1]."), [_context()]
    )

    events = _collect(pipeline)
    done = events[-1]

    assert set(done) == {
        "type",
        "answer",
        "grounded",
        "refused",
        "degraded",
        "usage",
        "message_id",
        "conversation_id",
        "latency_ms",
    }
    assert done["answer"] == "The speed of light is constant [1]."
    assert done["refused"] is False
    assert done["degraded"] is False
    assert done["grounded"] is True
    assert isinstance(done["latency_ms"], int)
    assert done["message_id"]
    assert done["conversation_id"]
    assert set(done["usage"]) == {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "model",
    }


def test_stream_tokens_rebuild_the_answer(tmp_path: Path) -> None:
    text = "The speed of light is constant [1]."
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator(text), [_context()])

    events = _collect(pipeline)
    streamed = "".join(event["text"] for event in events if event["type"] == "token")

    assert streamed == text
    conversation = store.get_conversation(events[-1]["conversation_id"])
    assert conversation["messages"][1]["content"] == text


def test_stream_refusal_path(tmp_path: Path) -> None:
    pipeline, _store, _ = _pipeline(tmp_path, FakeGenerator("hallucination [1]."), [])

    events = _collect(pipeline)

    assert events[0] == {"type": "citations", "citations": []}
    tokens = [event["text"] for event in events if event["type"] == "token"]
    assert "".join(tokens) == REFUSAL
    assert events[-1]["type"] == "done"
    assert events[-1]["grounded"] is False


def test_stream_handles_a_generator_exception(tmp_path: Path) -> None:
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("unused", explode=True), [_context()]
    )

    events = _collect(pipeline)

    assert events[0]["type"] == "citations"
    assert events[-1]["type"] == "done"
    streamed = "".join(event["text"] for event in events if event["type"] == "token")
    assert streamed  # extractive fallback filled the gap


def test_a_stream_that_yields_nothing_still_ends_with_done(tmp_path: Path) -> None:
    """An empty stream still owes the client a terminal ``done`` frame."""
    generator = FakeGenerator("unused")
    pipeline, store, _unused = _pipeline(tmp_path, generator, [_context()])

    class SilentPipeline(RAGPipeline):
        """Stands in for a generator that produced no events at all."""

        def _stream_events(
            self,
            question: str,
            document_ids: list[str] | None = None,
            top_k: int | None = None,
            conversation_id: str | None = None,
        ) -> Iterator[dict]:
            return iter(())

    silent = SilentPipeline(
        retriever=pipeline.retriever,
        generator=generator,
        store=store,
        settings=pipeline.settings,
    )

    events = list(silent.stream_answer(QUESTION))

    assert [event["type"] for event in events] == ["done"]
    done = events[0]
    assert done["answer"] == ""
    assert done["refused"] is True
    assert done["grounded"] is False
    assert done["message_id"] == ""
    assert isinstance(done["latency_ms"], int)
    # Same keys as a real done frame, so a client needs no special case.
    assert set(done) == {
        "type",
        "answer",
        "grounded",
        "refused",
        "degraded",
        "usage",
        "message_id",
        "conversation_id",
        "latency_ms",
    }


def test_a_stream_that_omits_done_gets_one_appended(tmp_path: Path) -> None:
    """Tokens without a ``done`` are still terminated by one."""
    generator = FakeGenerator("unused")
    pipeline, store, _unused = _pipeline(tmp_path, generator, [_context()])

    class TruncatedPipeline(RAGPipeline):
        def _stream_events(
            self,
            question: str,
            document_ids: list[str] | None = None,
            top_k: int | None = None,
            conversation_id: str | None = None,
        ) -> Iterator[dict]:
            yield {"type": "citations", "citations": []}
            yield {"type": "token", "text": "half an ans"}

    truncated = TruncatedPipeline(
        retriever=pipeline.retriever,
        generator=generator,
        store=store,
        settings=pipeline.settings,
    )

    events = list(truncated.stream_answer(QUESTION, conversation_id="conv-1"))

    assert [event["type"] for event in events] == ["citations", "token", "done"]
    assert events[-1]["conversation_id"] == "conv-1"


def test_a_complete_stream_ends_with_exactly_one_done(tmp_path: Path) -> None:
    """The guarantee must not add a second terminal frame to a normal stream."""
    pipeline, _store, _ = _pipeline(
        tmp_path, FakeGenerator("The speed of light is constant [1]."), [_context()]
    )

    events = _collect(pipeline)

    assert [event["type"] for event in events].count("done") == 1
    assert events[-1]["type"] == "done"


# --------------------------------------------------------------------------- #
# guardrails (exercised through the pipeline, plus direct units)
# --------------------------------------------------------------------------- #
def test_strip_invalid_citations_keeps_valid_markers() -> None:
    cleaned, notes = strip_invalid_citations("keep [1] drop [4] and [0]", n_contexts=2)
    assert "[1]" in cleaned
    assert "[4]" not in cleaned
    assert "[0]" not in cleaned
    assert notes


def test_strip_invalid_citations_without_markers_is_a_noop() -> None:
    cleaned, notes = strip_invalid_citations("no markers here", n_contexts=3)
    assert cleaned == "no markers here"
    assert notes == []


def test_enforce_treats_the_refusal_as_ungrounded() -> None:
    cleaned, grounded, notes = enforce(REFUSAL, [_context()], min_score=0.15)
    assert cleaned == REFUSAL
    assert grounded is False
    assert notes


def test_enforce_treats_an_empty_answer_as_ungrounded() -> None:
    cleaned, grounded, _notes = enforce("   ", [_context()], min_score=0.15)
    assert cleaned == REFUSAL
    assert grounded is False


def test_enforce_marks_grounded_when_context_supports_it() -> None:
    cleaned, grounded, _notes = enforce("A claim [1].", [_context(0.5)], min_score=0.15)
    assert cleaned == "A claim [1]."
    assert grounded is True


# --------------------------------------------------------------------------- #
# extractive generator (the offline path, so it must be genuinely useful)
# --------------------------------------------------------------------------- #
def test_extractive_generator_prefixes_each_sentence_with_its_context() -> None:
    contexts = [_context(0.9, 0), _context(0.4, 1)]
    contexts[1].text = "Gravity is the curvature of spacetime produced by mass."
    contexts[1].page = 13

    answer = ExtractiveGenerator().generate(
        "How is the speed of light related to observers?", contexts
    )

    assert answer.text.startswith("- [1] ")
    assert "the speed of light in vacuum is the same for all observers" in answer.text
    assert answer.degraded is False
    assert answer.model == "extractive"


def test_extractive_generator_never_invents_text() -> None:
    contexts = [_context(0.9, 0)]
    answer = ExtractiveGenerator().generate(
        "What does special relativity say about the speed of light?", contexts
    )

    for line in answer.text.splitlines():
        quoted = line.split("] ", 1)[-1].rstrip(". ")
        assert quoted.rstrip(". ").split(" ...")[0] in CONTEXT_TEXT


def test_extractive_generator_refuses_without_overlap() -> None:
    answer = ExtractiveGenerator().generate("What is the capital of France?", [_context()])
    assert answer.text == REFUSAL


def test_extractive_generator_streams_the_same_answer() -> None:
    contexts = [_context(0.9, 0)]
    generator = ExtractiveGenerator()
    expected = generator.generate(
        "What does special relativity say about the speed of light?", contexts
    ).text
    streamed = "".join(
        generator.stream("What does special relativity say about the speed of light?", contexts)
    )
    assert streamed == expected


def test_extractive_generator_caps_sentences() -> None:
    contexts = [_context(0.9, 0)]
    contexts[0].text = (
        "Light is constant for observers. "
        "Observers measure light the same way. "
        "Light speed does not change for observers. "
        "Observers and light define spacetime."
    )
    answer = ExtractiveGenerator(max_sentences=2).generate("light observers", contexts)
    assert len(answer.text.splitlines()) == 2


# --------------------------------------------------------------------------- #
# Gemini generator: no key, provider failure, success (all without network)
# --------------------------------------------------------------------------- #
def test_gemini_generator_without_key_degrades_to_extraction() -> None:
    generator = GeminiGenerator(api_key=None, model="gemini-test")
    answer = generator.generate(
        "What does special relativity say about the speed of light?", [_context()]
    )

    assert answer.degraded is True
    assert answer.model == "extractive"
    assert "[1]" in answer.text


def test_gemini_generator_parses_a_successful_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert ":generateContent" in str(request.url)
        body = json.loads(request.content.decode())
        assert body["generationConfig"]["temperature"] == 0.2
        assert body["generationConfig"]["maxOutputTokens"] == 1024
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Light is constant [1]."}]}}],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        )

    generator = GeminiGenerator(
        api_key="k", model="gemini-test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    answer = generator.generate("speed of light", [_context()])

    assert answer.text == "Light is constant [1]."
    assert answer.degraded is False
    assert answer.usage.total_tokens == 15
    assert answer.usage.prompt_tokens == 10
    assert answer.usage.model == "gemini-test"


def test_gemini_generator_falls_back_on_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(generator_module.time, "sleep", lambda _seconds: None)
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    generator = GeminiGenerator(
        api_key="k", model="gemini-test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    answer = generator.generate("speed of light", [_context()])

    assert len(attempts) == 2  # retried, then degraded
    assert answer.degraded is True
    assert generator.degraded is True
    assert "[1]" in answer.text


def test_gemini_generator_streams_sse_and_degrades_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(generator_module.time, "sleep", lambda _seconds: None)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert "streamGenerateContent" in str(request.url)
        body = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Light "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"is constant [1]."}]}}],'
            '"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":4,'
            '"totalTokenCount":12}}\n\n'
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "boom"}})

    good = GeminiGenerator(
        api_key="k", model="m", client=httpx.Client(transport=httpx.MockTransport(ok_handler))
    )
    assert "".join(good.stream("speed of light", [_context()])) == "Light is constant [1]."
    assert good.last_usage.total_tokens == 12

    bad = GeminiGenerator(
        api_key="k", model="m", client=httpx.Client(transport=httpx.MockTransport(bad_handler))
    )
    streamed = "".join(bad.stream("speed of light", [_context()]))
    assert bad.degraded is True
    assert "[1]" in streamed  # extractive fallback took over


# --------------------------------------------------------------------------- #
# regressions: request-scoped state, stream reconciliation, persistence errors
# --------------------------------------------------------------------------- #
def test_pipeline_keeps_no_request_scoped_state(tmp_path: Path) -> None:
    """The pipeline is shared by every threadpool thread, so it holds no ids."""
    pipeline, _store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])

    assert not hasattr(pipeline, "last_message_id")
    assert not hasattr(pipeline, "last_conversation_id")


def test_concurrent_answers_keep_their_own_ids_and_debug(tmp_path: Path) -> None:
    """Two overlapping calls must not swap message ids or retrieval debug."""
    per_question = {
        "alpha": [_context(0.9, 0), _context(0.8, 1)],
        "beta": [_context(0.9, 0), _context(0.8, 1), _context(0.7, 2)],
    }

    class PerQuestionRetriever:
        def __init__(self) -> None:
            self.questions: list[str] = []

        def retrieve(
            self,
            question: str,
            top_k: int | None = None,
            document_ids: list[str] | None = None,
        ) -> list[RetrievedChunk]:
            self.questions.append(question)
            return list(per_question[question])

    class SlowGenerator(FakeGenerator):
        def generate(self, question: str, contexts: list[RetrievedChunk], **_options) -> GeneratedAnswer:
            # Widen the window in which the old shared attributes were read.
            time.sleep(0.05)
            return super().generate(question, contexts)

    settings = _settings(tmp_path)
    store = VectorStore(settings.db_path)
    store.init_schema()
    pipeline = RAGPipeline(
        retriever=PerQuestionRetriever(),
        generator=SlowGenerator("answer [1]."),
        store=store,
        settings=settings,
    )

    results: dict[str, AnswerResult] = {}
    barrier = threading.Barrier(2)

    def ask(question: str) -> None:
        barrier.wait()
        results[question] = pipeline.answer(question)

    threads = [threading.Thread(target=ask, args=(question,)) for question in per_question]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert set(results) == set(per_question)
    assert results["alpha"].message_id != results["beta"].message_id
    assert results["alpha"].retrieval_debug["candidates"] == 2
    assert results["beta"].retrieval_debug["candidates"] == 3
    assert results["alpha"].retrieval_debug["scores"] == [0.9, 0.8]
    assert results["beta"].retrieval_debug["scores"] == [0.9, 0.8, 0.7]

    for question, result in results.items():
        conversation = store.get_conversation(result.conversation_id)
        assert conversation["messages"][0]["content"] == question
        assert conversation["messages"][1]["id"] == result.message_id


def test_stream_does_not_append_the_refusal_to_streamed_text(tmp_path: Path) -> None:
    """The guardrail verdict wins: tokens stay raw, ``done.answer`` is final."""
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("[9]"), [_context()])

    events = _collect(pipeline)
    streamed = "".join(event["text"] for event in events if event["type"] == "token")
    done = events[-1]

    assert streamed == "[9]"
    assert REFUSAL not in streamed
    assert done["answer"] == REFUSAL
    assert done["refused"] is True
    assert done["grounded"] is False
    # what was stored is the guardrailed answer, not the streamed text
    conversation = store.get_conversation(done["conversation_id"])
    assert conversation["messages"][1]["content"] == REFUSAL


def test_stream_reports_ids_and_usage_without_shared_state(tmp_path: Path) -> None:
    """Streaming usage is derived from this call, never read off the generator."""
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])

    events = _collect(pipeline)
    done = events[-1]

    assert done["usage"]["total_tokens"] > 0
    assert store.get_conversation(done["conversation_id"])["messages"][1]["id"] == done["message_id"]


def test_persist_failure_propagates_instead_of_reporting_success(tmp_path: Path) -> None:
    """A turn that was not written must not be answered with a 200."""
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("ok [1]."), [_context()])

    def boom(*args: object, **kwargs: object) -> str:
        raise RuntimeError("disk full")

    store.add_turn = boom  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="disk full"):
        pipeline.answer(QUESTION)


def test_generator_failure_uses_the_injected_fallback(tmp_path: Path) -> None:
    """The fallback comes from the composition root, not from ad hoc construction."""
    settings = _settings(tmp_path)
    store = VectorStore(settings.db_path)
    store.init_schema()
    pipeline = RAGPipeline(
        retriever=FakeRetriever([_context()]),
        generator=FakeGenerator("unused", explode=True),
        store=store,
        settings=settings,
        fallback=FakeGenerator("fallback [1]."),
    )

    result = pipeline.answer(QUESTION, persist=False)

    assert result.answer == "fallback [1]."
    assert result.degraded is True


# --------------------------------------------------------------------------- #
# prompt construction
# --------------------------------------------------------------------------- #
def test_format_contexts_block_shape() -> None:
    rendered = format_contexts([_context(0.9, 0)])
    first_line = rendered.splitlines()[0]
    assert first_line == "[1] (Relativity, p. 12, Special relativity)"
    assert CONTEXT_TEXT in rendered
    assert format_contexts([]) == "(no context retrieved)"


def test_system_prompt_encodes_the_contract_rules() -> None:
    assert REFUSAL in SYSTEM_PROMPT
    assert "[n]" in SYSTEM_PROMPT or "[1]" in SYSTEM_PROMPT
    assert "180" in SYSTEM_PROMPT
    assert "outside knowledge" in SYSTEM_PROMPT.lower()


def test_build_prompt_includes_question_and_context() -> None:
    prompt = build_prompt("How fast is light?", [_context()])
    assert "How fast is light?" in prompt
    assert "[1] (Relativity, p. 12" in prompt
    assert REFUSAL in prompt


# --------------------------------------------------------------------------- #
# the whole corpus, when it fits
# --------------------------------------------------------------------------- #
MENU_TEXT = (
    "THE LAUNCH MENU Open Tuesday to Sunday, 12:00 to 15:00. Closed Mondays. "
    "Slow-roast lamb shoulder, salsa verde 28. Burnt basque cheesecake 9."
)


def _stock(store: VectorStore, title: str, texts: list[str]) -> str:
    """Index ``texts`` as one document, with vectors nothing will ever read."""
    chunks = [Chunk(text=text, ordinal=index) for index, text in enumerate(texts)]
    return store.add_document(
        {"filename": f"{title}.txt", "title": title, "sha256": title},
        chunks,
        [[1.0, 0.0, 0.0, 0.0] for _ in chunks],
    )


def test_a_document_that_fits_the_budget_is_sent_whole(tmp_path: Path) -> None:
    """The owner's bug: one chunk, below the floor, must still reach the model.

    The retriever is asked nothing at all -- there is no similarity to compute
    when every passage in scope is going to be sent.
    """
    generator = FakeGenerator("The lamb is 28 [1].")
    pipeline, store, retriever = _pipeline(tmp_path, generator, [])
    document_id = _stock(store, "THE LAUNCH MENU", [MENU_TEXT])

    result = pipeline.answer("how much is the lamb", document_ids=[document_id], persist=False)

    assert result.refused is False
    assert result.grounded is True
    assert result.answer == "The lamb is 28 [1]."
    assert retriever.calls == 0
    assert result.retrieval_debug["strategy"] == "whole"
    assert [context.text for context in result.contexts] == [MENU_TEXT]


def test_the_whole_corpus_path_cites_and_scores_honestly(tmp_path: Path) -> None:
    """Citations work, and every context says it was sent in full."""
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("Both [1] and [2]."), [])
    document_id = _stock(store, "THE LAUNCH MENU", ["Open Tuesdays.", "Lamb 28."])

    result = pipeline.answer("what is served", document_ids=[document_id], persist=False)

    citations = citation_payloads(result.contexts, result.answer)
    assert [citation["index"] for citation in citations] == [1, 2]
    assert [citation["snippet"] for citation in citations] == ["Open Tuesdays.", "Lamb 28."]
    # Nothing was compared to the question, so the score is not a cosine: it
    # says the whole document is present, which is what the reader is owed.
    assert [context.score for context in result.contexts] == [1.0, 1.0]
    assert result.retrieval_debug["scores"] == [1.0, 1.0]


def test_chunks_in_document_order_across_the_documents_in_scope(tmp_path: Path) -> None:
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("Both [1] and [3]."), [])
    first = _stock(store, "Menu", ["Menu line one.", "Menu line two."])
    second = _stock(store, "Hours", ["We open at noon."])

    result = pipeline.answer("what is this place like", persist=False)

    assert {context.document_id for context in result.contexts} == {first, second}
    ordinals = [(context.document_id, context.ordinal) for context in result.contexts]
    for document_id in (first, second):
        same = [ordinal for owner, ordinal in ordinals if owner == document_id]
        assert same == sorted(same), "a document's chunks must stay in reading order"


def test_a_corpus_that_does_not_fit_is_retrieved(tmp_path: Path) -> None:
    """Too many chunks to load: the similarity floor is worth paying for again."""
    pipeline, store, retriever = _pipeline(
        tmp_path, FakeGenerator("From retrieval [1]."), [_context()]
    )
    _stock(store, "Long book", [f"Passage number {index}." for index in range(MAX_WHOLE_CHUNKS + 1)])

    result = pipeline.answer(QUESTION, persist=False)

    assert retriever.calls == 1
    assert result.retrieval_debug["strategy"] != "whole"


def test_a_corpus_over_the_token_budget_is_retrieved(tmp_path: Path) -> None:
    """Few chunks, but long ones: counted from the text, not from the count."""
    pipeline, store, retriever = _pipeline(
        tmp_path, FakeGenerator("From retrieval [1]."), [_context()], context_token_budget=40
    )
    _stock(store, "Long chapters", ["word " * 400, "word " * 400])

    pipeline.answer(QUESTION, persist=False)

    assert retriever.calls == 1


def test_the_whole_corpus_path_streams_too(tmp_path: Path) -> None:
    """``answer`` and ``stream_answer`` must not disagree about the contexts."""
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator("The lamb is 28 [1]."), [])
    document_id = _stock(store, "THE LAUNCH MENU", [MENU_TEXT])

    events = list(pipeline.stream_answer("how much is the lamb", document_ids=[document_id]))

    assert [citation["snippet"] for citation in events[0]["citations"]] == [MENU_TEXT]
    done = events[-1]
    assert done["refused"] is False
    assert done["grounded"] is True
    assert done["answer"] == "The lamb is 28 [1]."


def test_the_whole_corpus_still_refuses_what_it_does_not_say(tmp_path: Path) -> None:
    """Sending everything is not the same as answering everything."""
    pipeline, store, _ = _pipeline(tmp_path, FakeGenerator(REFUSAL), [])
    document_id = _stock(store, "THE LAUNCH MENU", [MENU_TEXT])

    result = pipeline.answer(
        "What is the capital of France?", document_ids=[document_id], persist=False
    )

    assert result.refused is True
    assert result.grounded is False
