"""Overview, author, small-talk and suggestion behaviour, on the bundled samples."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest
from app.config import Settings
from app.rag.embeddings import get_embedder
from app.rag.generator import ExtractiveGenerator, GeminiGenerator
from app.rag.guardrails import REFUSAL
from app.rag.intent import small_talk
from app.rag.overview import AUTHOR, SUMMARY, detect, find_author, suggest_questions
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import Retriever
from app.rag.sentences import is_heading, stem, strip_heading
from app.rag.store import VectorStore
from app.services.ingest import Ingestor

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"
CV = (
    "JANE DOE\nBengaluru | jane@example.com\n\nSUMMARY\n"
    "AI engineer building retrieval systems for production\n\nEXPERIENCE\n"
    "• Built a search pipeline over 40k documents using FastAPI\n"
    "• Cut p95 latency from 900 ms to 210 ms by batching\n"
)


@pytest.fixture
def library(tmp_path: Path):
    """``(pipeline, store, {filename: id})`` over both samples and a CV, default floor."""
    settings = Settings(
        offline_mode=True, db_path=tmp_path / "t.sqlite3", upload_dir=tmp_path / "up",
        samples_dir=SAMPLES,
    )
    settings.ensure_dirs()
    store = VectorStore(settings.db_path)
    store.init_schema()
    embedder = get_embedder(settings)
    ingestor = Ingestor(store, embedder, settings)
    for name in ("relativity.txt", "product_handbook.md"):
        ingestor.ingest_sample(name)
    ingestor.ingest_bytes(CV.encode(), "cv.txt")
    pipeline = RAGPipeline(
        Retriever(embedder, store, settings), ExtractiveGenerator(), store, settings
    )
    return pipeline, store, {row["filename"]: row["id"] for row in store.list_documents()}


def _done(pipeline, question, **options):
    events = list(pipeline.stream_answer(question, **options))
    assert events[0]["type"] == "citations"
    return events[-1], events[0]["citations"]


@pytest.mark.parametrize("message", ["hi", "Hello!", "hey there", "Thanks a lot!", "bye", "What can you do?"])
def test_small_talk_is_answered_without_documents(library, message) -> None:
    pipeline, _store, _ids = library
    result = pipeline.answer(message, persist=False)
    done, citations = _done(pipeline, message)

    assert result.answer == done["answer"] == small_talk(message)
    assert (result.grounded, result.refused, result.contexts) == (False, False, [])
    assert (done["grounded"], done["refused"], citations) == (False, False, [])


@pytest.mark.parametrize("message", ["hi, what is relativity?", "help with refunds", "thank you letter rules"])
def test_a_question_with_a_greeting_is_not_small_talk(message) -> None:
    assert small_talk(message) is None


@pytest.mark.parametrize(
    ("question", "kind", "count"),
    [
        ("Summarise this document", SUMMARY, 2),
        ("TL;DR", SUMMARY, 2),
        ("What are the key points?", SUMMARY, 2),
        ("What's this about?", SUMMARY, 2),
        ("summarise the handbook", SUMMARY, 1),
        ("Summarise relativity.txt", SUMMARY, 1),
        ("Who is the author?", AUTHOR, 2),
        ("Who wrote Relativity?", AUTHOR, 1),
        ("Summarise the refund rules", "", 0),
        ("Who wrote the preface?", "", 0),
        ("Hi, summarise this please", SUMMARY, 2),
        ("What is the speed of light?", "", 0),
        # A reader who has just uploaded one file points at it and asks what it
        # is. Every one of these was missed, and the refusal that followed is
        # the worst thing this app can do.
        ("what is this?", SUMMARY, 2),
        ("what is this", SUMMARY, 2),
        ("What is this?", SUMMARY, 2),
        ("so what is this thing", SUMMARY, 2),
        ("tell me about this", SUMMARY, 2),
        ("describe this", SUMMARY, 2),
        ("what does this say", SUMMARY, 2),
        ("what does this document say", SUMMARY, 2),
        ("what's in here", SUMMARY, 2),
        ("whats in here", SUMMARY, 2),
        ("what am I looking at", SUMMARY, 2),
        # ...without swallowing the questions that name a topic.
        ("what is this document's refund window?", "", 0),
        ("what does this document say about refunds", "", 0),
        ("what is this policy number", "", 0),
        ("whats on the menu", "", 0),
        ("how much is the lamb", "", 0),
        ("when are you open", "", 0),
    ],
)
def test_detect(question, kind, count) -> None:
    documents = [
        {"title": "Relativity: The Special and General Theory", "filename": "relativity.txt"},
        {"title": "Meridian — Product Handbook", "filename": "product_handbook.md"},
    ]
    found, about = detect(question, documents)
    assert (found, len(about)) == (kind, count)


@pytest.mark.parametrize("question", ["Summarise Relativity.", "What are the key points?", "What is this document about?"])
def test_a_summary_is_complete_cited_sentences(library, question) -> None:
    pipeline, _store, ids = library
    result = pipeline.answer(question, document_ids=[ids["relativity.txt"]], persist=False)
    done, citations = _done(pipeline, question, document_ids=[ids["relativity.txt"]])

    assert done["answer"] == result.answer
    assert result.grounded and not result.refused
    bullets = result.answer.splitlines()
    assert 4 <= len(bullets) <= 6
    assert len(set(bullets)) == len(bullets)
    assert "The present book is intended" in bullets[0]
    for bullet in bullets:
        assert bullet.startswith("- [")
        sentence = bullet.split("] ", 1)[1]
        assert sentence[0].isupper() and sentence[-1] in ".!”)_"
        assert not is_heading(sentence)
    assert all(0.0 < item["score"] <= 1.0 for item in citations)


def test_an_overview_of_several_documents_covers_each(library) -> None:
    pipeline, _store, ids = library
    answer = pipeline.answer("Summarise my documents", persist=False)
    cited = {
        context.document_id
        for index, context in enumerate(answer.contexts, start=1)
        if f"[{index}]" in answer.answer
    }
    assert cited == set(ids.values())


def test_a_document_without_sentences_is_still_summarised(library) -> None:
    pipeline, _store, ids = library
    answer = pipeline.answer("Summarise this", document_ids=[ids["cv.txt"]], persist=False)
    assert "Built a search pipeline over 40k documents using FastAPI" in answer.answer
    assert "@" not in answer.answer


def test_who_wrote_this(library) -> None:
    pipeline, _store, ids = library
    known = pipeline.answer("Who wrote this?", document_ids=[ids["relativity.txt"]], persist=False)
    unknown = pipeline.answer("Who wrote this?", document_ids=[ids["product_handbook.md"]], persist=False)
    assert "Albert Einstein." in known.answer and known.grounded
    assert unknown.answer == REFUSAL and unknown.refused


@pytest.mark.parametrize(
    ("text", "title", "author"),
    [
        ("Quarterly sales report by Jane Doe March 2024", "Quarterly sales report", "Jane Doe"),
        ("Author: Mary Ann O'Brien Date: 2020", "", "Mary Ann O'Brien"),
        ("GREAT EXPECTATIONS BY CHARLES DICKENS CHAPTER I", "", "CHARLES DICKENS"),
        ("Translated by Robert Lawson", "", ""),
        ("a theory proposed by Hendrik Lorentz", "", ""),
    ],
)
def test_find_author(text, title, author) -> None:
    assert find_author(text, title) == author


def test_every_suggested_question_is_answered(library) -> None:
    pipeline, store, ids = library
    for name, document_id in ids.items():
        rows = store.all_chunks([document_id])
        questions = suggest_questions(store.get_document(document_id)["title"], rows)
        assert 1 <= len(questions) <= 4, name
        assert len(set(questions)) == len(questions)
        for question in questions:
            answer = pipeline.answer(question, document_ids=[document_id], persist=False)
            assert answer.grounded, (name, question)
    assert suggest_questions("Empty", []) == []


def test_a_document_without_prose_still_suggests_its_own_subjects() -> None:
    """A menu has no headings and no "the X of Y" phrases, only names."""
    text = (
        "THE LAUNCH MENU\n"
        "Rogan Josh 320. Slow-cooked lamb in Kashmiri chilli.\n"
        "Chicken Mandi 260. Charcoal-smoked basmati with roasted chicken.\n"
        "Chicken Mandi is served from six in the evening.\n"
    )
    chunks = [{
        "id": "c1", "document_id": "d1", "document_title": "THE LAUNCH MENU",
        "text": text, "heading": None, "ordinal": 0, "page": 1,
    }]
    questions = suggest_questions("THE LAUNCH MENU", chunks)

    assert questions[0] == "What is this document about?"
    assert any("Chicken Mandi" in question for question in questions[1:]), questions


def test_a_date_range_running_into_a_heading_is_not_a_subject() -> None:
    """A CV reads as "Jul 2024 - Present Software Developer"; that is a seam."""
    text = (
        "SHAIK AHAD\n"
        "Jul 2024 - Present Software Developer at Meta Quest.\n"
        "Built Meta Quest tooling. Meta Quest shipped in March 2025.\n"
    )
    chunks = [{
        "id": "c1", "document_id": "d1", "document_title": "SHAIK AHAD",
        "text": text, "heading": None, "ordinal": 0, "page": 1,
    }]
    questions = suggest_questions("SHAIK AHAD", chunks)

    assert not any("Present Software" in question for question in questions), questions
    assert any("Meta Quest" in question for question in questions), questions


def test_a_greeting_does_not_change_the_question(library) -> None:
    pipeline, _store, _ids = library
    plain = pipeline.answer("What is simultaneity?", persist=False)
    greeted = pipeline.answer("hi, what is simultaneity?", persist=False)
    assert greeted.answer == plain.answer != REFUSAL


def test_a_follow_up_on_the_sample_book(library) -> None:
    pipeline, _store, _ids = library
    first = pipeline.answer("What is the speed of light?")
    limits = pipeline.answer("what about its limits?", conversation_id=first.conversation_id)
    assert "limiting velocity" in limits.answer


def test_exceeding_the_speed_of_light_is_found(library) -> None:
    pipeline, _store, ids = library
    answer = pipeline.answer(
        "Why can the speed of light not be exceeded?",
        document_ids=[ids["relativity.txt"]], persist=False,
    )
    assert "neither be reached nor exceeded" in answer.answer


@pytest.mark.parametrize(
    "question",
    ["What is the capital of France?", "Why is the sky blue?", "Who is the CEO of Meridian?",
     "Who is the president of the United States?", "What is Bitcoin?"],
)
def test_questions_the_documents_do_not_answer_are_refused(library, question) -> None:
    pipeline, _store, _ids = library
    assert pipeline.answer(question, persist=False).refused


def test_headings_and_contents_entries_are_not_statements() -> None:
    assert is_heading("The Heuristic Value of the Theory of Relativity XV.")
    assert is_heading("PART II: THE GENERAL THEORY OF RELATIVITY XVIII.")
    assert is_heading("Special and General Principle of Relativity")
    assert not is_heading("Owner: Platform Product Group")
    assert not is_heading("The method is explained in section XII.")
    assert strip_heading("GENERAL RESULTS OF THE THEORY It is clear") == "It is clear"
    assert strip_heading("NASA Administrator said so.") == "NASA Administrator said so."
    assert stem("exceeded") == stem("exceeds") == stem("exceed")


class _QuotaResponse:
    status_code = 429
    text = "quota exceeded"
    headers = MappingProxyType({})

    def read(self) -> bytes:
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        return None


class _QuotaClient:
    """An httpx stand-in whose every call is refused for quota."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def post(self, _url, json, **_options):
        self.bodies.append(json)
        return _QuotaResponse()

    def stream(self, _method, _url, json, **_options):
        return self.post(_url, json)


@pytest.mark.parametrize("question", ["Summarise this", "Why can the speed of light not be exceeded?"])
def test_a_spent_gemini_quota_still_answers_marked_degraded(library, question) -> None:
    offline, store, ids = library
    client = _QuotaClient()
    pipeline = RAGPipeline(
        offline.retriever, GeminiGenerator("key", model="one", client=client), store, offline.settings
    )
    scope = {"document_ids": [ids["relativity.txt"]]}

    expected = offline.answer(question, persist=False, **scope).answer
    result = pipeline.answer(question, persist=False, **scope)
    done, _citations = _done(pipeline, question, **scope)

    assert len(client.bodies) == 1  # the stream did not ask the spent model again
    assert result.answer == done["answer"] == expected != REFUSAL
    assert result.degraded and done["degraded"]


def test_gemini_can_write_while_the_local_index_searches(monkeypatch) -> None:
    settings = Settings(gemini_api_key="key")
    assert settings.gemini_enabled and get_embedder(settings).name == "hashing"
    assert get_embedder(Settings(gemini_api_key="key", embeddings="gemini")).name == "gemini"
    monkeypatch.setenv("EMBEDDINGS", "Gemini")
    assert Settings.from_env().embeddings == "gemini"
    monkeypatch.setenv("EMBEDDINGS", "openai")
    with pytest.raises(ValueError, match="EMBEDDINGS"):
        Settings.from_env()


@pytest.mark.parametrize(
    "question", ["What are the key points of the relativity book?", "summarise the relativity pdf"]
)
def test_a_document_is_named_by_title_plus_what_it_is(question) -> None:
    documents = [
        {"id": "a", "title": "Relativity: The Special Theory", "filename": "relativity.txt"},
        {"id": "b", "title": "Harvest plan", "filename": "harvest.pptx"},
    ]
    kind, chosen = detect(question, documents)
    assert kind == SUMMARY and [d["id"] for d in chosen] == ["a"]
