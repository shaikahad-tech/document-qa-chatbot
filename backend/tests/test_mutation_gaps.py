"""The fifteen tests the mutation audit (``mutation-audit-report.md`` §6) lists.

Each test targets one surviving mutation or one uncovered branch. The mapping
is stated on every test so a future reader can tell what a failure means:

| test                                                     | kills / covers            |
|----------------------------------------------------------|---------------------------|
| ``test_rank_orders_by_the_dense_lexical_blend``           | M51, M17                  |
| ``test_hybrid_retrieval_puts_the_exact_term_chunk_first`` | M51, M17 (end to end)     |
| ``test_top_k_is_clamped_to_the_upper_bound``              | M19                       |
| ``test_top_k_is_clamped_to_the_lower_bound``              | M47                       |
| ``test_the_pipeline_never_generates_below_the_floor``     | M24                       |
| ``test_streaming_refuses_below_the_floor``                | M24 (stream path)         |
| ``test_wrap_context_defangs_a_bracketed_number``          | M28 (the helper's use)    |
| ``test_the_rendered_prompt_has_no_citation_in_a_block``   | M28 (the prompt)          |
| ``test_upload_strips_a_windows_style_path``               | M33                       |
| ``test_a_message_moves_its_conversation_to_the_top``      | M36                       |
| ``test_citation_payloads_keep_only_the_cited_contexts``   | M42                       |
| ``test_chat_returns_only_the_cited_contexts``             | M42 (through the API)     |
| ``test_enforce_notes_a_missing_citation``                 | M50                       |
| ``test_a_retriever_that_raises_is_a_retrieval_error``     | pipeline error branch     |
| ``test_store_answers_degenerate_queries_with_nothing``    | store degenerate branches |
| ``test_loader_strips_html_chrome_and_keeps_docx_headings`` | loaders.py HTML + DOCX    |

Everything here is offline: ``HashingEmbedder`` (or a stub), a temporary
SQLite file, and the extractive generator.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.rag.guardrails import CITATION_RE, REFUSAL, enforce
from app.rag.loaders import load_document
from app.rag.pipeline import RAGPipeline, citation_payloads
from app.rag.prompt import build_prompt
from app.rag.retriever import Retriever
from app.rag.safety import wrap_context
from app.rag.store import VectorStore
from app.rag.types import Chunk, GeneratedAnswer, RetrievedChunk
from fastapi.testclient import TestClient

PARAGRAPH = (
    "Aurora-7 is a solar-powered water purification unit. It produces up to "
    "1,200 litres of potable water each day and stores the treated water in a "
    "400 litre stainless-steel tank. The carbon block cartridge is replaced "
    "every 90 days. A green status light means the unit is purifying water. "
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict = {
        "gemini_api_key": None,
        "offline_mode": True,
        "embed_dim": 4,
        "top_k": 3,
        "min_score": 0.0,
        "hybrid_search": True,
        "rerank_enabled": True,
        "db_path": tmp_path / "db" / "docqa.sqlite3",
        "upload_dir": tmp_path / "uploads",
        "samples_dir": tmp_path / "samples",
    }
    base.update(overrides)
    cfg = Settings(**base)  # type: ignore[arg-type]
    cfg.ensure_dirs()
    return cfg


def _store(tmp_path: Path, name: str = "rag.sqlite3") -> VectorStore:
    vector_store = VectorStore(tmp_path / name)
    vector_store.init_schema()
    return vector_store


def _context(
    score: float,
    *,
    chunk_id: str = "c1",
    document_id: str = "doc-1",
    title: str = "Doc",
    text: str = "The tank holds 400 litres.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_title=title,
        text=text,
        ordinal=0,
        score=score,
        dense_score=score,
    )


class _FixedEmbedder:
    """An embedder that always returns the same query vector."""

    name = "fixed"
    model = "fixed"
    dim = 4

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return list(self._vector)


class _FixedRetriever:
    """A retriever whose result is supplied verbatim."""

    embedder = None

    def __init__(self, contexts: list[RetrievedChunk]) -> None:
        self._contexts = contexts

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        return list(self._contexts)


class _BrokenRetriever:
    embedder = None

    def retrieve(self, *args: object, **kwargs: object) -> list[RetrievedChunk]:
        raise RuntimeError("the index exploded")


class _SpyGenerator:
    """Records whether the pipeline asked it to generate anything."""

    name = "spy"
    model = "spy-model"
    degraded = False

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        self.calls += 1
        return GeneratedAnswer(text="The tank holds 400 litres [1].", model="spy-model")

    def stream(self, question: str, contexts: list[RetrievedChunk]):
        self.calls += 1
        yield "The tank holds 400 litres [1]."


def _pipeline(
    tmp_path: Path,
    retriever: object,
    generator: object,
    **overrides: object,
) -> tuple[RAGPipeline, VectorStore]:
    settings = _settings(tmp_path, **overrides)
    store = _store(tmp_path)
    return RAGPipeline(retriever, generator, store, settings), store  # type: ignore[arg-type]


@contextlib.contextmanager
def _client(tmp_path: Path, **overrides: object):
    settings = _settings(tmp_path, **overrides)
    application = create_app(settings=settings)
    with TestClient(application, raise_server_exceptions=False) as client:
        yield client, settings, application


# --------------------------------------------------------------------------- #
# 1. the ranking blend (M51, M17)
# --------------------------------------------------------------------------- #
def test_rank_orders_by_the_dense_lexical_blend() -> None:
    """A chunk with a lower cosine but the exact term must rank first.

    ``score`` stays the cosine (the floor quantity); the order comes from
    ``0.75 * cosine + 0.25 * normalised lexical``. Deleting either the sort or
    the lexical weight leaves ``score`` descending and the old suite green.
    """
    dense_favoured = _context(0.60, chunk_id="dense-fav", text="unrelated prose")
    term_favoured = _context(0.50, chunk_id="term-fav", text="policy POL-1234 applies")
    dense_favoured.lexical_score = 0.0
    term_favoured.lexical_score = 1.0

    ranked = Retriever._rank([dense_favoured, term_favoured])

    assert [chunk.chunk_id for chunk in ranked] == ["term-fav", "dense-fav"]
    assert ranked[0].rank_score == pytest.approx(0.75 * 0.50 + 0.25 * 1.0)
    assert ranked[1].rank_score == pytest.approx(0.75 * 0.60)
    # the blend orders; the cosine is still what the floor compares
    assert [chunk.score for chunk in ranked] == [0.50, 0.60]


# --------------------------------------------------------------------------- #
# 2. hybrid order end to end (M51, M17)
# --------------------------------------------------------------------------- #
def test_hybrid_retrieval_puts_the_exact_term_chunk_first(tmp_path: Path) -> None:
    """Real store + real lexical index: the term match outranks the cosine."""
    settings = _settings(tmp_path, top_k=2)
    store = _store(tmp_path, "hybrid.sqlite3")
    chunks = [
        Chunk(text="alpha beta gamma delta", ordinal=0),
        Chunk(text="zygomorphic floral symmetry", ordinal=1),
    ]
    # cosines against the query vector [1, 0, 0, 0]: 0.800 and 0.552
    store.add_document(
        {"id": "doc-h", "title": "Hybrid"},
        chunks,
        [[0.8, 0.6, 0.0, 0.0], [0.55, 0.83, 0.0, 0.0]],
    )
    retriever = Retriever(_FixedEmbedder([1.0, 0.0, 0.0, 0.0]), store, settings)

    results = retriever.retrieve("zygomorphic", top_k=2)

    assert [result.text for result in results] == [
        "zygomorphic floral symmetry",
        "alpha beta gamma delta",
    ]
    # the chunk that ranked first is *not* the highest cosine
    assert results[0].score < results[1].score
    assert results[0].lexical_score > results[1].lexical_score
    ranks = [result.rank_score for result in results]
    assert ranks == sorted(ranks, reverse=True)
    assert ranks[0] > ranks[1]


# --------------------------------------------------------------------------- #
# 3 + 4. the top_k clamps (M19, M47)
# --------------------------------------------------------------------------- #
def test_top_k_is_clamped_to_the_upper_bound(tmp_path: Path) -> None:
    """``MAX_TOP_K`` is the only bound for non-HTTP callers: 100 must mean 50."""
    settings = _settings(tmp_path, top_k=5)
    store = _store(tmp_path, "many.sqlite3")
    chunks = [Chunk(text=f"filler passage number {index}", ordinal=index) for index in range(60)]
    store.add_document(
        {"id": "doc-m", "title": "Many"}, chunks, [[1.0, 0.0, 0.0, 0.0]] * 60
    )
    retriever = Retriever(_FixedEmbedder([1.0, 0.0, 0.0, 0.0]), store, settings)

    results = retriever.retrieve("filler passage", top_k=100)

    assert len(results) == 50
    assert retriever.last_debug()["top_k"] == 50


def test_top_k_is_clamped_to_the_lower_bound(tmp_path: Path) -> None:
    """``top_k=0`` is one result, not none: an empty answer is never the intent."""
    settings = _settings(tmp_path, top_k=3)
    store = _store(tmp_path, "few.sqlite3")
    chunks = [Chunk(text=f"passage {index}", ordinal=index) for index in range(3)]
    store.add_document({"id": "doc-f", "title": "Few"}, chunks, [[1.0, 0.0, 0.0, 0.0]] * 3)
    retriever = Retriever(_FixedEmbedder([1.0, 0.0, 0.0, 0.0]), store, settings)

    results = retriever.retrieve("passage", top_k=0)

    assert len(results) == 1
    assert retriever.last_debug()["top_k"] == 1


# --------------------------------------------------------------------------- #
# 5 + 6. the pipeline's pre-generation floor check (M24)
# --------------------------------------------------------------------------- #
def test_the_pipeline_never_generates_below_the_floor(tmp_path: Path) -> None:
    """A context below ``min_score`` is refused *before* the model is called.

    ``guardrails.enforce`` re-checks the same floor, so a broken pre-check still
    produces a refusal -- but only after paying for a generation, and with the
    guardrail's note instead of the pipeline's.
    """
    spy = _SpyGenerator()
    pipeline, _store = _pipeline(
        tmp_path, _FixedRetriever([_context(0.1)]), spy, min_score=0.9
    )

    result = pipeline.answer("how much water does the tank hold?", persist=False)

    assert spy.calls == 0, "the generator must not run for an ungrounded question"
    assert result.answer == REFUSAL
    assert result.refused is True
    assert result.grounded is False
    assert result.notes[0] == "no supporting context above min_score; refused"
    assert "generation_ms=0" in result.notes
    assert result.retrieval_debug["scores"] == [0.1]


def test_streaming_refuses_below_the_floor_without_a_generated_token(
    tmp_path: Path,
) -> None:
    """``citations`` then ``done``; the only token is the refusal itself."""
    spy = _SpyGenerator()
    pipeline, _store = _pipeline(
        tmp_path, _FixedRetriever([_context(0.1)]), spy, min_score=0.9
    )

    events = list(pipeline.stream_answer("how much water does the tank hold?"))

    assert events[0]["type"] == "citations"
    assert [citation["index"] for citation in events[0]["citations"]] == [1]
    assert events[-1]["type"] == "done"
    tokens = [event for event in events if event["type"] == "token"]
    assert [token["text"] for token in tokens] == [REFUSAL]
    assert spy.calls == 0
    done = events[-1]
    assert done["refused"] is True
    assert done["answer"] == REFUSAL
    assert done["grounded"] is False


# --------------------------------------------------------------------------- #
# 7 + 8. citation containment in the prompt (M28)
# --------------------------------------------------------------------------- #
def test_wrap_context_defangs_a_bracketed_number() -> None:
    """A document cannot write a citation marker into the prompt."""
    assert wrap_context(1, "see [2]") == '<context id="1">\nsee (2)\n</context>'
    assert wrap_context(3, "figure [1, 4] and [-2]") == (
        '<context id="3">\nfigure (1, 4) and (-2)\n</context>'
    )


def test_the_rendered_prompt_has_no_citation_in_a_block() -> None:
    """The prompt the model receives, not just the helper, must be clean."""
    context = _context(0.9, text="Frames are aluminium [1] and steel [2].")
    prompt = build_prompt("what are the frames made of?", [context])

    assert "(1)" in prompt and "(2)" in prompt
    block = re.search(r'<context id="1">\n(.*?)\n</context>', prompt, re.DOTALL)
    assert block is not None
    body = block.group(1)
    assert CITATION_RE.search(body) is None
    assert "[1]" not in body and "[2]" not in body


# --------------------------------------------------------------------------- #
# 9. backslash path components (M33)
# --------------------------------------------------------------------------- #
def test_upload_strips_a_windows_style_path(tmp_path: Path) -> None:
    """``Path().name`` is a no-op for backslashes on POSIX: the route must strip them."""
    with _client(tmp_path) as (client, settings, _app):
        response = client.post(
            "/api/documents",
            files={"file": ("..\\..\\evil.txt", PARAGRAPH.encode(), "text/plain")},
        )

        assert response.status_code == 201, response.text
        assert response.json()["filename"] == "evil.txt"

        stored = [path for path in settings.upload_dir.iterdir() if path.is_file()]
        assert len(stored) == 1
        assert len(stored[0].stem) == 32, "uploads are stored under a uuid stem"
        assert stored[0].suffix == ".txt"


# --------------------------------------------------------------------------- #
# 10. conversation recency (M36)
# --------------------------------------------------------------------------- #
def test_a_message_moves_its_conversation_to_the_top(store: VectorStore) -> None:
    """The list is ordered by activity, not by creation."""
    first = store.create_conversation("A")
    store.create_conversation("B")

    store.add_message(first, "user", "a question in A")

    listed = store.list_conversations()
    assert [conversation["title"] for conversation in listed] == ["A", "B"]
    assert listed[0]["updated_at"] > listed[0]["created_at"]
    assert listed[1]["updated_at"] == listed[1]["created_at"]


# --------------------------------------------------------------------------- #
# 11. citation filtering (M42)
# --------------------------------------------------------------------------- #
def test_citation_payloads_keep_only_the_cited_contexts() -> None:
    contexts = [
        _context(0.5, chunk_id=f"c{index}", title=f"Doc {index}") for index in (1, 2, 3)
    ]

    assert [payload["index"] for payload in citation_payloads(contexts, "Answer [1].")] == [1]
    assert [payload["index"] for payload in citation_payloads(contexts, "Answer [2].")] == [2]
    assert [payload["index"] for payload in citation_payloads(contexts, "Both [1, 3].")] == [
        1,
        3,
    ]
    # nothing cited -> every retrieved context (the answer used the context, it
    # just did not number it)
    assert [payload["index"] for payload in citation_payloads(contexts, "No marker.")] == [
        1,
        2,
        3,
    ]
    # no answer yet (the ``citations`` event of a stream) -> every context
    assert [payload["index"] for payload in citation_payloads(contexts)] == [1, 2, 3]


def test_chat_returns_only_the_cited_contexts(tmp_path: Path) -> None:
    """The HTTP response and the stored message agree on the *filtered* list."""
    with _client(tmp_path) as (client, _settings, application):
        upload = client.post(
            "/api/documents",
            files={"file": ("manual.txt", PARAGRAPH.encode(), "text/plain")},
        )
        assert upload.status_code == 201, upload.text

        pipeline = application.state.container.pipeline
        pipeline.retriever = _FixedRetriever(
            [
                _context(0.5, chunk_id=f"c{index}", title=f"Doc {index}") for index in (1, 2, 3)
            ]
        )
        pipeline.generator = _SpyGenerator()  # answers "… [1]." only

        response = client.post("/api/chat", json={"question": "how much water?"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["answer"].endswith("[1].")
        assert [citation["index"] for citation in body["citations"]] == [1]

        conversation = client.get(f"/api/conversations/{body['conversation_id']}").json()
        assistant = [m for m in conversation["messages"] if m["role"] == "assistant"][-1]
        assert [citation["index"] for citation in assistant["citations"]] == [1]


# --------------------------------------------------------------------------- #
# 12. the "no citation markers" note (M50)
# --------------------------------------------------------------------------- #
def test_enforce_notes_a_missing_citation() -> None:
    """An uncited but grounded answer keeps its text and is flagged in the notes."""
    cleaned, grounded, notes = enforce(
        "The tank holds 400 litres.",
        [_context(0.9)],
        min_score=0.0,
    )

    assert cleaned == "The tank holds 400 litres."
    assert grounded is True
    assert notes == ["answer carries no citation markers"]

    # ...and a cited answer is not flagged
    _cleaned, _grounded, cited_notes = enforce(
        "The tank holds 400 litres [1].", [_context(0.9)], min_score=0.0
    )
    assert cited_notes == []


# --------------------------------------------------------------------------- #
# 13. the retrieval-error branch
# --------------------------------------------------------------------------- #
def test_a_retriever_that_raises_is_a_retrieval_error(tmp_path: Path) -> None:
    """A failing retriever is a refusal with the cause in the debug notes."""
    spy = _SpyGenerator()
    pipeline, _store = _pipeline(tmp_path, _BrokenRetriever(), spy)

    result = pipeline.answer("what is in the tank?", persist=False)

    assert spy.calls == 0
    assert result.answer == REFUSAL
    assert result.refused is True
    assert result.grounded is False
    assert result.notes[0] == "no context retrieved; refused"
    assert result.retrieval_debug["notes"] == ["retrieval error: RuntimeError"]


# --------------------------------------------------------------------------- #
# 14. degenerate store queries
# --------------------------------------------------------------------------- #
def test_store_answers_degenerate_queries_with_nothing(store: VectorStore) -> None:
    """Empty and zero-length queries are ``[]``, never an exception."""
    chunks = [Chunk(text=f"passage {index} about pumps", ordinal=index) for index in range(3)]
    vectors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    store.add_document({"id": "doc-d", "title": "Degenerate"}, chunks, vectors)

    assert store.search([]) == []
    assert store.search([0.0, 0.0, 0.0, 0.0]) == []
    assert store.keyword_search("") == []
    assert store.keyword_search("   ") == []
    # a query made only of words the corpus does not contain
    assert store.keyword_search("the and of") == []
    # ...while a real query still works, so the guards are not blanket refusals
    assert store.keyword_search("pumps")
    assert store.search([1.0, 0.0, 0.0, 0.0])


# --------------------------------------------------------------------------- #
# 15. the loader contract
# --------------------------------------------------------------------------- #
def test_loader_strips_html_chrome_and_keeps_docx_headings(tmp_path: Path) -> None:
    import docx  # python-docx, a declared dependency

    html = tmp_path / "manual.html"
    html.write_text(
        """<html><head><title>Manual Title</title>
        <style>body { color: red; }</style>
        <script>var secret = "leak-me";</script></head>
        <body>
          <nav>menu-link</nav>
          <header>header-note</header>
          <h1>Section A</h1>
          <p>Visible body text about pumps.</p>
          <aside>aside-note</aside>
          <footer>footer-note</footer>
        </body></html>""",
        encoding="utf-8",
    )

    pages = load_document(html)
    text = "\n".join(page.text for page in pages)

    assert "Visible body text about pumps." in text
    assert pages[0].heading == "Section A"
    for noise in (
        "menu-link",
        "header-note",
        "aside-note",
        "footer-note",
        "leak-me",
        "color: red",
    ):
        assert noise not in text, f"HTML chrome leaked into the page text: {noise}"

    document = docx.Document()
    document.add_heading("First Section", level=1)
    document.add_paragraph("Body one about valves.")
    document.add_heading("Second Section", level=1)
    document.add_paragraph("Body two about tanks.")
    docx_path = tmp_path / "manual.docx"
    document.save(str(docx_path))

    docx_pages = load_document(docx_path)

    assert [page.heading for page in docx_pages] == ["First Section", "Second Section"]
    assert "Body one about valves." in docx_pages[0].text
    assert "Body two about tanks." in docx_pages[1].text
    assert [page.number for page in docx_pages] == [1, 2]
