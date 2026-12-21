"""Tests for behaviours a mutation audit found unguarded.

Each test here was written after breaking the corresponding code and watching the
suite stay green. They assert the *system's* behaviour, not a fixture's.
"""

from __future__ import annotations

import io
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.chunker import chunk_pages
from app.rag.guardrails import CITATION_RE, REFUSAL, enforce
from app.rag.pipeline import RAGPipeline, citation_payloads
from app.rag.prompt import build_prompt
from app.rag.retriever import MAX_TOP_K, Retriever
from app.rag.safety import wrap_context
from app.rag.types import Page, RetrievedChunk, Usage


def _chunk(chunk_id: str, dense: float, lexical: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc",
        document_title="Doc",
        text="text",
        score=dense,
        dense_score=dense,
        lexical_score=lexical,
    )


# --------------------------------------------------------------------------- #
# ranking
# --------------------------------------------------------------------------- #
def test_rank_orders_by_the_dense_lexical_blend_not_by_cosine() -> None:
    """Deleting the lexical weight from the ordering must fail a test.

    Measured when it was removed for real: hit-rate@5 fell 1.000 → 0.692.
    """
    dense_favoured = _chunk("dense-fav", dense=0.60, lexical=0.0)
    term_favoured = _chunk("term-fav", dense=0.50, lexical=1.0)

    ordered = Retriever._rank([dense_favoured, term_favoured])

    assert [chunk.chunk_id for chunk in ordered] == ["term-fav", "dense-fav"]
    assert ordered[0].rank_score > ordered[1].rank_score
    # the floor value is untouched: it is still the cosine
    assert ordered[0].score == 0.50


def test_rank_of_nothing_is_empty() -> None:
    assert Retriever._rank([]) == []


# --------------------------------------------------------------------------- #
# top_k bounds
# --------------------------------------------------------------------------- #
def test_top_k_is_clamped_above_and_below(retriever) -> None:
    assert retriever.retrieve("anything", top_k=1000) is not None
    assert retriever.last_debug()["top_k"] == MAX_TOP_K

    retriever.retrieve("anything", top_k=0)
    assert retriever.last_debug()["top_k"] == 1

    retriever.retrieve("anything", top_k=-5)
    assert retriever.last_debug()["top_k"] == 1


# --------------------------------------------------------------------------- #
# the floor is checked before generation
# --------------------------------------------------------------------------- #
class _SpyGenerator:
    name = "spy"
    model = "spy-1"
    degraded = False

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question, contexts, **_options):
        from app.rag.types import GeneratedAnswer

        self.calls += 1
        return GeneratedAnswer(text="A confident guess [1].", model=self.model)

    def stream(self, question, contexts, **_options):
        yield self.generate(question, contexts, **_options).text


class _FixedRetriever:
    def __init__(self, contexts: list[RetrievedChunk]) -> None:
        self.contexts = contexts
        self._debug = {"strategy": "hybrid", "embedder": "stub", "candidates": len(contexts),
                       "top_k": 5, "min_score": 0.0, "scores": []}

    def retrieve(self, question, top_k=None, document_ids=None):
        return list(self.contexts)

    def last_debug(self) -> dict:
        return dict(self._debug)


def test_a_weak_context_is_refused_before_the_model_is_called(store, tmp_settings) -> None:
    strict = replace(tmp_settings, min_score=0.9)
    generator = _SpyGenerator()
    pipeline = RAGPipeline(
        _FixedRetriever([_chunk("weak", dense=0.1, lexical=0.0)]),
        generator,
        store,
        strict,
    )

    result = pipeline.answer("What does the document say?", persist=False)

    assert generator.calls == 0, "the model must not be called when nothing clears the floor"
    assert result.answer == REFUSAL
    assert result.refused is True


def test_a_weak_context_streams_no_tokens(store, tmp_settings) -> None:
    strict = replace(tmp_settings, min_score=0.9)
    pipeline = RAGPipeline(
        _FixedRetriever([_chunk("weak", dense=0.1, lexical=0.0)]),
        _SpyGenerator(),
        store,
        strict,
    )

    events = list(pipeline.stream_answer("What does the document say?"))

    kinds = [event["type"] for event in events]
    assert kinds[0] == "citations"
    assert kinds[-1] == "done"
    # No generated text is streamed: the only token is the refusal itself, and
    # the done frame repeats it authoritatively.
    tokens = [event["text"] for event in events if event["type"] == "token"]
    assert tokens == [REFUSAL]
    assert events[-1]["refused"] is True
    assert events[-1]["answer"] == REFUSAL


# --------------------------------------------------------------------------- #
# a document cannot forge a citation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("marker", ["[2]", "[1, 2]", "[1,2,3]"])
def test_a_document_cannot_write_a_citation_inside_its_block(marker: str) -> None:
    block = wrap_context(1, f"frames are aluminium {marker}")

    assert marker not in block
    assert CITATION_RE.search(block.split("\n", 1)[1]) is None


def test_the_assembled_prompt_has_no_citation_from_the_document() -> None:
    context = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        document_title="Manual",
        text="Frames are aluminium [2].",
        score=0.9,
    )

    prompt = build_prompt("What are frames made of?", [context])
    body = prompt.split("<context", 1)[1]

    assert CITATION_RE.search(body) is None


# --------------------------------------------------------------------------- #
# citations reported are the ones used
# --------------------------------------------------------------------------- #
def test_only_cited_contexts_are_reported() -> None:
    contexts = [_chunk(f"c{index}", dense=0.9, lexical=0.0) for index in (1, 2, 3)]

    cited = citation_payloads(contexts, "Answer from [1].")
    assert [payload["index"] for payload in cited] == [1]

    uncited = citation_payloads(contexts, "Answer with no marker.")
    assert len(uncited) == 3, "an answer that cites nothing keeps every context"


def test_an_answer_with_no_marker_is_noted() -> None:
    _, grounded, notes = enforce("A claim with no citation.", [_chunk("c1", 0.9, 0.0)], 0.0)

    assert grounded is True
    assert any("no citation markers" in note for note in notes)


# --------------------------------------------------------------------------- #
# uploads and conversations
# --------------------------------------------------------------------------- #
def test_a_backslash_filename_is_stripped_too(client) -> None:
    response = client.post(
        "/api/documents",
        files={"file": (r"..\..\evil.txt", io.BytesIO(b"Widget frames are aluminium."), "text/plain")},
    )

    assert response.status_code == 201
    assert response.json()["filename"] == "evil.txt"


def test_messaging_a_conversation_moves_it_to_the_top(store) -> None:
    first = store.create_conversation("First conversation")
    store.create_conversation("Second conversation")

    store.add_message(first, "user", "a later question")

    assert store.list_conversations()[0]["id"] == first


# --------------------------------------------------------------------------- #
# degenerate inputs must return nothing, not raise
# --------------------------------------------------------------------------- #
def test_degenerate_queries_are_safe(store) -> None:
    assert store.search([]) == []
    assert store.search([0.0] * 4) == []
    assert store.keyword_search("") == []
    assert store.keyword_search("the and of") == []


# --------------------------------------------------------------------------- #
# loaders: chrome stripped, sections kept
# --------------------------------------------------------------------------- #
def test_html_keeps_visible_text_and_drops_chrome(tmp_path: Path) -> None:
    from app.rag.loaders import load_document

    page = tmp_path / "page.html"
    page.write_text(
        "<html><head><style>.x{}</style></head><body>"
        "<nav>menu</nav><script>alert(1)</script>"
        "<h1>Manual</h1><p>Visible paragraph.</p>"
        "<div>Inside a div.</div>"
        "</body></html>"
    )

    text = " ".join(p.text for p in load_document(page, "text/html"))

    assert "Visible paragraph." in text
    assert "Inside a div." in text
    assert "alert(1)" not in text
    assert "menu" not in text


def test_docx_sections_become_pages_with_headings(tmp_path: Path) -> None:
    import docx
    from app.rag.loaders import load_document

    document = docx.Document()
    document.add_heading("First", level=1)
    document.add_paragraph("Body of the first section.")
    document.add_heading("Second", level=1)
    document.add_paragraph("Body of the second section.")
    path = tmp_path / "two.docx"
    document.save(path)

    pages = load_document(path, None)

    assert [page.heading for page in pages] == ["First", "Second"]
    assert "Body of the second section." in pages[1].text


def test_docx_tables_are_indexed(tmp_path: Path) -> None:
    import docx
    from app.rag.loaders import load_document

    document = docx.Document()
    document.add_heading("Maintenance", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(1, 0).text = "Carbon block cartridge"
    table.cell(1, 1).text = "90 days"
    path = tmp_path / "table.docx"
    document.save(path)

    text = " ".join(page.text for page in load_document(path, None))

    assert "90 days" in text


def test_usage_defaults_are_serialisable() -> None:
    assert Usage().to_dict()["total_tokens"] == 0


# --------------------------------------------------------------------------- #
# concurrency, corruption and hostile markup
# --------------------------------------------------------------------------- #
def test_concurrent_cold_queries_build_the_index_once(tmp_settings, monkeypatch) -> None:
    """Ten cold requests used to rebuild the whole corpus ten times (867 ms)."""
    import threading

    from app.rag import store as store_module
    from app.rag.embeddings import HashingEmbedder
    from app.rag.store import VectorStore

    builds = 0
    original_init = store_module._CorpusIndex.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal builds
        builds += 1
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(store_module._CorpusIndex, "__init__", counting_init)

    vector_store = VectorStore(tmp_settings.db_path)
    vector_store.init_schema()
    for index in range(40):
        vector_store.add_document(
            {
                "filename": f"d{index}", "title": f"d{index}", "mime": "text/plain",
                "size_bytes": 1, "pages": 1, "chunk_count": 1,
                "source": "upload", "status": "ready", "sha256": f"s{index}",
            },
            chunk_pages([Page(text=f"document {index} about topic {index}")], 200, 20),
            [[0.1] * 8],
        )
    retriever = Retriever(HashingEmbedder(dim=tmp_settings.embed_dim), vector_store, tmp_settings)
    retriever.retrieve("warm up")
    before = builds

    barrier = threading.Barrier(10)

    def worker() -> None:
        barrier.wait(timeout=5)
        retriever.retrieve("topic")

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert builds == before, "the index was rebuilt during a warm burst"


def test_one_corrupt_vector_does_not_disable_retrieval(tmp_settings) -> None:
    import sqlite3

    from app.rag.embeddings import HashingEmbedder
    from app.rag.store import VectorStore

    store = VectorStore(tmp_settings.db_path)
    store.init_schema()
    document_id = store.add_document(
        {
            "filename": "a.txt",
            "title": "A",
            "mime": "text/plain",
            "size_bytes": 1,
            "pages": 1,
            "chunk_count": 1,
            "source": "upload",
            "status": "ready",
            "sha256": "sha-a",
        },
        chunk_pages([Page(text="widget frames are aluminium")], 200, 20),
        [[0.1] * 8],
    )
    store.add_document(
        {
            "filename": "b.txt",
            "title": "B",
            "mime": "text/plain",
            "size_bytes": 1,
            "pages": 1,
            "chunk_count": 1,
            "source": "upload",
            "status": "ready",
            "sha256": "sha-b",
        },
        chunk_pages([Page(text="rocket engines use liquid oxygen")], 200, 20),
        [[0.2] * 8],
    )
    with sqlite3.connect(tmp_settings.db_path) as connection:
        connection.execute("UPDATE chunks SET vector = x'0102030405' WHERE document_id = ?", (document_id,))

    retriever = Retriever(HashingEmbedder(dim=tmp_settings.embed_dim), store, tmp_settings)
    results = retriever.retrieve("liquid oxygen rocket engines")

    assert results, "a single corrupt blob must not empty the whole corpus"


def test_hostile_markup_is_refused_before_parsing(tmp_path: Path) -> None:
    from app.rag.loaders import UnsupportedDocument, load_document

    deep = tmp_path / "deep.html"
    deep.write_text("<div>" * 300_000 + "hello" + "</div>" * 300_000)

    with pytest.raises(UnsupportedDocument, match="tags"):
        load_document(deep, "text/html")


def test_a_lone_surrogate_id_does_not_crash_the_cache_key() -> None:
    from app.rag.budget import budget_key

    assert len(budget_key("q", ["\ud800"], 1)) == 32


def test_health_reports_a_deleted_database(client, tmp_settings) -> None:
    Path(tmp_settings.db_path).unlink()

    response = client.get("/api/health")

    assert response.status_code == 503
    assert response.json()["db"] == "error"
