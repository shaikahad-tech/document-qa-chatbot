"""Switching the embedder must not leave a library that silently answers nothing."""

from __future__ import annotations

import dataclasses

import app.rag.embeddings as embeddings
import pytest
from app.rag.embeddings import FallbackEmbedder, HashingEmbedder
from app.services.container import build_container
from app.services.ingest import IngestionError

TEXT = b"The Aurora-7 pump makes 1200 litres a day. The carbon filter lasts 90 days."
QUESTION = "How long does the carbon filter last?"


class Provider:
    """Stands in for Gemini: same length of vector, unrelated space."""

    name = "gemini"

    def __init__(self, dim: int, down: bool = False) -> None:
        self.dim, self.down, self.space = dim, down, f"gemini:test:{dim}"
        self._inner = HashingEmbedder(dim=dim, ngram_sizes=(2, 5))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.down:
            raise RuntimeError("quota")
        return [[-value for value in vector] for vector in self._inner.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@pytest.fixture
def open_library(tmp_settings, monkeypatch):
    """Open the same database with the local embedder or with the provider."""
    real = embeddings.get_embedder
    opened = []

    def open_(provider: Provider | None = None):
        def choose(settings):
            if provider is None or settings.embeddings == "local":
                return real(settings)
            return FallbackEmbedder(provider, dim=settings.embed_dim)

        monkeypatch.setattr(embeddings, "get_embedder", choose)
        for container in opened:
            container.close()
        chosen = "gemini" if provider else "local"
        container = build_container(dataclasses.replace(tmp_settings, embeddings=chosen))
        # In-process: a worker process would not see the stand-in provider.
        container.ingestor = getattr(container.ingestor, "_inner", container.ingestor)
        opened.append(container)
        return container

    yield open_
    for container in opened:
        container.close()


def vectors(container) -> list[bytes]:
    return [bytes(chunk["vector"]) for chunk in container.store.all_chunks()]


def forget_space(container) -> None:
    """What a database written before spaces were recorded looks like."""
    with container.store._conn as connection:
        connection.execute("DELETE FROM vector_space")


@pytest.mark.parametrize("recorded", [True, False])
def test_a_library_is_re_embedded_when_the_embedder_changes(
    open_library, tmp_settings, recorded: bool
) -> None:
    library = open_library(Provider(tmp_settings.embed_dim))
    library.ingestor.ingest_bytes(TEXT, "pump.txt")
    chat = library.pipeline.answer(QUESTION)
    if not recorded:
        forget_space(library)

    library = open_library()

    assert "90 days" in library.pipeline.answer(QUESTION).answer
    assert library.store.vector_space() == library.embedder.space
    assert library.index_error == ""
    assert len(library.store.list_documents()) == 1
    assert library.store.get_conversation(chat.conversation_id) is not None


def test_an_unlabelled_library_in_the_right_space_is_only_labelled(open_library) -> None:
    library = open_library()
    library.ingestor.ingest_bytes(TEXT, "pump.txt")
    forget_space(library)
    version = library.store.corpus_version()

    library = open_library()

    assert library.store.vector_space() == library.embedder.space
    assert library.store.corpus_version() == version  # nothing was rewritten


def test_an_unlabelled_library_with_old_accented_vectors_is_rebuilt(open_library) -> None:
    library = open_library()
    library.ingestor.ingest_bytes(TEXT, "pump.txt")
    library.ingestor.ingest_bytes("राजधानी नई दिल्ली है".encode(), "hindi.txt")
    good = vectors(library)
    with library.store._conn as connection:  # the old tokeniser saw no words here
        connection.execute("UPDATE chunks SET vector = zeroblob(4 * 768) WHERE text LIKE '%दिल्ली%'")
    forget_space(library)

    assert vectors(open_library()) == good


def test_a_failed_rebuild_keeps_the_old_index_working(open_library, tmp_settings) -> None:
    library = open_library()
    library.ingestor.ingest_bytes(TEXT, "pump.txt")
    before = vectors(library)

    library = open_library(Provider(tmp_settings.embed_dim, down=True))

    assert vectors(library) == before
    assert "could not be rebuilt" in library.index_error
    assert "90 days" in library.pipeline.answer(QUESTION).answer
    library.ingestor.ingest_bytes(TEXT * 2, "more.txt")


def test_vectors_from_another_space_are_refused(open_library, tmp_settings) -> None:
    library = open_library()
    library.ingestor.ingest_bytes(TEXT, "pump.txt")
    library.ingestor.embedder = Provider(tmp_settings.embed_dim)

    with pytest.raises(IngestionError, match="Restart"):
        library.ingestor.ingest_bytes(TEXT * 2, "more.txt")
    assert len(library.store.list_documents()) == 1


def test_health_reports_an_index_in_another_space(client) -> None:
    client.post("/api/documents/text", json={"text": TEXT.decode()})
    assert client.get("/api/health").json()["index_error"] == ""

    client.app.state.container.store.set_vector_space("gemini:other:768")

    assert "different embedding model" in client.get("/api/health").json()["index_error"]
