"""Tests for :class:`app.services.ingest.Ingestor`.

These run fully offline: the ingestor is wired to the real ``app.rag`` store and
the offline ``HashingEmbedder``, so no network or API key is involved.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

# Make ``backend/`` importable without relying on a conftest.py.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.rag.embeddings import get_embedder
from app.rag.store import VectorStore
from app.services.ingest import IngestionError, Ingestor, derive_title

PARAGRAPH = (
    "Relativity is a theory of space and time published by Albert Einstein. "
    "It states that the laws of physics are the same for all observers who are "
    "not accelerating, and that the speed of light in a vacuum is constant. "
    "The theory has two parts: special relativity, published in nineteen five, "
    "and general relativity, published in nineteen fifteen, which describes "
    "gravity as the curvature of spacetime caused by mass and energy. "
)


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #
def make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = dict(
        offline_mode=True,
        db_path=tmp_path / "docqa.sqlite3",
        upload_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        max_upload_mb=1,
        chunk_size_words=60,
        chunk_overlap_words=10,
        embed_batch_size=2,
    )
    defaults.update(overrides)
    settings = Settings(**defaults)
    settings.ensure_dirs()
    return settings


def make_ingestor(settings: Settings, embedder=None) -> tuple[Ingestor, VectorStore]:
    store = VectorStore(settings.db_path)
    store.init_schema()
    ingestor = Ingestor(
        store=store,
        embedder=embedder or get_embedder(settings),
        settings=settings,
    )
    return ingestor, store


class RecordingEmbedder:
    """Wraps a real embedder and records the size of every batch."""

    name = "recording"

    def __init__(self, inner) -> None:
        self.inner = inner
        self.dim = inner.dim
        self.batch_sizes: list[int] = []

    def embed_documents(self, texts):
        self.batch_sizes.append(len(texts))
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


def write_pdf(path: Path, text: str) -> Path:
    """Write a tiny, valid single-page PDF with a text layer."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref_at,
    )
    path.write_bytes(bytes(out))
    return path


# --------------------------------------------------------------------------- #
# ingest_file / ingest_bytes
# --------------------------------------------------------------------------- #
def test_ingest_file_returns_document_dict(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    source = tmp_path / "relativity.txt"
    source.write_text(PARAGRAPH * 3, encoding="utf-8")

    document = ingestor.ingest_file(source)

    assert document["id"]
    assert document["filename"] == "relativity.txt"
    assert document["title"]
    assert document["chunk_count"] >= 1
    assert document["pages"] >= 1
    assert document["size_bytes"] == source.stat().st_size
    assert document["status"] == "ready"
    assert document["source"] == "upload"
    assert store.count_chunks() == document["chunk_count"]
    assert len(store.list_documents()) == 1


def test_ingest_bytes_writes_uuid_named_copy(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    payload = (PARAGRAPH * 2).encode("utf-8")

    document = ingestor.ingest_bytes(payload, "notes.txt", "text/plain")

    stored = [p.name for p in settings.upload_dir.iterdir() if p.is_file()]
    assert len(stored) == 1
    assert stored[0] != "notes.txt"
    assert stored[0].endswith(".txt")
    assert len(stored[0].rsplit(".", 1)[0]) >= 32  # uuid4 hex
    assert document["filename"] == "notes.txt"
    assert (settings.upload_dir / stored[0]).read_bytes() == payload


def test_duplicate_upload_returns_existing_document(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    payload = (PARAGRAPH * 2).encode("utf-8")

    first = ingestor.ingest_bytes(payload, "notes.txt", "text/plain")
    second = ingestor.ingest_bytes(payload, "notes.txt", "text/plain")

    assert second["id"] == first["id"]
    assert len(store.list_documents()) == 1
    assert store.count_chunks() == first["chunk_count"]


def test_duplicate_detection_survives_a_new_ingestor(tmp_path: Path) -> None:
    """sha256 lives in the documents table, not just in memory."""
    settings = make_settings(tmp_path)
    payload = (PARAGRAPH * 2).encode("utf-8")

    first_ingestor, first_store = make_ingestor(settings)
    first = first_ingestor.ingest_bytes(payload, "notes.txt", "text/plain")
    first_store.close()

    second_ingestor, second_store = make_ingestor(settings)
    second = second_ingestor.ingest_bytes(payload, "notes.txt", "text/plain")

    assert second["id"] == first["id"]
    assert len(second_store.list_documents()) == 1


def test_sha256_matches_file_bytes(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    payload = (PARAGRAPH * 2).encode("utf-8")

    ingestor.ingest_bytes(payload, "notes.txt", "text/plain")

    expected = hashlib.sha256(payload).hexdigest()
    assert store.get_document_by_sha256(expected) is not None


def test_pdf_ingest(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    pdf = write_pdf(tmp_path / "tiny.pdf", PARAGRAPH[:300])

    document = ingestor.ingest_file(pdf)

    assert document["chunk_count"] >= 1
    assert document["pages"] == 1
    assert document["mime"] == "application/pdf"


def test_embeddings_are_batched(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, chunk_size_words=30, chunk_overlap_words=5, embed_batch_size=2)
    recorder = RecordingEmbedder(get_embedder(settings))
    ingestor, store = make_ingestor(settings, embedder=recorder)
    source = tmp_path / "long.txt"
    source.write_text(PARAGRAPH * 8, encoding="utf-8")

    document = ingestor.ingest_file(source)

    assert document["chunk_count"] > 2
    assert recorder.batch_sizes, "embedder was never called"
    assert max(recorder.batch_sizes) <= settings.embed_batch_size
    assert sum(recorder.batch_sizes) == document["chunk_count"]
    assert store.count_chunks() == document["chunk_count"]


# --------------------------------------------------------------------------- #
# validation errors
# --------------------------------------------------------------------------- #
def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)

    with pytest.raises(IngestionError) as excinfo:
        ingestor.ingest_bytes(b"binary", "archive.zip", "application/zip")

    assert ".zip" in str(excinfo.value)
    assert store.list_documents() == []


def test_empty_bytes_are_rejected(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)

    with pytest.raises(IngestionError) as excinfo:
        ingestor.ingest_bytes(b"", "empty.txt", "text/plain")

    assert "empty" in str(excinfo.value).lower()


def test_oversized_upload_is_rejected(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, max_upload_mb=1)
    ingestor, store = make_ingestor(settings)
    oversized = b"a" * (settings.max_upload_bytes + 1)

    with pytest.raises(IngestionError) as excinfo:
        ingestor.ingest_bytes(oversized, "big.txt", "text/plain")

    assert "too large" in str(excinfo.value).lower()
    assert store.list_documents() == []
    assert not [p for p in settings.upload_dir.iterdir() if p.is_file()]


def test_document_without_text_raises_ingestion_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)

    with pytest.raises(IngestionError) as excinfo:
        ingestor.ingest_bytes(b"   \n\n\t  \n", "blank.txt", "text/plain")

    assert "no extractable text" in str(excinfo.value).lower()
    assert store.list_documents() == []


def test_missing_file_raises_ingestion_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)

    with pytest.raises(IngestionError):
        ingestor.ingest_file(tmp_path / "nope.txt")


def test_title_can_be_overridden(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "doc.md"
    source.write_text("# Ignored heading\n\n" + PARAGRAPH, encoding="utf-8")

    document = ingestor.ingest_file(source, title="Custom title")

    assert document["title"] == "Custom title"


def test_title_derived_from_first_heading(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "doc.md"
    source.write_text("# Special Relativity\n\n" + PARAGRAPH, encoding="utf-8")

    document = ingestor.ingest_file(source)

    assert "Relativity" in document["title"]


def test_derive_title_falls_back_to_stem() -> None:
    assert derive_title("product_handbook.txt", []) == "Product Handbook"


# --------------------------------------------------------------------------- #
# samples
# --------------------------------------------------------------------------- #
def _write_samples(settings: Settings) -> None:
    settings.samples_dir.mkdir(parents=True, exist_ok=True)
    (settings.samples_dir / "relativity.md").write_text(
        "# Relativity\n\n" + PARAGRAPH, encoding="utf-8"
    )
    (settings.samples_dir / "product_handbook.txt").write_text(
        "Product Handbook\n\n" + PARAGRAPH, encoding="utf-8"
    )
    (settings.samples_dir / "ignore.json").write_text("{}", encoding="utf-8")


def test_list_samples_uses_file_stems(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    _write_samples(settings)
    ingestor, _store = make_ingestor(settings)

    samples = ingestor.list_samples()

    names = [sample["name"] for sample in samples]
    assert names == ["product_handbook", "relativity"]
    assert "ignore" not in names
    for sample in samples:
        assert set(sample) == {"name", "title", "description", "ingested"}
        assert sample["title"]
        assert sample["description"]
        assert sample["ingested"] is False


def test_ingest_sample_marks_it_ingested(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    _write_samples(settings)
    ingestor, store = make_ingestor(settings)

    document = ingestor.ingest_sample("relativity")

    assert document["source"] == "sample"
    assert document["chunk_count"] >= 1
    assert "Relativity" in document["title"]
    assert len(store.list_documents()) == 1

    samples = {sample["name"]: sample for sample in ingestor.list_samples()}
    assert samples["relativity"]["ingested"] is True
    assert samples["product_handbook"]["ingested"] is False


def test_ingest_sample_is_idempotent(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    _write_samples(settings)
    ingestor, store = make_ingestor(settings)

    first = ingestor.ingest_sample("relativity")
    second = ingestor.ingest_sample("relativity")

    assert first["id"] == second["id"]
    assert len(store.list_documents()) == 1


def test_ingest_unknown_sample_raises(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    _write_samples(settings)
    ingestor, _store = make_ingestor(settings)

    with pytest.raises(IngestionError):
        ingestor.ingest_sample("does-not-exist")


def test_ingest_sample_rejects_path_traversal(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    _write_samples(settings)
    ingestor, _store = make_ingestor(settings)

    with pytest.raises(IngestionError):
        ingestor.ingest_sample("../secrets")


def test_list_samples_without_directory_is_empty(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    for entry in settings.samples_dir.iterdir():
        entry.unlink()
    settings.samples_dir.rmdir()

    assert ingestor.list_samples() == []
