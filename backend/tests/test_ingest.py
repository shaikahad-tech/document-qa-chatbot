"""Tests for :class:`app.services.ingest.Ingestor`.

These run fully offline: the ingestor is wired to the real ``app.rag`` store and
the offline ``HashingEmbedder``, so no network or API key is involved.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

# Make ``backend/`` importable without relying on a conftest.py.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.rag.embeddings import get_embedder
from app.rag.loaders import load_document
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


# --------------------------------------------------------------------------- #
# upload files: written once, removed on failure and on delete
# --------------------------------------------------------------------------- #
def _stored_files(settings: Settings) -> list[Path]:
    return sorted(path for path in settings.upload_dir.iterdir() if path.is_file())


def test_duplicate_upload_writes_no_second_file(tmp_path: Path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    payload = (PARAGRAPH * 2).encode("utf-8")
    writes: list[Path] = []
    original = Path.write_bytes

    def counting_write(path: Path, data: bytes) -> int:
        if Path(settings.upload_dir) in path.resolve().parents:
            writes.append(path)
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", counting_write)

    ingestor.ingest_bytes(payload, "notes.txt", "text/plain")
    ingestor.ingest_bytes(payload, "notes.txt", "text/plain")

    assert len(writes) == 1  # the duplicate never reaches the disk
    assert len(_stored_files(settings)) == 1


def test_duplicate_upload_is_not_reparsed_or_reembedded(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    recorder = RecordingEmbedder(get_embedder(settings))
    ingestor, _store = make_ingestor(settings, embedder=recorder)
    payload = (PARAGRAPH * 2).encode("utf-8")

    ingestor.ingest_bytes(payload, "notes.txt", "text/plain")
    batches = list(recorder.batch_sizes)

    ingestor.ingest_bytes(payload, "notes.txt", "text/plain")

    assert recorder.batch_sizes == batches


def test_failed_ingest_removes_the_stored_file(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)

    with pytest.raises(IngestionError):
        ingestor.ingest_bytes(b"   \n\n\t  \n", "blank.txt", "text/plain")

    assert _stored_files(settings) == []
    assert store.list_documents() == []


def test_failed_embedding_removes_the_stored_file(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    class BrokenEmbedder:
        name = "broken"

        def embed_documents(self, texts):
            raise RuntimeError("provider down")

        def embed_query(self, text):
            raise RuntimeError("provider down")

    ingestor, store = make_ingestor(settings, embedder=BrokenEmbedder())

    with pytest.raises(IngestionError):
        ingestor.ingest_bytes((PARAGRAPH * 2).encode("utf-8"), "notes.txt", "text/plain")

    assert _stored_files(settings) == []
    assert store.list_documents() == []


def test_deleting_the_document_removes_the_upload(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    document = ingestor.ingest_bytes((PARAGRAPH * 2).encode("utf-8"), "notes.txt", "text/plain")
    assert len(_stored_files(settings)) == 1

    assert store.delete_document(document["id"]) is True

    assert _stored_files(settings) == []


def test_ingest_file_does_not_own_the_bytes_it_reads(tmp_path: Path) -> None:
    """A file the caller passed in is never deleted with the document."""
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    source = tmp_path / "relativity.txt"
    source.write_text(PARAGRAPH * 2, encoding="utf-8")
    document = ingestor.ingest_file(source)

    assert store.delete_document(document["id"]) is True

    assert source.exists()
    assert _stored_files(settings) == []


def test_concurrent_identical_uploads_create_one_document(tmp_path: Path, monkeypatch) -> None:
    """The unique index, not the pre-flight lookup, is what makes this safe."""
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    payload = (PARAGRAPH * 2).encode("utf-8")

    original = store.get_document_by_sha256
    calls = {"count": 0}
    guard = threading.Lock()

    def blind_first_lookups(sha256):
        # Both racing ingestors pass their duplicate check before either
        # insert lands: exactly the check-then-act window.
        with guard:
            calls["count"] += 1
            blind = calls["count"] <= 2
        return None if blind else original(sha256)

    monkeypatch.setattr(store, "get_document_by_sha256", blind_first_lookups)

    results: list[dict] = []
    errors: list[BaseException] = []
    start = threading.Barrier(2)

    def worker() -> None:
        try:
            start.wait(timeout=5)
            results.append(ingestor.ingest_bytes(payload, "notes.txt", "text/plain"))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(results) == 2
    assert len({document["id"] for document in results}) == 1
    assert len(store.list_documents()) == 1
    assert store.count_chunks() == results[0]["chunk_count"]
    assert len(_stored_files(settings)) == 1


# --------------------------------------------------------------------------- #
# title derivation (front matter, H1 vs H2)
# --------------------------------------------------------------------------- #
def test_title_skips_front_matter_and_takes_the_colon_line(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "book.txt"
    source.write_text(
        "cover\n\n\nRelativity: The Special and General Theory\n\nby Albert Einstein\n\n"
        + PARAGRAPH * 2,
        encoding="utf-8",
    )

    document = ingestor.ingest_file(source)

    assert document["title"] == "Relativity: The Special and General Theory"


def test_title_prefers_a_colon_line_over_a_banner(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "book.txt"
    source.write_text(
        "ALBERT EINSTEIN REFERENCE ARCHIVE\n\n"
        "Relativity: The Special and General Theory\n\n"
        "by Albert Einstein\n\n"
        + PARAGRAPH,
        encoding="utf-8",
    )

    document = ingestor.ingest_file(source)

    assert document["title"] == "Relativity: The Special and General Theory"


def test_title_skips_short_and_named_front_matter(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "manual.txt"
    source.write_text(
        "1\n\nContents\n\nIndex\n\nWidget Assembly Guide\n\n" + PARAGRAPH,
        encoding="utf-8",
    )

    document = ingestor.ingest_file(source)

    assert document["title"] == "Widget Assembly Guide"


def test_title_keeps_a_document_whose_first_line_is_its_title(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "manual.txt"
    source.write_text("Aurora-7 Field Manual\n\nOverview\n\n" + PARAGRAPH, encoding="utf-8")

    document = ingestor.ingest_file(source)

    assert document["title"] == "Aurora-7 Field Manual"


def test_markdown_title_prefers_h1_over_h2(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    source = tmp_path / "guide.md"
    source.write_text(
        "# Widget Assembly Guide\n\n## Assembly\n\n" + PARAGRAPH,
        encoding="utf-8",
    )

    document = ingestor.ingest_file(source)

    assert document["title"] == "Widget Assembly Guide"


def test_bundled_book_title_is_not_its_front_matter() -> None:
    """The reported bug: the sample book's title came back as "cover"."""
    book = Path(__file__).resolve().parents[2] / "data" / "samples" / "relativity.txt"
    if not book.is_file():
        pytest.skip("bundled sample is not present")

    pages = load_document(book, "text/plain")

    assert derive_title(book.name, pages) == "Relativity: The Special and General Theory"


# --------------------------------------------------------------------------- #
# heading provenance
# --------------------------------------------------------------------------- #
GUIDE = (
    "# Widget Assembly Guide\n\n"
    "This guide explains how to assemble the widget from the shipping crate.\n\n"
    "## Assembly\n\n" + PARAGRAPH + "\n\n"
    "## Maintenance\n\n" + PARAGRAPH
)


def test_markdown_pages_carry_their_section_heading(tmp_path: Path) -> None:
    source = tmp_path / "guide.md"
    source.write_text(GUIDE, encoding="utf-8")

    pages = load_document(source, "text/markdown")

    assert [page.heading for page in pages] == [
        "Widget Assembly Guide",
        "Assembly",
        "Maintenance",
    ]


def test_markdown_chunks_carry_the_section_heading(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    source = tmp_path / "guide.md"
    source.write_text(GUIDE, encoding="utf-8")

    ingestor.ingest_file(source)

    headings = {chunk["heading"] for chunk in store.all_chunks()}
    assert {"Widget Assembly Guide", "Assembly", "Maintenance"} <= headings


def test_plain_text_pages_have_no_heading_but_keep_their_text(tmp_path: Path) -> None:
    source = tmp_path / "plain.txt"
    source.write_text(PARAGRAPH * 3, encoding="utf-8")

    pages = load_document(source, "text/plain")

    assert [page.heading for page in pages] == [None] * len(pages)
    assert all(page.text.strip() for page in pages)


def test_a_hash_line_in_plain_text_is_not_a_heading(tmp_path: Path) -> None:
    source = tmp_path / "plain.txt"
    source.write_text("# not a heading\n\n" + PARAGRAPH, encoding="utf-8")

    pages = load_document(source, "text/plain")

    assert [page.heading for page in pages] == [None]
    assert "# not a heading" in pages[0].text


# --------------------------------------------------------------------------- #
# audit regressions: MIME, duplicates, size cap, titles (F15-F18)
# --------------------------------------------------------------------------- #
def test_client_mime_is_normalised_from_the_suffix(tmp_path: Path) -> None:
    """A browser's ``content_type`` is a hint, not the truth (F15)."""
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)

    markdown = ingestor.ingest_bytes(
        b"# Notes\n\n" + PARAGRAPH.encode(), "notes.md", "text/plain"
    )
    plain = ingestor.ingest_bytes((PARAGRAPH * 2).encode(), "notes.txt", "application/pdf")

    assert markdown["mime"] == "text/markdown"
    assert plain["mime"] == "text/plain"


def test_a_client_mime_that_agrees_with_the_suffix_is_kept(tmp_path: Path) -> None:
    """The client value survives when it is a known alias for the suffix."""
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)

    document = ingestor.ingest_bytes(
        b"# Notes\n\n" + PARAGRAPH.encode(), "notes.md", "text/x-markdown; charset=utf-8"
    )

    assert document["mime"] == "text/x-markdown; charset=utf-8"


def test_a_duplicate_upload_reports_the_callers_own_filename(tmp_path: Path) -> None:
    """The second uploader must not be shown the first uploader's name (F16)."""
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    payload = b"# Notes\n\n" + PARAGRAPH.encode()

    first = ingestor.ingest_bytes(payload, "notes.md", "text/markdown")
    second = ingestor.ingest_bytes(payload, "notes-copy.md", "text/plain")

    assert second["id"] == first["id"]
    assert second["filename"] == "notes-copy.md"
    assert second["mime"] == "text/markdown"
    assert second["duplicate"] is True
    assert first["duplicate"] is False
    assert len(store.list_documents()) == 1


def test_ingest_file_enforces_the_upload_size_cap(tmp_path: Path) -> None:
    """The sample/CLI path used to bypass ``max_upload_mb`` entirely (F17)."""
    settings = make_settings(tmp_path)  # max_upload_mb=1
    ingestor, store = make_ingestor(settings)
    oversized = tmp_path / "huge.txt"
    oversized.write_bytes(b"word " * (settings.max_upload_bytes // 5 + 1_000))

    with pytest.raises(IngestionError) as excinfo:
        ingestor.ingest_file(oversized)

    assert "too large" in str(excinfo.value)
    assert store.list_documents() == []


def test_a_long_title_is_cut_on_a_word_boundary(tmp_path: Path) -> None:
    """``[:_MAX_LABEL]`` used to leave titles ending ``'…icexpialidoc'`` (F18)."""
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    words = [f"segment{index:03d}" for index in range(40)]
    line = " ".join(words)
    source = tmp_path / "long.txt"
    source.write_text(f"{line}\n\n{PARAGRAPH}", encoding="utf-8")

    title = ingestor.ingest_file(source)["title"]

    assert len(title) <= 200
    assert title.endswith("\u2026")
    kept = title[:-1].rstrip()
    assert kept
    assert line.startswith(kept)  # nothing was invented to fill the gap
    assert kept.split() == words[: len(kept.split())]  # every word is whole


# --------------------------------------------------------------------------- #
# audit regressions: encoding, client errors, orphaned uploads (fuzz F7-F9)
# --------------------------------------------------------------------------- #
def test_a_utf16_file_is_decoded_instead_of_indexed_as_mojibake(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    text = "The quarterly revenue was 42 crore.\n\n" + PARAGRAPH
    source = tmp_path / "utf16.txt"
    source.write_bytes(text.encode("utf-16"))

    document = ingestor.ingest_file(source)

    assert document["title"] == "The quarterly revenue was 42 crore."
    assert "\ufffd" not in document["title"]
    assert all("\x00" not in chunk["text"] for chunk in store.all_chunks())


def test_a_binary_upload_is_rejected_and_leaves_nothing_behind(tmp_path: Path) -> None:
    """Random bytes used to become hundreds of searchable garbage chunks."""
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)

    with pytest.raises(IngestionError) as excinfo:
        ingestor.ingest_bytes(random.Random(5).randbytes(50_000), "scan.txt", "text/plain")

    assert "not readable as text" in str(excinfo.value)
    assert store.list_documents() == []
    assert _stored_files(settings) == []


def _docx_without_document_xml(source: Path, target: Path) -> Path:
    """A structurally valid .docx with ``word/document.xml`` removed."""
    import zipfile

    import docx

    document = docx.Document()
    document.add_paragraph(PARAGRAPH)
    document.save(str(source))
    with zipfile.ZipFile(source) as archive:
        members = [(info, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(target, "w") as archive:
        for info, payload in members:
            if info.filename != "word/document.xml":
                archive.writestr(info.filename, payload)
    return target


def test_client_parse_errors_log_one_warning_and_no_traceback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A flood of broken uploads must not be able to fill the log disk (fuzz F7)."""
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    good_pdf = write_pdf(tmp_path / "good.pdf", PARAGRAPH[:200]).read_bytes()
    broken = [
        ("truncated.pdf", good_pdf[: len(good_pdf) // 2]),
        ("nodoc.docx", _docx_without_document_xml(
            tmp_path / "full.docx", tmp_path / "nodoc.docx"
        ).read_bytes()),
        ("random.pdf", random.Random(9).randbytes(5_000)),
    ]

    with caplog.at_level(logging.WARNING, logger="app.services.ingest"):
        for name, payload in broken:
            with pytest.raises(IngestionError):
                ingestor.ingest_bytes(payload, name, None)

    records = [record for record in caplog.records if record.name == "app.services.ingest"]
    assert len(records) == len(broken)
    assert {record.levelno for record in records} == {logging.WARNING}
    assert all(record.exc_info is None for record in records)
    assert all("Traceback" not in (record.exc_text or "") for record in records)
    assert store.list_documents() == []


def test_a_read_only_upload_dir_logs_a_warning_not_a_traceback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    upload_dir = Path(settings.upload_dir)
    upload_dir.chmod(0o500)
    try:
        with (
            caplog.at_level(logging.WARNING, logger="app.services.ingest"),
            pytest.raises(IngestionError) as excinfo,
        ):
            ingestor.ingest_bytes(PARAGRAPH.encode(), "notes.txt", "text/plain")
    finally:
        upload_dir.chmod(0o700)

    assert "could not be stored" in str(excinfo.value)
    records = [record for record in caplog.records if record.name == "app.services.ingest"]
    assert records
    assert all(record.exc_info is None for record in records)
    assert all(record.levelno == logging.WARNING for record in records)


def test_the_startup_sweep_removes_an_upload_no_document_refers_to(tmp_path: Path) -> None:
    """A crash between write and insert used to leak the blob forever (fuzz F8)."""
    settings = make_settings(tmp_path)
    ingestor, store = make_ingestor(settings)
    ingestor.ingest_bytes((PARAGRAPH * 2).encode(), "kept.txt", "text/plain")
    upload_dir = Path(settings.upload_dir)

    orphan = upload_dir / "crashed-mid-ingest.txt"
    orphan.write_bytes(b"no document row will ever point at me")
    in_flight = upload_dir / "still-being-ingested.txt"
    in_flight.write_bytes(b"written a moment ago")
    long_ago = time.time() - 3600
    os.utime(orphan, (long_ago, long_ago))

    removed = ingestor.sweep_orphaned_uploads(now=time.time())

    assert removed == 1
    assert not orphan.exists()
    assert in_flight.exists()  # too young to judge: it may belong to a live ingest
    assert len(_stored_files(settings)) == 2  # the referenced upload + the fresh one
    assert len(store.list_documents()) == 1


def test_the_startup_sweep_never_deletes_when_it_cannot_read_the_database(
    tmp_path: Path,
) -> None:
    """If the list of live uploads is unknown, every file looks orphaned: skip."""
    settings = make_settings(tmp_path)
    _ingestor, store = make_ingestor(settings)
    upload_dir = Path(settings.upload_dir)
    orphan = upload_dir / "unknown.txt"
    orphan.write_bytes(b"unknown provenance")
    long_ago = time.time() - 3600
    os.utime(orphan, (long_ago, long_ago))

    blind = Ingestor(
        store=store,
        embedder=get_embedder(settings),
        settings=replace(settings, db_path=tmp_path / "gone.sqlite3"),
    )

    assert blind.sweep_orphaned_uploads() == 0
    assert orphan.exists()


def test_the_startup_sweep_tolerates_a_missing_upload_dir(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingestor, _store = make_ingestor(settings)
    for entry in Path(settings.upload_dir).iterdir():
        entry.unlink()
    Path(settings.upload_dir).rmdir()

    assert ingestor.sweep_orphaned_uploads() == 0
