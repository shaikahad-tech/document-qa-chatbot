"""HTTP-level tests for the document endpoints (upload, list, delete, samples).

The app is built through ``create_app(settings=...)`` with ``offline_mode=True``
and every path under ``tmp_path``, so the whole stack runs without network
access or an API key.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

from fastapi.testclient import TestClient

# Make ``backend/`` importable without relying on a conftest.py.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.main import create_app

PARAGRAPH = (
    "Relativity is a theory of space and time published by Albert Einstein. "
    "It states that the laws of physics are the same for all observers who are "
    "not accelerating, and that the speed of light in a vacuum is constant. "
    "General relativity describes gravity as the curvature of spacetime. "
)


# --------------------------------------------------------------------------- #
# helpers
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
        embed_batch_size=4,
    )
    defaults.update(overrides)
    settings = Settings(**defaults)
    settings.ensure_dirs()
    return settings


@contextlib.contextmanager
def client_for(tmp_path: Path, **overrides):
    settings = make_settings(tmp_path, **overrides)
    app = create_app(settings=settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, settings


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


def upload(client: TestClient, filename: str, payload: bytes, content_type: str):
    return client.post(
        "/api/documents",
        files={"file": (filename, payload, content_type)},
    )


# --------------------------------------------------------------------------- #
# upload
# --------------------------------------------------------------------------- #
def test_upload_txt_returns_201_and_document_meta(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = upload(client, "relativity.txt", PARAGRAPH.encode(), "text/plain")

        assert response.status_code == 201, response.text
        body = response.json()
        assert body["id"]
        assert body["filename"] == "relativity.txt"
        assert body["title"]
        assert body["mime"].startswith("text/plain")
        assert body["size_bytes"] == len(PARAGRAPH.encode())
        assert body["chunk_count"] >= 1
        assert body["pages"] >= 1
        assert body["status"] == "ready"
        assert body["source"] == "upload"
        assert "created_at" in body


def test_upload_markdown(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        payload = ("# Special Relativity\n\n" + PARAGRAPH).encode()
        response = upload(client, "notes.md", payload, "text/markdown")

        assert response.status_code == 201, response.text
        assert response.json()["chunk_count"] >= 1


def test_upload_pdf(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        pdf = write_pdf(tmp_path / "tiny.pdf", PARAGRAPH[:300])

        response = upload(client, "tiny.pdf", pdf.read_bytes(), "application/pdf")

        assert response.status_code == 201, response.text
        body = response.json()
        assert body["mime"] == "application/pdf"
        assert body["pages"] == 1
        assert body["chunk_count"] >= 1


def test_upload_rejects_unsupported_extension(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = upload(client, "archive.zip", b"PK\x03\x04payload", "application/zip")

        assert response.status_code == 415
        body = response.json()
        assert body["code"] == "unsupported_media_type"
        assert ".zip" in body["detail"]
        assert "Traceback" not in response.text
        assert client.get("/api/documents").json()["documents"] == []


def test_upload_rejects_oversized_file(tmp_path: Path) -> None:
    with client_for(tmp_path, max_upload_mb=1) as (client, settings):
        oversized = b"a" * (settings.max_upload_bytes + 16)

        response = upload(client, "big.txt", oversized, "text/plain")

        assert response.status_code == 413
        assert response.json()["code"] == "payload_too_large"
        assert client.get("/api/documents").json()["documents"] == []


def test_upload_rejects_empty_file(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = upload(client, "empty.txt", b"", "text/plain")

        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()


def test_upload_rejects_file_without_text(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = upload(client, "blank.txt", b"   \n\n \t \n", "text/plain")

        assert response.status_code == 400
        assert "Traceback" not in response.text


def test_duplicate_upload_returns_the_same_document(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        payload = PARAGRAPH.encode()
        first = upload(client, "relativity.txt", payload, "text/plain")
        second = upload(client, "relativity.txt", payload, "text/plain")

        assert first.status_code == 201
        assert second.status_code == 201
        assert first.json()["id"] == second.json()["id"]

        listing = client.get("/api/documents").json()
        assert len(listing["documents"]) == 1


def test_upload_strips_client_path_components(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = upload(client, "../../etc/passwd.txt", PARAGRAPH.encode(), "text/plain")

        assert response.status_code == 201, response.text
        assert response.json()["filename"] == "passwd.txt"


# --------------------------------------------------------------------------- #
# list / delete
# --------------------------------------------------------------------------- #
def test_list_documents_empty(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.get("/api/documents")

        assert response.status_code == 200
        assert response.json() == {"documents": [], "total_chunks": 0}


def test_list_documents_reports_total_chunks(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        first = upload(client, "one.txt", PARAGRAPH.encode(), "text/plain").json()
        second = upload(client, "two.txt", (PARAGRAPH + " More.").encode(), "text/plain").json()

        listing = client.get("/api/documents").json()

        assert len(listing["documents"]) == 2
        assert listing["total_chunks"] == first["chunk_count"] + second["chunk_count"]
        ids = {document["id"] for document in listing["documents"]}
        assert ids == {first["id"], second["id"]}


def test_delete_document(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        document = upload(client, "one.txt", PARAGRAPH.encode(), "text/plain").json()

        response = client.delete(f"/api/documents/{document['id']}")

        assert response.status_code == 200
        assert response.json() == {"deleted": True}
        assert client.get("/api/documents").json()["documents"] == []
        assert client.get("/api/health").json()["chunks"] == 0


def test_delete_unknown_document_is_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.delete("/api/documents/does-not-exist")

        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


def test_reupload_after_delete_creates_a_new_document(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        payload = PARAGRAPH.encode()
        first = upload(client, "one.txt", payload, "text/plain").json()
        client.delete(f"/api/documents/{first['id']}")

        second = upload(client, "one.txt", payload, "text/plain").json()

        assert second["id"] != first["id"]
        assert len(client.get("/api/documents").json()["documents"]) == 1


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


def test_list_samples(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, settings):
        _write_samples(settings)

        response = client.get("/api/samples")

        assert response.status_code == 200
        samples = response.json()["samples"]
        assert {sample["name"] for sample in samples} == {"relativity", "product_handbook"}
        for sample in samples:
            assert set(sample) == {"name", "title", "description", "ingested"}
            assert sample["ingested"] is False


def test_ingest_sample(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, settings):
        _write_samples(settings)

        response = client.post("/api/documents/sample", json={"name": "relativity"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["source"] == "sample"
        assert body["chunk_count"] >= 1

        samples = {s["name"]: s for s in client.get("/api/samples").json()["samples"]}
        assert samples["relativity"]["ingested"] is True


def test_ingest_unknown_sample_is_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, settings):
        _write_samples(settings)

        response = client.post("/api/documents/sample", json={"name": "nope"})

        assert response.status_code == 404
        assert "Traceback" not in response.text


def test_ingest_sample_requires_a_name(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post("/api/documents/sample", json={})

        assert response.status_code == 422
        assert response.json()["code"] == "validation_error"
