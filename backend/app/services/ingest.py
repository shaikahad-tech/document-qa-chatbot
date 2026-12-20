"""Document ingestion: file bytes -> pages -> chunks -> vectors -> SQLite.

Policy lives here (extension allowlist, size cap, duplicate detection, embedding
batching); mechanics live in :mod:`app.rag`.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from ..rag.chunker import chunk_pages
from ..rag.loaders import SUPPORTED_EXTENSIONS, UnsupportedDocument, load_document
from ..rag.types import Page

logger = logging.getLogger(__name__)

__all__ = ["IngestionError", "Ingestor", "supported_extensions"]

_MIME_BY_SUFFIX = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

#: Longest title/description we derive from a document.
_MAX_LABEL = 200
_MAX_DESCRIPTION = 160


class IngestionError(ValueError):
    """Raised when a document cannot be ingested. Message is client-safe."""


def supported_extensions() -> frozenset[str]:
    """Extensions the loader layer accepts (lower-case, dot prefixed)."""
    return frozenset(ext.lower() for ext in SUPPORTED_EXTENSIONS)


def _guess_mime(filename: str, mime: str | None) -> str:
    if mime:
        return mime
    suffix = Path(filename).suffix.lower()
    if suffix in _MIME_BY_SUFFIX:
        return _MIME_BY_SUFFIX[suffix]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _first_line(pages: list[Page]) -> str | None:
    for page in pages:
        for line in page.text.splitlines():
            candidate = line.strip().lstrip("#").strip()
            if candidate:
                return candidate
    return None


def derive_title(filename: str, pages: list[Page]) -> str:
    """Human title: first heading, else first non-empty line, else the stem."""
    for page in pages:
        if page.heading and page.heading.strip():
            return page.heading.strip()[:_MAX_LABEL]
    first_line = _first_line(pages)
    if first_line:
        return first_line[:_MAX_LABEL]
    stem = Path(filename).stem
    pretty = stem.replace("_", " ").replace("-", " ").strip()
    return (pretty.title() or stem or filename)[:_MAX_LABEL]


def describe(pages: list[Page]) -> str:
    """One-line summary used by ``GET /api/samples``."""
    for page in pages:
        text = " ".join(page.text.split())
        if text:
            if len(text) > _MAX_DESCRIPTION:
                return text[: _MAX_DESCRIPTION - 3].rstrip() + "..."
            return text
    return ""


class Ingestor:
    """Turns files, raw bytes and bundled samples into indexed documents."""

    def __init__(self, store: Any, embedder: Any, settings: Any) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings
        #: Sample previews are derived once per (path, mtime); parsing the
        #: bundled book on every GET /api/samples would be wasteful.
        self._sample_cache: dict[tuple[str, int], tuple[str, str]] = {}

    # -- public API -------------------------------------------------------- #
    def ingest_file(
        self,
        path: Path,
        filename: str | None = None,
        mime: str | None = None,
        source: str = "upload",
        title: str | None = None,
    ) -> dict[str, Any]:
        """Ingest an existing file and return the stored document row."""
        path = Path(path)
        if not path.is_file():
            raise IngestionError("The file could not be found on the server.")
        name = Path(filename or path.name).name
        self._check_extension(name)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise IngestionError("The file could not be read.") from exc
        if not data:
            raise IngestionError("The file is empty.")
        return self._ingest(
            data=data, path=path, filename=name, mime=_guess_mime(name, mime),
            source=source, title=title,
        )

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        mime: str | None = None,
        source: str = "upload",
    ) -> dict[str, Any]:
        """Persist raw upload bytes under ``settings.upload_dir`` and ingest them."""
        name = Path(filename or "").name
        if not name:
            raise IngestionError("A filename is required.")
        self._check_extension(name)
        if not data:
            raise IngestionError("The uploaded file is empty.")
        self._check_size(len(data))

        upload_dir = Path(self.settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
        try:
            target.write_bytes(data)
        except OSError as exc:
            logger.exception("failed to persist upload %s", name)
            raise IngestionError("The file could not be stored on the server.") from exc

        return self._ingest(
            data=data, path=target, filename=name, mime=_guess_mime(name, mime),
            source=source, title=None,
        )

    def list_samples(self) -> list[dict[str, Any]]:
        """Bundled samples as ``{name, title, description, ingested}``."""
        directory = Path(self.settings.samples_dir)
        if not directory.is_dir():
            return []
        allowed = supported_extensions()
        ingested = self._ingested_names()
        samples: list[dict[str, Any]] = []
        for entry in sorted(directory.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in allowed:
                continue
            title, description = self._preview(entry)
            samples.append(
                {
                    "name": entry.stem,
                    "title": title,
                    "description": description,
                    "ingested": entry.name in ingested,
                }
            )
        return samples

    def ingest_sample(self, name: str) -> dict[str, Any]:
        """Ingest a bundled sample by stem (e.g. ``"relativity"``)."""
        requested = (name or "").strip()
        if not requested or requested.startswith(".") or "/" in requested or "\\" in requested:
            raise IngestionError("A valid sample name is required.")

        directory = Path(self.settings.samples_dir)
        allowed = supported_extensions()
        match = next(
            (
                entry
                for entry in sorted(directory.iterdir())
                if entry.is_file()
                and entry.suffix.lower() in allowed
                and requested in (entry.stem, entry.name)
            ),
            None,
        ) if directory.is_dir() else None
        if match is None:
            raise IngestionError(f"Unknown sample '{requested}'.")

        return self.ingest_file(
            match,
            filename=match.name,
            mime=_guess_mime(match.name, None),
            source="sample",
            title=self._preview(match)[0],
        )

    # -- internals -------------------------------------------------------- #
    def _ingest(
        self,
        *,
        data: bytes,
        path: Path,
        filename: str,
        mime: str,
        source: str,
        title: str | None,
    ) -> dict[str, Any]:
        sha256 = hashlib.sha256(data).hexdigest()
        existing = self.store.get_document_by_sha256(sha256)
        if existing is not None:
            logger.info("duplicate upload for %s (sha256=%s)", filename, sha256[:12])
            return existing

        pages = self._load_pages(path, mime, filename)
        try:
            chunks = chunk_pages(
                pages,
                size_words=int(self.settings.chunk_size_words),
                overlap_words=int(self.settings.chunk_overlap_words),
            )
        except Exception as exc:
            logger.exception("failed to chunk %s", filename)
            raise IngestionError("The document could not be split into chunks.") from exc
        if not chunks:
            raise IngestionError(
                "The document contains no extractable text, so there is nothing to index. "
                "If it is a scanned PDF, run OCR first."
            )

        vectors = self._embed([chunk.text for chunk in chunks])
        document_title = (title or "").strip() or derive_title(filename, pages)
        meta = {
            "filename": filename,
            "title": document_title,
            "mime": mime,
            "size_bytes": len(data),
            "pages": len(pages),
            "chunk_count": len(chunks),
            "source": source,
            "status": "ready",
            "sha256": sha256,
        }
        document_id = self.store.add_document(meta, chunks, vectors)
        logger.info(
            "ingested %s (%s pages, %s chunks, source=%s)",
            filename, len(pages), len(chunks), source,
        )
        return self.store.get_document(document_id) or {"id": document_id, **meta}

    def _load_pages(self, path: Path, mime: str, filename: str) -> list[Page]:
        try:
            return load_document(path, mime)
        except UnsupportedDocument as exc:
            raise IngestionError(str(exc) or "Unsupported document type.") from exc
        except Exception as exc:
            logger.exception("failed to load %s", filename)
            raise IngestionError("The document could not be parsed.") from exc

    def _embed(self, texts: list[str]) -> list[list[float]]:
        batch_size = max(1, int(self.settings.embed_batch_size))
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            window = texts[start : start + batch_size]
            try:
                embedded = list(self.embedder.embed_documents(window))
            except Exception as exc:
                logger.exception("embedding batch %s-%s failed", start, start + len(window))
                raise IngestionError(
                    "The document could not be indexed: the embedding service failed."
                ) from exc
            if len(embedded) != len(window):
                raise IngestionError(
                    "The document could not be indexed: the embedding service returned "
                    "an unexpected number of vectors."
                )
            vectors.extend(embedded)
        return vectors

    def _check_extension(self, filename: str) -> None:
        suffix = Path(filename).suffix.lower()
        allowed = supported_extensions()
        if suffix not in allowed:
            raise IngestionError(
                f"Unsupported file type {suffix or '(no extension)'}. "
                f"Supported types: {', '.join(sorted(allowed))}."
            )

    def _check_size(self, size: int) -> None:
        if size > self.settings.max_upload_bytes:
            raise IngestionError(
                f"The file is too large ({size} bytes). "
                f"The limit is {self.settings.max_upload_mb} MB."
            )

    def _ingested_names(self) -> set[str]:
        return {
            str(document.get("filename"))
            for document in self.store.list_documents()
            if document.get("source") == "sample" and document.get("filename")
        }

    def _preview(self, path: Path) -> tuple[str, str]:
        """Cached ``(title, description)`` for a bundled sample."""
        try:
            key = (str(path), path.stat().st_mtime_ns)
        except OSError:
            key = (str(path), 0)
        cached = self._sample_cache.get(key)
        if cached is not None:
            return cached
        try:
            pages = load_document(path, _guess_mime(path.name, None))
        except (UnsupportedDocument, OSError, ValueError):
            logger.warning("could not preview sample %s", path, exc_info=True)
            pages = []
        preview = (derive_title(path.name, pages), describe(pages))
        self._sample_cache[key] = preview
        return preview
