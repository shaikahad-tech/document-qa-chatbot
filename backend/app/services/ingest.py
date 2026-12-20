"""Document ingestion: file bytes -> pages -> chunks -> vectors -> SQLite.

Policy lives here (extension allowlist, size cap, duplicate detection, embedding
batching); mechanics live in :mod:`app.rag`. Two rules keep the upload directory
bounded: bytes are hashed *before* anything is written, and every file this
module writes is either recorded on the document row (so a later delete removes
it) or removed again when ingestion fails.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from ..rag.chunker import chunk_pages
from ..rag.loaders import SUPPORTED_EXTENSIONS, UnsupportedDocument, load_document
from ..rag.types import Page

logger = logging.getLogger(__name__)

__all__ = ["IngestionError", "Ingestor", "derive_title", "supported_extensions"]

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

#: How many of the first page's lines are considered when guessing a title.
_TITLE_LINES = 5
#: Only these first lines may supply a "Title: Subtitle" title.
_TITLE_COLON_LINES = 3
#: A line shorter than this is front matter ("cover", "1", "iii"), not a title.
_MIN_TITLE_CHARS = 8
#: Scan artefacts that are never a title, whatever their length.
_TITLE_ARTEFACT_RE = re.compile(
    r"^(cover|contents|table of contents|title page|index|colophon)$", re.IGNORECASE
)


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


def _title_candidates(pages: list[Page]) -> list[str]:
    """Plausible title lines from the first page, front matter removed."""
    if not pages:
        return []
    lines = [
        line.strip().lstrip("#").strip()
        for line in pages[0].text.splitlines()
    ]
    candidates = [
        line
        for line in lines
        if len(line) >= _MIN_TITLE_CHARS and not _TITLE_ARTEFACT_RE.match(line)
    ][:_TITLE_LINES]
    # "Title: Subtitle" is a strong signal, but only right at the top: further
    # down, a colon means a sentence ("The theory has two parts: ..."), so a
    # candidate that reads like prose is not a title.
    for candidate in candidates[:_TITLE_COLON_LINES]:
        if ":" in candidate and ". " not in candidate:
            return [candidate]
    return candidates


def derive_title(filename: str, pages: list[Page]) -> str:
    """Human title: heading, else the first real line, else the file stem.

    A heading wins because the loaders attach the document's H1 (or, failing
    that, its first section heading) to the first page. Otherwise the first
    line that is not front matter wins: books and reports start with "cover",
    "contents" or a page number, and the title is the next line down.
    """
    for page in pages:
        if page.heading and page.heading.strip():
            return page.heading.strip()[:_MAX_LABEL]
    candidates = _title_candidates(pages)
    if candidates:
        return candidates[0][:_MAX_LABEL]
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
        #: The store owns deletion of upload blobs, so it has to know which
        #: directory they are allowed to live in.
        self.store.upload_dir = Path(settings.upload_dir)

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
        document, _created = self._ingest(
            data=data, path=path, filename=name, mime=_guess_mime(name, mime),
            source=source, title=title,
        )
        return document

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

        sha256 = hashlib.sha256(data).hexdigest()
        existing = self.store.get_document_by_sha256(sha256)
        if existing is not None:
            # Nothing is written: a duplicate upload leaves no bytes behind.
            logger.info("duplicate upload for %s (sha256=%s)", name, sha256[:12])
            return existing

        upload_dir = Path(self.settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
        try:
            target.write_bytes(data)
        except OSError as exc:
            logger.exception("failed to persist upload %s", name)
            raise IngestionError("The file could not be stored on the server.") from exc

        try:
            document, created = self._ingest(
                data=data, path=target, filename=name, mime=_guess_mime(name, mime),
                source=source, title=None, stored_path=target,
            )
        except BaseException:
            # Parse, chunk, embed or insert failed: the bytes on disk are an
            # orphan now, and nothing else will ever reference them.
            self._discard(target)
            raise
        if not created:
            # Lost the race against a concurrent upload of the same bytes; the
            # winner's row (and its file) are the ones that survive.
            self._discard(target)
        return document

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
        stored_path: Path | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Store ``data``; returns ``(document row, created)``.

        ``created`` is ``False`` when the bytes were already indexed (either by
        an earlier upload or by a concurrent one), in which case the existing
        row is returned and nothing was written.
        """
        sha256 = hashlib.sha256(data).hexdigest()
        existing = self.store.get_document_by_sha256(sha256)
        if existing is not None:
            logger.info("duplicate upload for %s (sha256=%s)", filename, sha256[:12])
            return existing, False

        pages = self._load_pages(path, mime, filename)
        extracted = sum(len(page.text or "") for page in pages)
        if extracted > self.settings.max_extracted_chars:
            # A 10 MB text file is ~60x its bytes once chunked and embedded;
            # an unbounded document is a memory-exhaustion vector.
            raise IngestionError(
                f"The document is too large to index ({extracted:,} characters extracted; "
                f"the limit is {self.settings.max_extracted_chars:,}). Split it first."
            )
        try:
            chunks = chunk_pages(
                pages,
                size_words=int(self.settings.chunk_size_words),
                overlap_words=int(self.settings.chunk_overlap_words),
            )
        except Exception as exc:
            logger.exception("failed to chunk %s", filename)
            raise IngestionError("The document could not be split into chunks.") from exc
        if len(chunks) > self.settings.max_chunks_per_document:
            raise IngestionError(
                f"The document produces too many chunks ({len(chunks):,}; the limit is "
                f"{self.settings.max_chunks_per_document:,}). Split it first."
            )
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
            "stored_path": str(stored_path) if stored_path is not None else None,
        }
        try:
            document_id = self.store.add_document(meta, chunks, vectors)
        except sqlite3.IntegrityError:
            # Another thread inserted the same sha256 between our lookup and our
            # insert: the partial unique index caught it, so this upload is a
            # duplicate and the winner's row is the answer.
            existing = self.store.get_document_by_sha256(sha256)
            if existing is None:  # pragma: no cover - the index says it exists
                raise
            logger.info("concurrent duplicate upload for %s (sha256=%s)", filename, sha256[:12])
            return existing, False
        logger.info(
            "ingested %s (%s pages, %s chunks, source=%s)",
            filename, len(pages), len(chunks), source,
        )
        return self.store.get_document(document_id) or {"id": document_id, **meta}, True

    def _stored_path(self, path: Path) -> Path | None:
        """``path`` if it is a file this module wrote into ``upload_dir``, else None."""
        try:
            root = Path(self.settings.upload_dir).resolve()
            resolved = path.resolve()
        except OSError:  # pragma: no cover - defensive
            return None
        return resolved if resolved.is_relative_to(root) else None

    def _discard(self, path: Path) -> None:
        """Remove a file this module wrote, and only such a file."""
        if self._stored_path(path) is None:
            return
        try:
            path.unlink()
        except FileNotFoundError:  # pragma: no cover - already gone
            pass
        except OSError:  # pragma: no cover - best effort
            logger.warning("could not remove failed upload %s", path, exc_info=True)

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
