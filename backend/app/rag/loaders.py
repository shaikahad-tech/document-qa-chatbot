"""Document loaders: turn a file on disk into a list of :class:`Page` objects.

Every supported format is normalised into ``Page`` objects so that the
chunker never has to know what it is reading. The mapping is:

* PDF  -> one ``Page`` per PDF page (``number`` is 1-based).
* DOCX -> one ``Page`` per heading-delimited section (``heading`` filled).
* HTML -> one ``Page`` per ``<h1>``/``<h2>`` section, chrome stripped.
* TXT/MD -> ~page-sized blocks split on blank lines; markdown ``#`` headings
  become ``Page.heading`` (the current section), and the document's ``#`` title
  is attached to the first page so it survives to title derivation. Plain text
  has no headings, so its pages keep ``heading=None``.

Loaders never raise for recoverable problems (a page with no extractable
text yields an empty page, which the chunker skips); they raise
:class:`UnsupportedDocument` for a format we cannot read at all.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from .types import Page

logger = logging.getLogger(__name__)

__all__ = ["SUPPORTED_EXTENSIONS", "UnsupportedDocument", "load_document"]

SUPPORTED_EXTENSIONS: set[str] = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".docx",
}

#: Rough character budget for one synthetic page of plain text / markdown.
TEXT_PAGE_CHARS = 1800

_MIME_TO_EXTENSION: dict[str, str] = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
}

_BLANK_LINE_RE = re.compile(r"\n\s*\n")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class UnsupportedDocument(ValueError):
    """Raised when a file's format cannot be read by any loader."""


#: A .docx is a zip; the upload cap only sees compressed bytes. A 85 KB file
#: expanding to 20 MB pinned a worker for 50 s, so the archive is inspected
#: before python-docx touches it.
MAX_DOCX_EXPANDED_BYTES = 50 * 1024 * 1024
MAX_DOCX_RATIO = 100


def _check_docx_archive(path: Path) -> None:
    """Reject a .docx whose archive expands far beyond its size on disk."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            sizes = archive.infolist()
    except (zipfile.BadZipFile, OSError) as exc:
        raise UnsupportedDocument("The .docx file is not a valid archive.") from exc
    total = sum(info.file_size for info in sizes)
    compressed = max(1, sum(info.compress_size for info in sizes))
    if total > MAX_DOCX_EXPANDED_BYTES or total / compressed > MAX_DOCX_RATIO:
        raise UnsupportedDocument(
            "The .docx file expands to "
            f"{total / (1024 * 1024):.1f} MB from {compressed / 1024:.0f} KB, which is "
            "not a document this service will parse."
        )


def load_document(path: Path, mime: str | None = None) -> list[Page]:
    """Load ``path`` and return its pages in reading order.

    ``mime`` is only a hint used when the file suffix is missing or unknown;
    the suffix always wins because it is the more reliable signal.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"document not found: {file_path}")
    if file_path.is_dir():
        raise UnsupportedDocument(f"expected a file, got a directory: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        suffix = _extension_from_mime(mime)
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocument(
            f"unsupported document type {suffix or '(none)'!r}"
            f" (mime={mime!r}); supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        pages = _load_pdf(file_path)
    elif suffix == ".docx":
        _check_docx_archive(file_path)
        pages = _load_docx(file_path)
    elif suffix in {".html", ".htm"}:
        pages = _load_html(file_path)
    else:
        pages = _load_text(file_path, markdown=suffix in {".md", ".markdown"})

    pages = _finalise(pages)
    if not pages:
        logger.warning("no extractable text in %s", file_path.name)
    return pages


def _extension_from_mime(mime: str | None) -> str:
    if not mime:
        return ""
    key = mime.split(";", 1)[0].strip().lower()
    return _MIME_TO_EXTENSION.get(key, "")


# --------------------------------------------------------------------------- #
# per-format loaders
# --------------------------------------------------------------------------- #
def _load_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader  # imported lazily: keeps module import cheap

    reader = PdfReader(str(path))
    if getattr(reader, "is_encrypted", False):
        try:  # many "encrypted" PDFs are readable with an empty password
            reader.decrypt("")
        except Exception as exc:
            logger.warning("could not decrypt %s: %s", path.name, exc)

    pages: list[Page] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:
            logger.warning("page %d of %s failed to extract: %s", index, path.name, exc)
            raw = ""
        pages.append(Page(text=_clean_text(raw), number=index, heading=None))
    return pages


def _load_docx(path: Path) -> list[Page]:
    import docx  # python-docx

    document = docx.Document(str(path))
    pages: list[Page] = []
    buffer: list[str] = []
    heading: str | None = None

    for paragraph in document.paragraphs:
        text = (paragraph.text or "").strip()
        if not text:
            continue
        style_name = ""
        style = getattr(paragraph, "style", None)
        if style is not None and getattr(style, "name", None):
            style_name = str(style.name).lower()
        is_heading = style_name.startswith("heading") or style_name == "title"
        if is_heading:
            if buffer:
                pages.append(
                    Page(
                        text=_clean_text("\n\n".join(buffer)),
                        number=len(pages) + 1,
                        heading=heading,
                    )
                )
                buffer = []
            heading = text
            continue
        buffer.append(text)

    if buffer:
        pages.append(
            Page(text=_clean_text("\n\n".join(buffer)), number=len(pages) + 1, heading=heading)
        )
    return pages


_HTML_BLOCK_TAGS = ("h1", "h2", "p", "li", "td", "pre", "blockquote", "dd", "figcaption")
_HTML_NOISE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "noscript", "form", "svg")


def _load_html(path: Path) -> list[Page]:
    from bs4 import BeautifulSoup

    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(_HTML_NOISE_TAGS):
        tag.decompose()

    blocks = soup.find_all(list(_HTML_BLOCK_TAGS))
    pages: list[Page] = []
    buffer: list[str] = []
    heading: str | None = None

    if blocks:
        for block in blocks:
            text = _clean_text(block.get_text(" ", strip=True))
            if not text:
                continue
            if block.name in {"h1", "h2"}:
                if buffer:
                    pages.append(
                        Page(
                            text=_clean_text("\n\n".join(buffer)),
                            number=len(pages) + 1,
                            heading=heading,
                        )
                    )
                    buffer = []
                heading = text
                continue
            buffer.append(text)
    else:  # pragma: no cover - defensive: markup without any known block tag
        fallback = _clean_text(soup.get_text("\n", strip=True))
        if fallback:
            buffer.append(fallback)

    if buffer:
        pages.append(
            Page(text=_clean_text("\n\n".join(buffer)), number=len(pages) + 1, heading=heading)
        )
    return pages


def _load_text(path: Path, markdown: bool = False) -> list[Page]:
    """Split plain text (and markdown) into ~page-sized pages.

    For markdown, ``#`` headings are section boundaries: every page carries the
    heading of the section it starts in, so a citation can say where it came
    from. The level-1 heading is the document title, and it is attached to the
    first page (a level-2 heading must never stand in for it). Plain text has no
    heading structure at all, so its pages report ``heading=None``.
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = [block.strip() for block in _BLANK_LINE_RE.split(raw) if block.strip()]

    pages: list[Page] = []
    buffer: list[str] = []
    title: str | None = None
    section: str | None = None
    buffer_chars = 0

    def flush() -> None:
        nonlocal buffer, buffer_chars
        if buffer:
            pages.append(
                Page(
                    text=_clean_text("\n\n".join(buffer)),
                    number=len(pages) + 1,
                    heading=title if (title and not pages) else section,
                )
            )
            buffer = []
            buffer_chars = 0

    for block in blocks:
        match = _MD_HEADING_RE.match(block.splitlines()[0]) if (markdown and block) else None
        if match and len(block.splitlines()) <= 2:
            flush()
            text = match.group(2).strip()
            section = text
            if len(match.group(1)) == 1 and title is None:
                title = text
            continue
        buffer.append(block)
        buffer_chars += len(block)
        if buffer_chars >= TEXT_PAGE_CHARS:
            flush()

    flush()
    return pages


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _clean_text(text: str) -> str:
    """Normalise whitespace without destroying paragraph structure."""
    if not text:
        return ""
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    normalised = _WHITESPACE_RE.sub(" ", normalised)
    normalised = _MULTI_NEWLINE_RE.sub("\n\n", normalised)
    lines = [line.strip() for line in normalised.split("\n")]
    return "\n".join(lines).strip()


def _finalise(pages: list[Page]) -> list[Page]:
    """Drop empty pages, renumber, and guarantee ``number`` is 1-based."""
    result: list[Page] = []
    for page in pages:
        text = _clean_text(page.text)
        if not text:
            continue
        result.append(
            Page(text=text, number=len(result) + 1, heading=_clean_heading(page.heading))
        )
    return result


def _clean_heading(heading: Any) -> str | None:
    if not heading:
        return None
    text = _clean_text(str(heading))
    return text or None
