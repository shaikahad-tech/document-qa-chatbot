"""Document loaders: turn a file on disk into a list of :class:`Page` objects.

Every supported format is normalised into ``Page`` objects so that the
chunker never has to know what it is reading. The mapping is:

* PDF  -> one ``Page`` per PDF page (``number`` is 1-based).
* DOCX -> one ``Page`` per heading-delimited section (``heading`` filled).
* HTML -> one ``Page`` per ``<h1>``/``<h2>`` section, chrome stripped.
* CSV/XLSX -> one ``Page`` per sheet; each row carries its column headers.
* PPTX -> one ``Page`` per slide (``number`` is the slide number).
* TXT/MD -> ~page-sized blocks split on blank lines; markdown ``#`` headings
  become ``Page.heading`` (the current section), and the document's ``#`` title
  is attached to the first page so it survives to title derivation. Plain text
  has no headings, so its pages keep ``heading=None``.

Loaders never raise for recoverable problems (a page with no extractable
text yields an empty page, which the chunker skips); they raise
:class:`UnsupportedDocument` for a format we cannot read at all, which also
covers a file that is not really text (a BOM-less UTF-16 dump, a binary
renamed to ``.txt``) because indexing that as mojibake is worse than refusing it.
"""

from __future__ import annotations

import codecs
import csv
import io
import logging
import posixpath
import re
import zipfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any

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
    ".csv",
    ".xlsx",
    ".pptx",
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
    "text/csv": ".csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}

_BLANK_LINE_RE = re.compile(r"\n\s*\n")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

#: Zero-width characters that carry no meaning in running text, so they are
#: removed outright. ZWJ/ZWNJ are *not* here: they are load-bearing inside
#: Devanagari and other Indic conjuncts (क्‍ष).
_INVISIBLE_RE = re.compile("[\u200b\u2060\ufeff\u00ad]")
#: A string made only of these is empty for indexing purposes.
_ONLY_INVISIBLE_RE = re.compile(
    r"[\s\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff]*"
)

#: Byte-order marks, longest first: the UTF-32-LE BOM begins with the UTF-16-LE one.
_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
#: Share of a file's characters that may be undecodable before it is called binary.
#: A UTF-8 document with a few stray Latin-1 bytes stays well under this; a UTF-16
#: file read as UTF-8, or random bytes, lands near 50%.
MAX_UNDECODABLE_RATIO = 0.10
#: Too few characters to tell text from noise.
MIN_SNIFF_CHARS = 16


class UnsupportedDocument(ValueError):
    """Raised when a file's format cannot be read by any loader."""


#: Office files are zips; the upload cap only sees compressed bytes. A 85 KB file
#: expanding to 20 MB pinned a worker for 50 s, so the archive is inspected
#: before any parser touches it.
MAX_OFFICE_EXPANDED_BYTES = 50 * 1024 * 1024
MAX_OFFICE_RATIO = 100
#: Every row repeats its column headers and shared strings can be referenced any
#: number of times, so a small sheet can still become gigabytes of text.
MAX_TABLE_CHARS = 8_000_000


def _check_office_archive(path: Path, suffix: str) -> None:
    """Reject an Office file whose archive expands far beyond its size on disk."""
    try:
        with zipfile.ZipFile(path) as archive:
            sizes = archive.infolist()
    except (zipfile.BadZipFile, OSError) as exc:
        raise UnsupportedDocument(
            f"The {suffix} file is not a valid archive: it is damaged or password-protected."
        ) from exc
    total = sum(info.file_size for info in sizes)
    compressed = max(1, sum(info.compress_size for info in sizes))
    if total > MAX_OFFICE_EXPANDED_BYTES or total / compressed > MAX_OFFICE_RATIO:
        raise UnsupportedDocument(
            f"The {suffix} file expands to "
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
    elif suffix in {".docx", ".xlsx", ".pptx"}:
        _check_office_archive(file_path, suffix)
        loaders = {".docx": _load_docx, ".xlsx": _load_xlsx, ".pptx": _load_pptx}
        pages = loaders[suffix](file_path)
    elif suffix == ".csv":
        pages = _load_csv(file_path)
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
        unlocked = True
        try:  # many "encrypted" PDFs are readable with an empty password
            unlocked = bool(reader.decrypt(""))
        except Exception as exc:
            logger.warning("could not decrypt %s: %s", path.name, exc)
        if not unlocked:
            raise UnsupportedDocument(
                "The PDF is password-protected. Save a copy without the password and upload that."
            )

    pages: list[Page] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:
            logger.warning("page %d of %s failed to extract: %s", index, path.name, exc)
            raw = ""
        pages.append(Page(text=_clean_text(raw), number=index, heading=None))
    if not any(page.text for page in pages) and any(map(_has_image, reader.pages)):
        raise UnsupportedDocument(
            "This PDF holds images only (a scan), so there is no text to read. "
            "Run it through OCR (text recognition) and upload the result."
        )
    return pages


def _has_image(page: Any) -> bool:
    """True when a PDF page draws a picture (looked up, never decoded)."""
    try:
        objects = page["/Resources"]["/XObject"].values()
        # A scanner may wrap the picture in a form, so any drawn object counts.
        return any(item.get_object()["/Subtype"] in ("/Image", "/Form") for item in objects)
    except (KeyError, AttributeError, TypeError):
        return False


def _docx_table_rows(table: Any) -> list[str]:
    """Render a Word table as pipe rows, the shape the answerer understands."""
    rows: list[str] = []
    for row in table.rows:
        cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _load_docx(path: Path) -> list[Page]:
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    pages: list[Page] = []
    buffer: list[str] = []
    heading: str | None = None

    def flush() -> None:
        nonlocal buffer, heading
        # A heading with no body is still content: emit it rather than lose it.
        text = "\n\n".join(buffer) if buffer else (heading or "")
        if text.strip():
            pages.append(
                Page(
                    text=_clean_text(text),
                    number=len(pages) + 1,
                    heading=heading,
                )
            )
        buffer = []

    # ``document.paragraphs`` skips table cells entirely, so a table-only DOCX
    # produced "no extractable text". Walk the body in document order instead.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = (paragraph.text or "").strip()
            if not text:
                continue
            style = getattr(paragraph, "style", None)
            style_name = str(getattr(style, "name", "") or "").lower()
            if style_name.startswith("heading") or style_name == "title":
                if buffer or heading:
                    flush()
                heading = text
                continue
            buffer.append(text)
        elif tag == "tbl":
            rows = _docx_table_rows(Table(child, document))
            if rows:
                buffer.extend(rows)

    if buffer or heading:
        flush()
    return pages


# --------------------------------------------------------------------------- #
# tables and slides
# --------------------------------------------------------------------------- #
class _Budget:
    """Characters one file may still produce, shared by all its sheets or slides."""

    def __init__(self) -> None:
        self.left = MAX_TABLE_CHARS

    def spend(self, amount: int) -> None:
        self.left -= amount
        if self.left < 0:
            raise UnsupportedDocument(
                "The file holds too much text to index. Split it into smaller files first."
            )


def _table_page(
    rows: Iterable[Iterable[tuple[int, str]]], number: int, heading: str | None, budget: _Budget
) -> Page:
    """One sheet as text: ``| Name: Asha | City: Pune |`` per row.

    A row is its ``(column number, value)`` pairs, read one at a time so the
    budget stops a row that repeats one huge shared string.

    The first row with two or more values names the columns; anything above it
    is a caption. The pipes keep a row recognisable after the chunker collapses
    newlines (see ``sentences.split_units``).
    """
    lines: list[str] = []
    headers: dict[int, str] = {}
    for row in rows:
        cells: dict[int, str] = {}
        for column, cell in row:
            budget.spend(len(cell) + len(headers.get(column, "")) + 1)
            if text := " ".join(cell.replace("|", "/").split()):
                cells[column] = text
        if not cells:
            continue
        if not headers and len(cells) > 1:
            headers = cells
            continue
        parts = [
            f"{headers[column]}: {text}" if column in headers else text
            for column, text in cells.items()
        ]
        lines.append(f"| {' | '.join(parts)} |" if headers else parts[0])
    if headers and not any(line.startswith("|") for line in lines):
        lines.append(f"| {' | '.join(headers.values())} |")
    return Page(text="\n".join(lines), number=number, heading=heading)


def _load_csv(path: Path) -> list[Page]:
    text = _decode_text(path.read_bytes())
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    # European Excel separates with ";"; max() keeps "," on a tie.
    delimiter = max(",;\t|", key=first_line.count)
    try:
        # newline="": the csv module does its own, and reads old Mac files too.
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        return [_table_page(map(enumerate, reader), 1, None, _Budget())]
    except csv.Error as exc:
        raise UnsupportedDocument(f"The .csv file could not be read: {exc}.") from exc


def _elements(source: IO[bytes], tag: str) -> Iterator[Any]:
    """Each ``tag`` element of an XML part, freed once used; entities stay unexpanded."""
    from lxml import etree  # python-docx's own parser

    for _, element in etree.iterparse(
        source, tag=f"{{*}}{tag}", resolve_entities=False, no_network=True
    ):
        yield element
        element.clear()
        while element.getprevious() is not None:
            del element.getparent()[0]


def _relations(archive: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """``relationship id -> (kind, path in the archive)`` for one part."""
    folder, name = posixpath.split(part)
    try:
        source = archive.open(f"{folder}/_rels/{name}.rels")
    except KeyError:
        return {}
    with source:
        return {
            item.get("Id", ""): (
                item.get("Type", "").rsplit("/", 1)[-1],
                posixpath.normpath(posixpath.join("/", folder, item.get("Target", ""))).lstrip("/"),
            )
            for item in _elements(source, "Relationship")
        }


def _relation_id(element: Any) -> str:
    """The ``r:id`` attribute, whichever OOXML namespace flavour wrote it."""
    return next((value for key, value in element.attrib.items() if key.endswith("}id")), "")


def _run_text(element: Any) -> str:
    """The ``<t>`` text under ``element``, without phonetic guides."""
    return "".join(
        "\n" if node.tag.endswith("}br") else node.text or ""
        for node in element.iter("{*}t", "{*}br")
        if not node.getparent().tag.endswith("}rPh")
    )


#: Quoted text, escapes and [colour] sections say nothing about the number kind.
_FORMAT_NOISE_RE = re.compile(r'"[^"]*"|\\.|\[[^\]]*\]')


def _number_kinds(archive: zipfile.ZipFile) -> list[str]:
    """``date``, ``percent`` or an empty string for each cell style."""
    try:
        source = archive.open("xl/styles.xml")
    except KeyError:
        return []
    kinds = {9: "percent", 10: "percent"} | dict.fromkeys([*range(14, 23), 45, 46, 47], "date")
    styles: list[str] = []
    with source:
        from lxml import etree

        root = etree.parse(source, etree.XMLParser(resolve_entities=False, no_network=True))
        for item in root.iter("{*}numFmt"):
            code = _FORMAT_NOISE_RE.sub("", item.get("formatCode", "")).lower()
            kind = "percent" if "%" in code else "date" if re.search(r"[dmyhs]", code) else ""
            kinds[int(item.get("numFmtId", 0))] = kind
        for item in root.iterfind("{*}cellXfs/{*}xf"):
            styles.append(kinds.get(int(item.get("numFmtId", 0)), ""))
    return styles


def _number_text(raw: str, kind: str, epoch: datetime) -> str:
    """A stored number the way the sheet shows it: a date, a percentage, no float noise."""
    try:
        number = float(raw)
        if kind == "date" and number >= 0:
            moment = epoch + timedelta(seconds=round(number * 86400))
            if number < 1:
                return moment.strftime("%H:%M")
            return moment.strftime("%Y-%m-%d %H:%M" if number % 1 else "%Y-%m-%d")
    except (ValueError, OverflowError):
        return raw
    if kind == "percent":
        return f"{number * 100:.10g}%"
    return f"{number:.15g}" if abs(number) < 1e15 else raw


def _column_index(reference: str, default: int) -> int:
    """``"AB12"`` -> 27; ``default`` when the cell carries no reference."""
    letters = re.match(r"[A-Z]{1,3}", reference)
    if letters is None:
        return default
    index = 0
    for letter in letters.group():
        index = index * 26 + ord(letter) - 64
    return index - 1


def _sheet_rows(
    source: IO[bytes], strings: list[str], kinds: list[str], epoch: datetime
) -> Iterator[Iterator[tuple[int, str]]]:
    def read(row: Any) -> Iterator[tuple[int, str]]:
        for position, cell in enumerate(row.iterfind("{*}c")):
            kind = cell.get("t", "n")
            value = cell.findtext("{*}v") or ""
            if kind == "s":
                shared = int(value or -1)
                value = strings[shared] if 0 <= shared < len(strings) else ""
            elif kind == "inlineStr":
                value = _run_text(cell)
            elif kind == "b":
                value = "yes" if value == "1" else "no"
            elif kind == "e":
                value = ""  # #N/A, #REF!
            elif kind == "n" and value:
                style = int(cell.get("s", 0))
                value = _number_text(value, kinds[style] if style < len(kinds) else "", epoch)
            yield _column_index(cell.get("r", ""), position), value

    return map(read, _elements(source, "row"))


def _load_xlsx(path: Path) -> list[Page]:
    with zipfile.ZipFile(path) as archive:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            with archive.open("xl/sharedStrings.xml") as source:
                strings = [_run_text(item) for item in _elements(source, "si")]
        relations = _relations(archive, "xl/workbook.xml")
        with archive.open("xl/workbook.xml") as source:
            sheets = [(item.get("name"), _relation_id(item)) for item in _elements(source, "sheet")]
        with archive.open("xl/workbook.xml") as source:
            since_1904 = any(
                item.get("date1904") in ("1", "true") for item in _elements(source, "workbookPr")
            )
        epoch = datetime(1904, 1, 1) if since_1904 else datetime(1899, 12, 30)
        kinds = _number_kinds(archive)
        budget = _Budget()
        read: set[str] = set()
        pages: list[Page] = []
        for number, (name, relation) in enumerate(sheets, start=1):
            kind, part = relations.get(relation, ("", ""))
            # A chart sheet has no cells, and only a bomb lists one part twice.
            if kind != "worksheet" or part in read:
                continue
            read.add(part)
            with archive.open(part) as source:
                rows = _sheet_rows(source, strings, kinds, epoch)
                pages.append(_table_page(rows, number, name, budget))
    return pages


def _load_pptx(path: Path) -> list[Page]:
    pages: list[Page] = []
    with zipfile.ZipFile(path) as archive:
        relations = _relations(archive, "ppt/presentation.xml")
        with archive.open("ppt/presentation.xml") as source:
            slides = [relations[_relation_id(item)][1] for item in _elements(source, "sldId")]
        budget = _Budget()
        read: set[str] = set()
        for number, part in enumerate(slides, start=1):
            if part in read:  # only a bomb lists one part twice
                continue
            read.add(part)
            with archive.open(part) as source:
                title, blocks = _slide_text(source, budget)
            for kind, notes in _relations(archive, part).values():
                if kind == "notesSlide" and notes not in read:
                    read.add(notes)
                    with archive.open(notes) as source:
                        blocks.extend(_slide_text(source, budget)[1])
            text = "\n\n".join(blocks) or title
            pages.append(Page(text=text, number=number, heading=title or None))
    return pages


def _slide_text(source: IO[bytes], budget: _Budget) -> tuple[str, list[str]]:
    """``(title, text blocks)`` of a slide, or of the notes under it."""
    title = ""
    blocks: list[str] = []
    for tree in _elements(source, "spTree"):
        for node in tree.iter("{*}sp", "{*}tr"):
            if node.tag.endswith("}tr"):
                cells = [" ".join(_run_text(cell).split()) for cell in node.iterfind("{*}tc")]
                budget.spend(sum(map(len, cells)))
                if any(cells):
                    blocks.append(f"| {' | '.join(cells)} |")
                continue
            placeholder = node.find("{*}nvSpPr/{*}nvPr/{*}ph")
            kind = placeholder.get("type") if placeholder is not None else None
            if kind in ("sldNum", "dt", "ftr", "hdr"):
                continue
            paragraphs = [_run_text(item).strip() for item in node.iterfind("{*}txBody/{*}p")]
            text = "\n".join(filter(None, paragraphs))
            budget.spend(len(text))
            if kind in ("title", "ctrTitle") and text and not title:
                title = " ".join(text.split())
            elif text:
                blocks.append(text)
    return title, blocks


_HTML_BLOCK_TAGS = (
    "h1", "h2", "h3", "h4", "h5", "h6",
    "p", "li", "td", "th", "dt", "dd", "pre", "blockquote", "figcaption",
    "div", "span", "section", "article",
)
_HTML_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_HTML_NOISE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "noscript", "form", "svg")


def _has_block_ancestor(node: Any) -> bool:
    """True when an ancestor is itself a captured block, so text is not doubled."""
    parent = getattr(node, "parent", None)
    while parent is not None:
        if getattr(parent, "name", None) in _HTML_BLOCK_TAGS:
            return True
        parent = getattr(parent, "parent", None)
    return False


#: A 10 MB HTML file of 900,000 nested tags cost 534 MB of RSS and 19 s to
#: parse. Markup is rejected on shape before a parser touches it.
MAX_HTML_TAGS = 200_000


def _load_html(path: Path) -> list[Page]:
    from bs4 import BeautifulSoup

    raw = _decode_text(path.read_bytes())
    if raw.count("<") > MAX_HTML_TAGS:
        raise UnsupportedDocument(
            f"The HTML file contains more than {MAX_HTML_TAGS:,} tags, which is not "
            "a document this service will parse."
        )
    soup = BeautifulSoup(raw, "html.parser")

    # Capture the document title before chrome is stripped: an <h1> often lives
    # inside <header>, which would otherwise take the title with it.
    document_title = ""
    for candidate in soup.find_all(["h1", "title"]):
        text = _clean_text(candidate.get_text(" ", strip=True))
        if text:
            document_title = text
            break

    for tag in soup(_HTML_NOISE_TAGS):
        tag.decompose()

    # Only outermost blocks: a <p> inside a <div> would otherwise be emitted
    # twice, once as the div's text and once as its own.
    blocks = [
        block
        for block in soup.find_all(list(_HTML_BLOCK_TAGS))
        if not _has_block_ancestor(block)
    ]
    pages: list[Page] = []
    buffer: list[str] = []
    heading: str | None = None

    def flush() -> None:
        nonlocal buffer
        if buffer:
            pages.append(
                Page(
                    text=_clean_text("\n\n".join(buffer)),
                    number=len(pages) + 1,
                    heading=heading,
                )
            )
            buffer = []

    for block in blocks:
        text = _clean_text(block.get_text(" ", strip=True))
        if not text:
            continue
        if block.name in _HTML_HEADING_TAGS:
            flush()
            heading = text
            continue
        buffer.append(text)
    flush()
    if heading and pages and pages[-1].heading != heading:
        pages.append(Page(text=heading, number=len(pages) + 1, heading=heading))
    elif heading and not pages:
        pages.append(Page(text=heading, number=1, heading=heading))

    if not pages:  # markup with no known block tag at all
        fallback = _clean_text(soup.get_text("\n", strip=True))
        if fallback:
            pages.append(Page(text=fallback, number=1, heading=document_title or None))
    elif document_title and pages[0].heading in (None, ""):
        pages[0].heading = document_title
    return pages


_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_RULE_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def _label_table_rows(text: str) -> str:
    """Repeat a markdown table's column headers inside every row.

    On its own a row reads "| Enterprise | ... | 60 months |", which answers
    nothing: the words a question uses ("data retention") are in the header
    row. Pairing them is what turns a row into a statement, exactly as
    :func:`_table_page` does for a spreadsheet.
    """
    lines: list[str] = []
    headers: list[str] = []
    for line in text.split("\n"):
        if not _TABLE_ROW_RE.match(line):
            headers = []
            lines.append(line)
            continue
        if _TABLE_RULE_RE.match(line):
            lines.append(line)
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not headers:
            headers = cells
            lines.append(line)
            continue
        labelled = [
            f"{headers[index]}: {cell}" if index < len(headers) and headers[index] and cell else cell
            for index, cell in enumerate(cells)
        ]
        lines.append(f"| {' | '.join(labelled)} |")
    return "\n".join(lines)


def _load_text(path: Path, markdown: bool = False) -> list[Page]:
    """Split plain text (and markdown) into ~page-sized pages.

    For markdown, ``#`` headings are section boundaries: every page carries the
    heading of the section it starts in, so a citation can say where it came
    from. The level-1 heading is the document title, and it is attached to the
    first page (a level-2 heading must never stand in for it). Plain text has no
    heading structure at all, so its pages report ``heading=None``.
    """
    raw = _decode_text(path.read_bytes())
    if markdown:
        raw = _label_table_rows(_strip_front_matter(raw))
    # Keep the raw block for heading detection: stripping first made an
    # indented code line ("    # comment") look like a heading, and swallowed
    # the rest of the block as heading text.
    blocks = [block for block in _BLANK_LINE_RE.split(raw) if block.strip()]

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
        lines = block.splitlines()
        first = lines[0] if lines else ""
        # A heading starts with # in column 0. Body text on the following lines
        # belongs to the section, not to the heading: "# Title" followed
        # immediately by a paragraph used to lose the paragraph.
        match = _MD_HEADING_RE.match(first) if (markdown and first[:1] == "#") else None
        if match:
            flush()
            text = match.group(2).strip()
            section = text
            if len(match.group(1)) == 1 and title is None:
                title = text
            remainder = "\n".join(lines[1:]).strip()
            if remainder:
                buffer.append(remainder)
                buffer_chars += len(remainder)
            continue
        buffer.append(block.strip())
        buffer_chars += len(block.strip())
        if buffer_chars >= TEXT_PAGE_CHARS:
            flush()

    flush()
    # The H1 may only be discovered after page 1 was written; attribute it then
    # so a leading "## Preface" cannot stand in for the document title.
    if markdown and title and pages and pages[0].heading != title:
        pages[0].heading = title
    return pages


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)


def _strip_front_matter(raw: str) -> str:
    """Drop a leading YAML front-matter block so it cannot become the title."""
    return _FRONT_MATTER_RE.sub("", raw, count=1)


def _decode_text(raw: bytes) -> str:
    """Decode ``raw`` as text, honouring a BOM, and refuse what is not text.

    Reading everything as UTF-8 turned a UTF-16 file into a title of interleaved
    NULs and a binary file into thousands of searchable garbage chunks, so the
    encoding is taken from the BOM when there is one and the result is sniffed
    before it reaches the chunker.
    """
    for bom, encoding in _BOMS:
        if raw.startswith(bom):
            text = raw.decode(encoding, errors="replace")
            break
    else:
        # No BOM: UTF-8, leniently, so one stray Latin-1 byte does not fail a
        # whole document (``_reject_binary`` catches the genuinely bad cases).
        text = raw.decode("utf-8", errors="replace")
        _reject_binary(text)
        if "\ufffd" in text and text.replace("\ufffd", "").isascii():
            # Not one valid multi-byte sequence: a legacy Windows file (what
            # Excel's plain "Save as CSV" writes), not a damaged UTF-8 one.
            text = raw.decode("cp1252", errors="replace")
    _reject_binary(text)
    return text


def _reject_binary(text: str) -> None:
    """Raise when ``text`` is mostly undecodable bytes or NULs."""
    if len(text) < MIN_SNIFF_CHARS:
        return
    junk = text.count("\ufffd") + text.count("\x00")
    if junk / len(text) <= MAX_UNDECODABLE_RATIO:
        return
    # No file name here: this message reaches the client, and the name it would
    # carry is the server-side blob name, not the one the caller uploaded.
    raise UnsupportedDocument(
        "The file is not readable as text: "
        f"{junk * 100 // len(text)}% of its characters are undecodable or NUL. "
        "Re-save it as UTF-8 (or upload the real PDF/DOCX) and try again."
    )


def _clean_text(text: str) -> str:
    """Normalise whitespace without destroying paragraph structure."""
    if not text:
        return ""
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    normalised = _INVISIBLE_RE.sub("", normalised)
    if _ONLY_INVISIBLE_RE.fullmatch(normalised):
        # A page of zero-width spaces is a page of nothing: it must not become
        # a retrievable chunk of invisible text.
        return ""
    normalised = _WHITESPACE_RE.sub(" ", normalised)
    normalised = _MULTI_NEWLINE_RE.sub("\n\n", normalised)
    lines = [line.strip() for line in normalised.split("\n")]
    return "\n".join(lines).strip()


def _finalise(pages: list[Page]) -> list[Page]:
    """Drop empty pages and guarantee ``number`` is 1-based.

    A page that already carries a number keeps it: dropping a blank page must
    not renumber the ones after it, or every citation past that point names the
    wrong page of the PDF.
    """
    result: list[Page] = []
    for page in pages:
        text = _clean_text(page.text)
        if not text:
            continue
        result.append(
            Page(
                text=text,
                number=page.number if page.number else len(result) + 1,
                heading=_clean_heading(page.heading),
            )
        )
    return result


def _clean_heading(heading: Any) -> str | None:
    if not heading:
        return None
    text = _clean_text(str(heading))
    return text or None
