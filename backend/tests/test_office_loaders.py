"""Spreadsheets, slides and scans. The files are built by hand: no writer is installed."""

from __future__ import annotations

import zipfile
from pathlib import Path

import app.rag.loaders as loaders
import pytest
from app.rag.loaders import UnsupportedDocument, load_document

REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def rels(*items: tuple[str, str, str]) -> str:
    body = "".join(
        f'<Relationship Id="{i}" Type="{REL}/{kind}" Target="{target}"/>' for i, kind, target in items
    )
    namespace = "http://schemas.openxmlformats.org/package/2006/relationships"
    return f'<Relationships xmlns="{namespace}">{body}</Relationships>'


def pack(path: Path, parts: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in parts.items():
            archive.writestr(name, body)
    return path


def workbook(path: Path, rows: str, prolog: str = "", strings: str = "") -> Path:
    return pack(
        path,
        {
            "xl/workbook.xml": f'<workbook xmlns="{SHEET}" xmlns:r="{REL}"><sheets>'
            '<sheet name="Staff" sheetId="1" r:id="rId7"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": rels(("rId7", "worksheet", "/xl/worksheets/s.xml")),
            "xl/sharedStrings.xml": f'<sst xmlns="{SHEET}">{strings}</sst>',
            "xl/styles.xml": f'<styleSheet xmlns="{SHEET}"><numFmts>'
            '<numFmt numFmtId="170" formatCode="[Red]dd/mm/yyyy"/>'
            '<numFmt numFmtId="171" formatCode="&quot;days&quot; 0.0"/></numFmts><cellXfs>'
            '<xf numFmtId="0"/><xf numFmtId="170"/><xf numFmtId="9"/><xf numFmtId="171"/>'
            "</cellXfs></styleSheet>",
            "xl/worksheets/s.xml": f'{prolog}<worksheet xmlns="{SHEET}"><sheetData>{rows}'
            "</sheetData></worksheet>",
        },
    )


def test_a_spreadsheet_row_carries_its_column_headers(tmp_path: Path) -> None:
    strings = "".join(
        f"<si><t>{text}</t></si>"
        for text in ("Staff list", "Name", "Joined", "Bonus", "Share", "Active", "Asha")
    )
    rows = (
        '<row><c r="A1" t="s"><v>0</v></c></row><row/>'
        '<row><c r="A3" t="s"><v>1</v></c><c r="B3" t="s"><v>2</v></c><c r="C3" t="s"><v>3</v></c>'
        '<c r="D3" t="s"><v>4</v></c><c r="F3" t="s"><v>5</v></c></row>'
        '<row><c r="A4" t="s"><v>6</v></c><c r="B4" s="1"><v>45366</v></c>'
        '<c r="C4" s="3"><v>0.30000000000000004</v></c><c r="D4" s="2"><v>0.155</v></c>'
        '<c r="E4" t="e"><v>#N/A</v></c><c r="F4" t="b"><v>1</v></c></row>'
    )

    pages = load_document(workbook(tmp_path / "staff.xlsx", rows, strings=strings))

    assert [(page.number, page.heading) for page in pages] == [(1, "Staff")]
    assert pages[0].text.splitlines() == [
        "Staff list",
        "| Name: Asha | Joined: 2024-03-15 | Bonus: 0.3 | Share: 15.5% | Active: yes |",
    ]


def test_xml_entities_are_not_expanded(tmp_path: Path) -> None:
    bomb = '<!DOCTYPE x [<!ENTITY a "boom"><!ENTITY f SYSTEM "file:///etc/passwd">]>'
    rows = '<row><c t="inlineStr"><is><t>safe&a;&f;</t></is></c></row>'

    pages = load_document(workbook(tmp_path / "x.xlsx", rows, prolog=bomb))

    assert [page.text for page in pages] == ["safe"]


def test_repeated_strings_cannot_grow_without_limit(tmp_path: Path, monkeypatch) -> None:
    """One row of 400 references to one long string used to take 4.7 GB."""
    monkeypatch.setattr(loaders, "MAX_TABLE_CHARS", 10_000)
    strings = f"<si><t>{'x' * 1000}</t></si>"
    cell = '<c t="s"><v>0</v></c>'

    for rows in (f"<row>{cell * 50}</row>", f"<row>{cell}</row>" * 50):
        with pytest.raises(UnsupportedDocument, match="too much text"):
            load_document(workbook(tmp_path / "x.xlsx", rows, strings=strings))


def test_a_sheet_part_listed_many_times_is_read_once(tmp_path: Path) -> None:
    path = workbook(tmp_path / "x.xlsx", '<row><c t="inlineStr"><is><t>hi</t></is></c></row>')
    with zipfile.ZipFile(path) as archive:
        parts = {name: archive.read(name).decode() for name in archive.namelist()}
    sheet = '<sheet name="Staff" sheetId="1" r:id="rId7"/>'
    parts["xl/workbook.xml"] = parts["xl/workbook.xml"].replace(sheet, sheet * 60)

    assert len(load_document(pack(path, parts))) == 1


@pytest.mark.parametrize("name", ["bomb.xlsx", "bomb.pptx"])
def test_an_office_file_that_expands_too_far_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(UnsupportedDocument, match="expands to"):
        load_document(pack(tmp_path / name, {"xl/workbook.xml": "A" * 60_000_000}))


@pytest.mark.parametrize(
    ("data", "row"),
    [
        (b"Name,City\r\nAsha,\"Pune, India\"\r\n", "| Name: Asha | City: Pune, India |"),
        (b"Name,City\rAsha,Pune\r", "| Name: Asha | City: Pune |"),
        (b"\xef\xbb\xbfName;Price\nPump;1,50\n", "| Name: Pump | Price: 1,50 |"),
        ("Name\tCity\nRené\tNîmes\n".encode("cp1252"), "| Name: René | City: Nîmes |"),
    ],
)
def test_a_csv_row_carries_its_column_headers(tmp_path: Path, data: bytes, row: str) -> None:
    path = tmp_path / "a.csv"
    path.write_bytes(data)

    assert [page.text for page in load_document(path)] == [row]


def test_one_slide_is_one_page_with_its_title_table_and_notes(tmp_path: Path) -> None:
    ns = (
        f'xmlns:r="{REL}" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    )

    def shape(text: str, kind: str = "") -> str:
        placeholder = f'<p:ph type="{kind}"/>' if kind else ""
        return (
            f"<p:sp><p:nvSpPr><p:nvPr>{placeholder}</p:nvPr></p:nvSpPr>"
            f"<p:txBody><a:p>{text}</a:p></p:txBody></p:sp>"
        )

    def run(text: str) -> str:
        return f"<a:r><a:t>{text}</a:t></a:r>"

    def slide(body: str) -> str:
        return f"<p:sld {ns}><p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>"

    table = "<a:tbl><a:tr>" + "".join(
        f"<a:tc><a:txBody><a:p>{run(text)}</a:p></a:txBody></a:tc>" for text in ("Flow", "90 l")
    ) + "</a:tr></a:tbl>"
    path = pack(
        tmp_path / "deck.pptx",
        {
            "ppt/presentation.xml": f'<p:presentation {ns}><p:sldIdLst><p:sldId id="1" r:id="b"/>'
            '<p:sldId id="2" r:id="a"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": rels(
                ("a", "slide", "slides/slide1.xml"), ("b", "slide", "slides/slide2.xml")
            ),
            "ppt/slides/slide1.xml": slide(shape(run("Second slide"))),
            "ppt/slides/slide2.xml": slide(
                shape(run("Pump ") + run("plan"), "title")
                + shape(run("One") + "<a:br/>" + run("Two"))
                + f"<p:graphicFrame>{table}</p:graphicFrame>"
                + shape(run("7"), "sldNum")
            ),
            "ppt/slides/_rels/slide2.xml.rels": rels(("n", "notesSlide", "../notesSlides/n.xml")),
            "ppt/notesSlides/n.xml": slide(shape(run("Say hello"))),
        },
    )

    pages = load_document(path)

    assert [(page.number, page.heading) for page in pages] == [(1, "Pump plan"), (2, None)]
    assert pages[0].text == "One\nTwo\n\n| Flow | 90 l |\n\nSay hello"
    assert pages[1].text == "Second slide"


def test_a_scanned_pdf_says_it_needs_ocr(tmp_path: Path) -> None:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(200, 200)
    image = DecodedStreamObject()
    image[NameObject("/Subtype")] = NameObject("/Image")
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/I"): writer._add_object(image)})}
    )
    path = tmp_path / "scan.pdf"
    writer.write(path)

    with pytest.raises(UnsupportedDocument, match=r"images only.*OCR"):
        load_document(path)
