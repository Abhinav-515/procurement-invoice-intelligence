from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter

from procurement_invoice_intelligence.ingestion import (
    DocumentParseError,
    parse_document,
)


def test_parse_text_document(tmp_path: Path) -> None:
    source = tmp_path / "invoice.txt"
    source.write_text("Invoice number: INV-001\nTotal: 125.00", encoding="utf-8")

    result = parse_document(source)

    assert result.file_type == "txt"
    assert "INV-001" in result.text
    assert len(result.sections) == 1
    assert Path(result.source_path) == source.resolve()


def test_parse_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    source = tmp_path / "invoice.docx"
    document = Document()
    document.add_paragraph("Invoice number: INV-002")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Total"
    table.cell(0, 1).text = "250.00"
    document.save(source)

    result = parse_document(source)

    assert result.file_type == "docx"
    assert "INV-002" in result.text
    assert "250.00" in result.text


def test_reject_empty_text_document(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("   ", encoding="utf-8")

    with pytest.raises(DocumentParseError, match="No extractable text"):
        parse_document(source)


def test_reject_pdf_without_extractable_text(tmp_path: Path) -> None:
    source = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)

    with source.open("wb") as file:
        writer.write(file)

    with pytest.raises(DocumentParseError, match="No extractable text"):
        parse_document(source)


def test_reject_unsupported_format(tmp_path: Path) -> None:
    source = tmp_path / "invoice.xlsx"
    source.write_text("not supported by this parser", encoding="utf-8")

    with pytest.raises(DocumentParseError, match="Unsupported document format"):
        parse_document(source)


def test_reject_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        parse_document(tmp_path / "missing.pdf")


def test_reject_non_utf8_text_document(tmp_path: Path) -> None:
    source = tmp_path / "invalid.txt"
    source.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(DocumentParseError, match="not valid UTF-8"):
        parse_document(source)
