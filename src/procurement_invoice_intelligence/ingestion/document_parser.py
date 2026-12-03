from pathlib import Path
from typing import Literal

from docx import Document
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader


class DocumentParseError(Exception):
    """Raised when a source document cannot be parsed."""


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_path: str
    file_type: Literal["pdf", "docx", "txt"]
    text: str = Field(min_length=1)
    sections: tuple[str, ...] = Field(min_length=1)


def _extract_pdf(path: Path) -> tuple[str, ...]:
    try:
        reader = PdfReader(path)
        sections = tuple((page.extract_text() or "").strip() for page in reader.pages)
    except Exception as exc:
        raise DocumentParseError(f"Could not read PDF document: {path.name}") from exc

    return sections


def _extract_docx(path: Path) -> tuple[str, ...]:
    try:
        document = Document(path)
    except Exception as exc:
        raise DocumentParseError(f"Could not read DOCX document: {path.name}") from exc

    content = [paragraph.text.strip() for paragraph in document.paragraphs]
    content.extend(
        cell.text.strip()
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    )

    text = "\n".join(item for item in content if item)
    return (text,)


def _extract_txt(path: Path) -> tuple[str, ...]:
    try:
        return (path.read_text(encoding="utf-8").strip(),)
    except UnicodeDecodeError as exc:
        raise DocumentParseError(
            f"Text document is not valid UTF-8: {path.name}"
        ) from exc
    except OSError as exc:
        raise DocumentParseError(f"Could not read text document: {path.name}") from exc


def parse_document(source: str | Path) -> ExtractedDocument:
    path = Path(source)

    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path}")

    if not path.is_file():
        raise DocumentParseError(f"Source is not a file: {path}")

    suffix = path.suffix.lower()

    extractors = {
        ".pdf": ("pdf", _extract_pdf),
        ".docx": ("docx", _extract_docx),
        ".txt": ("txt", _extract_txt),
    }

    if suffix not in extractors:
        raise DocumentParseError(f"Unsupported document format: {suffix or 'unknown'}")

    file_type, extractor = extractors[suffix]
    sections = extractor(path)
    text = "\n\n".join(section for section in sections if section).strip()

    if not text:
        raise DocumentParseError(
            f"No extractable text found in document: {path.name}. "
            "Scanned PDFs may require OCR."
        )

    return ExtractedDocument(
        source_path=str(path.resolve()),
        file_type=file_type,
        text=text,
        sections=tuple(section for section in sections if section),
    )
