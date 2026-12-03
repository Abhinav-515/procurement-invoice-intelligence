import pytest

from procurement_invoice_intelligence.ingestion import (
    DocumentChunker,
    ExtractedDocument,
)


def make_document(
    sections: tuple[str, ...],
    source_path: str = "/documents/policy.pdf",
    file_type: str = "pdf",
) -> ExtractedDocument:
    return ExtractedDocument(
        source_path=source_path,
        file_type=file_type,
        text="\n\n".join(sections),
        sections=sections,
    )


def test_splits_document_into_chunks() -> None:
    document = make_document(("A" * 25,), file_type="txt")
    chunker = DocumentChunker(chunk_size=10, overlap=2)

    chunks = chunker.chunk(document)

    assert len(chunks) == 3
    assert [len(chunk.text) for chunk in chunks] == [10, 10, 9]


def test_preserves_overlap_between_chunks() -> None:
    document = make_document(("abcdefghijklmnopqrst",), file_type="txt")
    chunks = DocumentChunker(chunk_size=10, overlap=3).chunk(document)

    assert chunks[0].text[-3:] == chunks[1].text[:3]


def test_keeps_sections_separate() -> None:
    document = make_document(("First page text", "Second page text"))
    chunks = DocumentChunker(chunk_size=100, overlap=10).chunk(document)

    assert len(chunks) == 2
    assert chunks[0].section_index == 0
    assert chunks[1].section_index == 1
    assert chunks[0].text == "First page text"
    assert chunks[1].text == "Second page text"


def test_preserves_source_metadata() -> None:
    document = make_document(
        ("Procurement policy content",),
        source_path="/policies/procurement.pdf",
    )

    chunk = DocumentChunker().chunk(document)[0]

    assert chunk.source_path == "/policies/procurement.pdf"
    assert chunk.file_type == "pdf"
    assert chunk.section_index == 0
    assert chunk.chunk_index == 0


def test_chunk_ids_are_deterministic() -> None:
    document = make_document(("Stable content",))

    first = DocumentChunker().chunk(document)
    second = DocumentChunker().chunk(document)

    assert first[0].chunk_id == second[0].chunk_id


def test_different_sections_have_different_chunk_ids() -> None:
    document = make_document(("Same content", "Same content"))
    chunks = DocumentChunker().chunk(document)

    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_rejects_invalid_chunk_size() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        DocumentChunker(chunk_size=0)


def test_rejects_negative_overlap() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        DocumentChunker(overlap=-1)


def test_rejects_overlap_equal_to_chunk_size() -> None:
    with pytest.raises(ValueError, match="smaller than chunk size"):
        DocumentChunker(chunk_size=10, overlap=10)
