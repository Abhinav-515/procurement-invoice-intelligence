import pytest

from procurement_invoice_intelligence.ingestion import (
    DocumentChunker,
    ExtractedDocument,
)
from procurement_invoice_intelligence.ingestion.document_chunker import (
    _cosine_text_similarity,
)


def make_document(*sections: str, file_type: str = "txt") -> ExtractedDocument:
    return ExtractedDocument(
        source_path="/documents/policy.txt",
        file_type=file_type,
        text="\n\n".join(sections),
        sections=tuple(sections),
    )


PARAGRAPHS = (
    "Purchases above 500 USD require a purchase order.",
    "Purchases above 10,000 USD require approval from the Chief Financial Officer.",
    "Vendors must be onboarded before the first purchase order is issued.",
    "Invoices are paid within 30 days of receipt of a valid invoice.",
)


def test_recursive_short_text_stays_one_chunk() -> None:
    chunks = DocumentChunker(chunk_size=200, strategy="recursive").chunk(
        make_document("A short policy sentence.")
    )

    assert [chunk.text for chunk in chunks] == ["A short policy sentence."]


def test_recursive_respects_chunk_size_and_keeps_paragraphs_whole() -> None:
    document = make_document("\n\n".join(PARAGRAPHS))
    chunker = DocumentChunker(chunk_size=140, overlap=20, strategy="recursive")

    chunks = chunker.chunk(document)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 140 for chunk in chunks)
    joined = "\n".join(chunk.text for chunk in chunks)
    for paragraph in PARAGRAPHS:
        assert paragraph in joined


def test_recursive_handles_text_without_paragraph_breaks() -> None:
    text = " ".join(["policy"] * 80)
    chunks = DocumentChunker(chunk_size=60, overlap=10, strategy="recursive").chunk(
        make_document(text)
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 60 for chunk in chunks)


def test_semantic_groups_related_sentences_and_splits_topics() -> None:
    text = (
        "Invoices must be approved by finance. "
        "Finance approves invoices above limits. "
        "Travel bookings use portal. "
        "Travel portal handles flights."
    )
    chunks = DocumentChunker(strategy="semantic", semantic_threshold=0.15).chunk(
        make_document(text)
    )

    assert len(chunks) == 2
    assert "Invoices" in chunks[0].text and "finance" in chunks[0].text
    assert "Travel" in chunks[1].text and "Invoices" not in chunks[1].text


def test_semantic_threshold_one_separates_every_sentence() -> None:
    text = "Alpha beta gamma.\nDelta epsilon zeta.\nEta theta iota."
    chunks = DocumentChunker(strategy="semantic", semantic_threshold=1.0).chunk(
        make_document(text)
    )

    assert len(chunks) == 3


def test_semantic_single_unit_falls_back_to_fixed_split() -> None:
    chunks = DocumentChunker(
        chunk_size=10, overlap=2, strategy="semantic"
    ).chunk(make_document("A" * 25))

    assert [len(chunk.text) for chunk in chunks] == [10, 10, 9]


def test_semantic_respects_chunk_size() -> None:
    text = " ".join(f"Policy rule {i} applies to all vendors." for i in range(30))
    chunks = DocumentChunker(
        chunk_size=120, overlap=10, strategy="semantic", semantic_threshold=0.0
    ).chunk(make_document(text))

    assert all(len(chunk.text) <= 120 for chunk in chunks)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "semantic"])
def test_chunk_ids_are_deterministic_and_unique(strategy: str) -> None:
    document = make_document("\n\n".join(PARAGRAPHS))
    chunker = DocumentChunker(chunk_size=120, overlap=20, strategy=strategy)

    first = chunker.chunk(document)
    second = chunker.chunk(document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert len({chunk.chunk_id for chunk in first}) == len(first)
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))


def test_whitespace_only_sections_are_skipped() -> None:
    chunks = DocumentChunker(strategy="recursive").chunk(
        make_document("   ", "Real content here.")
    )

    assert [chunk.text for chunk in chunks] == ["Real content here."]
    assert chunks[0].section_index == 1


def test_invalid_configuration_raises() -> None:
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0)
    with pytest.raises(ValueError):
        DocumentChunker(overlap=-1)
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        DocumentChunker(semantic_threshold=1.5)


def test_text_cosine_similarity_bounds() -> None:
    same = _cosine_text_similarity("purchase order", "purchase order")

    assert same == pytest.approx(1.0)
    assert _cosine_text_similarity("purchase order", "travel flights") == 0.0
    assert _cosine_text_similarity("", "anything") == 0.0