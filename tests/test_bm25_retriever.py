import pytest

from procurement_invoice_intelligence.ingestion import DocumentChunk
from procurement_invoice_intelligence.retrieval.bm25_retriever import (
    BM25Retriever,
)
from procurement_invoice_intelligence.retrieval.vector_store import QdrantVectorStore


@pytest.fixture
def chunks() -> tuple[DocumentChunk, ...]:
    return (
        DocumentChunk(
            chunk_id="chunk-invoice",
            source_path="invoice-policy.txt",
            file_type="txt",
            section_index=0,
            chunk_index=0,
            text="Every invoice must include a purchase order number.",
        ),
        DocumentChunk(
            chunk_id="chunk-vendor",
            source_path="vendor-policy.txt",
            file_type="txt",
            section_index=0,
            chunk_index=0,
            text="Vendor registration requires tax identification documents.",
        ),
        DocumentChunk(
            chunk_id="chunk-payment",
            source_path="payment-policy.txt",
            file_type="txt",
            section_index=0,
            chunk_index=0,
            text="Payment is due within thirty days of invoice approval.",
        ),
    )


def test_retrieves_matching_document_chunks(
    chunks: tuple[DocumentChunk, ...],
) -> None:
    results = BM25Retriever(chunks).retrieve("purchase order invoice")

    assert results
    assert results[0].chunk_id == "chunk-invoice"
    assert results[0].source_path == "invoice-policy.txt"
    assert all(result.score == result.score for result in results)


def test_returns_only_documents_with_matching_terms(
    chunks: tuple[DocumentChunk, ...],
) -> None:
    results = BM25Retriever(chunks).retrieve("vendor registration")

    assert results
    assert all(
        "vendor" in result.text.lower() or "registration" in result.text.lower()
        for result in results
    )


def test_respects_result_limit(chunks: tuple[DocumentChunk, ...]) -> None:
    results = BM25Retriever(chunks).retrieve("invoice", limit=1)

    assert len(results) == 1


@pytest.mark.parametrize("query", ["", "   "])
def test_rejects_empty_query(
    chunks: tuple[DocumentChunk, ...],
    query: str,
) -> None:
    with pytest.raises(ValueError, match="Search query must not be empty"):
        BM25Retriever(chunks).retrieve(query)


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_nonpositive_limit(
    chunks: tuple[DocumentChunk, ...],
    limit: int,
) -> None:
    with pytest.raises(ValueError, match="Search limit must be positive"):
        BM25Retriever(chunks).retrieve("invoice", limit=limit)


def test_returns_empty_for_unmatched_query(
    chunks: tuple[DocumentChunk, ...],
) -> None:
    assert BM25Retriever(chunks).retrieve("cryptocurrency") == ()


def test_returns_empty_for_empty_corpus() -> None:
    assert BM25Retriever(()).retrieve("invoice") == ()


def test_preserves_source_metadata(chunks: tuple[DocumentChunk, ...]) -> None:
    result = BM25Retriever(chunks).retrieve("purchase order")[0]

    assert result.chunk_id == "chunk-invoice"
    assert result.source_path == "invoice-policy.txt"
    assert result.file_type == "txt"
    assert result.section_index == 0
    assert result.chunk_index == 0
    assert result.text == chunks[0].text


def test_builds_bm25_index_from_persisted_vector_store(
    tmp_path,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    store = QdrantVectorStore(
        path=tmp_path / "qdrant",
        collection_name="bm25_factory_test",
        dimensions=3,
    )

    try:
        store.upsert(chunks, [[1.0, 0.0, 0.0] for _ in chunks])

        retriever = BM25Retriever.from_vector_store(store)
        results = retriever.retrieve("purchase order invoice")

        assert {chunk.chunk_id for chunk in retriever.chunks} == {
            chunk.chunk_id for chunk in chunks
        }
        assert results
        assert results[0].chunk_id == "chunk-invoice"
    finally:
        store.close()
