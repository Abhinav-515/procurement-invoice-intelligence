from procurement_invoice_intelligence.ingestion import DocumentChunk
from procurement_invoice_intelligence.retrieval.retrieval_service import (
    RetrievalService,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


class FakeVectorStore:
    def __init__(self, chunks: tuple[DocumentChunk, ...]) -> None:
        self.chunks = chunks

    def list_chunks(self, page_size: int = 100) -> tuple[DocumentChunk, ...]:
        return self.chunks


class FakeSemanticRetriever:
    def retrieve(self, query: str, limit: int = 5) -> tuple[RetrievedChunk, ...]:
        return tuple(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                source_path=chunk.source_path,
                file_type=chunk.file_type,
                section_index=chunk.section_index,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=0.9,
            )
            for chunk in self.chunks[:limit]
        )

    def __init__(self, chunks: tuple[DocumentChunk, ...]) -> None:
        self.chunks = chunks


def make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        source_path=f"{chunk_id}.txt",
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text=text,
    )


def test_initializes_hybrid_retrieval_from_persisted_chunks() -> None:
    chunks = (make_chunk("invoice", "Invoice requires a purchase order."),)
    service = RetrievalService(
        FakeSemanticRetriever(chunks),
        FakeVectorStore(chunks),
    )

    results = service.retrieve("purchase order invoice")

    assert results
    assert results[0].chunk_id == "invoice"


def test_refresh_includes_newly_ingested_chunks() -> None:
    original = make_chunk("original", "Vendor registration documents.")
    added = make_chunk("added", "Purchase order invoice requirements.")
    store = FakeVectorStore((original,))
    service = RetrievalService(FakeSemanticRetriever((original, added)), store)

    store.chunks = (original, added)
    service.refresh()

    lexical_results = service.bm25_retriever.retrieve("purchase order")
    assert [chunk.chunk_id for chunk in lexical_results] == ["added"]


def test_refresh_replaces_previous_bm25_index() -> None:
    original = make_chunk("original", "Vendor registration documents.")
    added = make_chunk("added", "Purchase order invoice requirements.")
    store = FakeVectorStore((original,))
    service = RetrievalService(FakeSemanticRetriever((original, added)), store)

    previous = service.bm25_retriever
    store.chunks = (original, added)
    service.refresh()

    assert service.bm25_retriever is not previous
    assert {chunk.chunk_id for chunk in service.bm25_retriever.chunks} == {
        "original",
        "added",
    }
