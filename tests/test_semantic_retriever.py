import pytest

from procurement_invoice_intelligence.retrieval.semantic_retriever import (
    SemanticRetriever,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed(self, text: str) -> tuple[float, ...]:
        self.queries.append(text)
        return (0.1, 0.2, 0.3)


class FakeVectorStore:
    def __init__(self, results: tuple[RetrievedChunk, ...]) -> None:
        self.results = results
        self.search_calls: list[tuple[tuple[float, ...], int]] = []

    def search(
        self,
        query_vector: tuple[float, ...],
        limit: int = 5,
    ) -> tuple[RetrievedChunk, ...]:
        self.search_calls.append((query_vector, limit))
        return self.results


@pytest.fixture
def retrieved_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        source_path="policy.txt",
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text="Invoices must include a purchase order number.",
        score=0.95,
    )


def test_retrieve_embeds_query_and_searches_vector_store(
    retrieved_chunk: RetrievedChunk,
) -> None:
    embedding_client = FakeEmbeddingClient()
    vector_store = FakeVectorStore((retrieved_chunk,))
    retriever = SemanticRetriever(embedding_client, vector_store)

    results = retriever.retrieve("What must an invoice include?", limit=3)

    assert results == (retrieved_chunk,)
    assert embedding_client.queries == ["What must an invoice include?"]
    assert vector_store.search_calls == [((0.1, 0.2, 0.3), 3)]


@pytest.mark.parametrize("query", ["", "   "])
def test_retrieve_rejects_empty_query(query: str) -> None:
    retriever = SemanticRetriever(FakeEmbeddingClient(), FakeVectorStore(()))

    with pytest.raises(ValueError, match="Search query must not be empty"):
        retriever.retrieve(query)


@pytest.mark.parametrize("limit", [0, -1])
def test_retrieve_rejects_nonpositive_limit(limit: int) -> None:
    embedding_client = FakeEmbeddingClient()
    vector_store = FakeVectorStore(())
    retriever = SemanticRetriever(embedding_client, vector_store)

    with pytest.raises(ValueError, match="Search limit must be positive"):
        retriever.retrieve("invoice policy", limit=limit)

    assert embedding_client.queries == []
    assert vector_store.search_calls == []
