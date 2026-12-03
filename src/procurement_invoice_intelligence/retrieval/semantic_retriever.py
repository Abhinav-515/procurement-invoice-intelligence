from procurement_invoice_intelligence.retrieval.embeddings import EmbeddingClient
from procurement_invoice_intelligence.retrieval.vector_store import (
    QdrantVectorStore,
    RetrievedChunk,
)


class SemanticRetriever:
    def __init__(
        self,
        embedding_client: EmbeddingClient,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.embedding_client = embedding_client
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> tuple[RetrievedChunk, ...]:
        if not query.strip():
            raise ValueError("Search query must not be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

        query_vector = self.embedding_client.embed(query)

        return self.vector_store.search(query_vector, limit=limit)
