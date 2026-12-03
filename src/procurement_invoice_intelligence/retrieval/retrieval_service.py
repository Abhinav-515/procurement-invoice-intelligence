from __future__ import annotations

from typing import TYPE_CHECKING

from procurement_invoice_intelligence.retrieval.bm25_retriever import BM25Retriever
from procurement_invoice_intelligence.retrieval.hybrid_retriever import HybridRetriever
from procurement_invoice_intelligence.retrieval.reranker import Reranker
from procurement_invoice_intelligence.retrieval.semantic_retriever import (
    SemanticRetriever,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk

if TYPE_CHECKING:
    from procurement_invoice_intelligence.retrieval.vector_store import (
        QdrantVectorStore,
    )


class RetrievalService:
    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        vector_store: QdrantVectorStore,
        reranker: Reranker | None = None,
    ) -> None:
        self.semantic_retriever = semantic_retriever
        self.vector_store = vector_store
        self.reranker = reranker
        self.refresh()

    def refresh(self) -> None:
        self.bm25_retriever = BM25Retriever.from_vector_store(self.vector_store)
        self.hybrid_retriever = HybridRetriever(
            semantic_retriever=self.semantic_retriever,
            bm25_retriever=self.bm25_retriever,
            reranker=self.reranker,
        )

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        candidate_pool: int = 20,
        rrf_k: int = 60,
    ) -> tuple[RetrievedChunk, ...]:
        return self.hybrid_retriever.retrieve(
            query=query,
            limit=limit,
            candidate_pool=candidate_pool,
            rrf_k=rrf_k,
        )
