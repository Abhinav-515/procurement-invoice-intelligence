from __future__ import annotations

from procurement_invoice_intelligence.retrieval.bm25_retriever import BM25Retriever
from procurement_invoice_intelligence.retrieval.reranker import Reranker
from procurement_invoice_intelligence.retrieval.semantic_retriever import (
    SemanticRetriever,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


class HybridRetriever:
    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        bm25_retriever: BM25Retriever,
        reranker: Reranker | None = None,
    ) -> None:
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        candidate_pool: int = 20,
        rrf_k: int = 60,
    ) -> tuple[RetrievedChunk, ...]:
        if not query.strip():
            raise ValueError("Search query must not be empty.")
        if limit <= 0:
            raise ValueError("Search limit must be positive.")
        if candidate_pool <= 0:
            raise ValueError("Candidate pool must be positive.")
        if rrf_k <= 0:
            raise ValueError("RRF constant must be positive.")

        semantic_results = self.semantic_retriever.retrieve(query, limit=candidate_pool)
        lexical_results = self.bm25_retriever.retrieve(query, limit=candidate_pool)

        fused: dict[str, tuple[RetrievedChunk, float]] = {}

        for results in (semantic_results, lexical_results):
            for rank, chunk in enumerate(results, start=1):
                contribution = 1.0 / (rrf_k + rank)
                if chunk.chunk_id in fused:
                    existing, score = fused[chunk.chunk_id]
                    fused[chunk.chunk_id] = (existing, score + contribution)
                else:
                    fused[chunk.chunk_id] = (chunk, contribution)

        ranked = sorted(fused.values(), key=lambda item: -item[1])
        candidates = tuple(
            chunk.model_copy(update={"score": score}) for chunk, score in ranked
        )

        if self.reranker is not None:
            return self.reranker.rerank(query, candidates[:candidate_pool], limit)

        return candidates[:limit]
