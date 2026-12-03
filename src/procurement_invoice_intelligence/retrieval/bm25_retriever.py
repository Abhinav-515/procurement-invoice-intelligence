from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from procurement_invoice_intelligence.ingestion.document_chunker import (
    DocumentChunk,
)
from procurement_invoice_intelligence.retrieval.vector_store import (
    QdrantVectorStore,
    RetrievedChunk,
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = tuple(chunks)
        self.tokenized_chunks = tuple(_tokenize(chunk.text) for chunk in self.chunks)
        self.index = BM25Okapi(list(self.tokenized_chunks)) if self.chunks else None

    @classmethod
    def from_vector_store(cls, vector_store: QdrantVectorStore) -> BM25Retriever:
        return cls(vector_store.list_chunks())

    def retrieve(
        self,
        query: str,
        limit: int = 5,
    ) -> tuple[RetrievedChunk, ...]:
        if not query.strip():
            raise ValueError("Search query must not be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

        query_tokens = _tokenize(query)

        if self.index is None or not query_tokens:
            return ()

        scores = self.index.get_scores(query_tokens)
        query_terms = set(query_tokens)

        matching_indices = [
            index
            for index, tokens in enumerate(self.tokenized_chunks)
            if query_terms.intersection(tokens)
        ]

        ranked_indices = sorted(
            matching_indices,
            key=lambda index: (-float(scores[index]), index),
        )[:limit]

        return tuple(
            RetrievedChunk(
                chunk_id=self.chunks[index].chunk_id,
                source_path=self.chunks[index].source_path,
                file_type=self.chunks[index].file_type,
                section_index=self.chunks[index].section_index,
                chunk_index=self.chunks[index].chunk_index,
                text=self.chunks[index].text,
                score=float(scores[index]),
            )
            for index in ranked_indices
        )
