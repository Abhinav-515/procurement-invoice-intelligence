from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from procurement_invoice_intelligence.ingestion.document_chunker import (
    DocumentChunker,
)
from procurement_invoice_intelligence.ingestion.document_parser import (
    parse_document,
)
from procurement_invoice_intelligence.logging_utils import get_logger, log_event

_LOGGER = get_logger(__name__)

if TYPE_CHECKING:
    from procurement_invoice_intelligence.retrieval.embeddings import (
        EmbeddingClient,
    )
    from procurement_invoice_intelligence.retrieval.vector_store import (
        QdrantVectorStore,
    )


class DocumentIngestionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_path: str
    file_type: str
    chunk_count: int = Field(ge=0)
    stored_count: int = Field(ge=0)
    chunk_ids: tuple[str, ...]


class DocumentIngestionService:
    def __init__(
        self,
        chunker: DocumentChunker,
        embedding_client: EmbeddingClient,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.chunker = chunker
        self.embedding_client = embedding_client
        self.vector_store = vector_store

    def ingest(self, source: str | Path) -> DocumentIngestionResult:
        document = parse_document(source)
        chunks = self.chunker.chunk(document)

        if not chunks:
            raise ValueError("Document produced no searchable chunks.")

        embeddings = self.embedding_client.embed_many([chunk.text for chunk in chunks])

        stored_count = self.vector_store.upsert(
            chunks,
            embeddings.vectors,
        )

        log_event(
            _LOGGER,
            logging.INFO,
            "document_ingested",
            source_path=document.source_path,
            file_type=document.file_type,
            chunk_count=len(chunks),
            stored_count=stored_count,
        )

        return DocumentIngestionResult(
            source_path=document.source_path,
            file_type=document.file_type,
            chunk_count=len(chunks),
            stored_count=stored_count,
            chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
        )
