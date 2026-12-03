from pathlib import Path

import pytest

from procurement_invoice_intelligence.ingestion.document_chunker import (
    DocumentChunker,
)
from procurement_invoice_intelligence.ingestion.document_ingestion import (
    DocumentIngestionService,
)
from procurement_invoice_intelligence.retrieval.embeddings import EmbeddingResult
from procurement_invoice_intelligence.retrieval.vector_store import (
    QdrantVectorStore,
)


class FakeEmbeddingClient:
    def embed_many(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(
            model="fake-model",
            dimensions=3,
            vectors=tuple((1.0, 0.0, 0.0) for _ in texts),
        )


@pytest.fixture
def vector_store(tmp_path: Path):
    store = QdrantVectorStore(
        path=tmp_path / "qdrant",
        collection_name="ingestion_tests",
        dimensions=3,
    )
    yield store
    store.close()


@pytest.fixture
def document_path(tmp_path: Path) -> Path:
    path = tmp_path / "procurement_policy.txt"
    path.write_text(
        "Procurement policies require vendor verification. "
        "Invoices must include purchase order references. "
        "Finance teams must validate invoice totals before approval. "
        "Supporting documents must be retained for audit purposes.",
        encoding="utf-8",
    )
    return path


def test_ingests_document_and_persists_searchable_chunks(
    document_path: Path,
    vector_store: QdrantVectorStore,
) -> None:
    service = DocumentIngestionService(
        chunker=DocumentChunker(chunk_size=60, overlap=10),
        embedding_client=FakeEmbeddingClient(),
        vector_store=vector_store,
    )

    result = service.ingest(document_path)

    retrieved = vector_store.search([1.0, 0.0, 0.0], limit=20)

    assert result.source_path == str(document_path)
    assert result.file_type == "txt"
    assert result.chunk_count > 1
    assert result.stored_count == result.chunk_count
    assert len(result.chunk_ids) == result.chunk_count
    assert len(retrieved) == result.chunk_count
    assert {item.chunk_id for item in retrieved} == set(result.chunk_ids)


def test_reingesting_document_does_not_create_duplicate_chunks(
    document_path: Path,
    vector_store: QdrantVectorStore,
) -> None:
    service = DocumentIngestionService(
        chunker=DocumentChunker(chunk_size=60, overlap=10),
        embedding_client=FakeEmbeddingClient(),
        vector_store=vector_store,
    )

    first_result = service.ingest(document_path)
    second_result = service.ingest(document_path)

    retrieved = vector_store.search([1.0, 0.0, 0.0], limit=20)

    assert second_result.chunk_ids == first_result.chunk_ids
    assert len(retrieved) == first_result.chunk_count
