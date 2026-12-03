from pathlib import Path

import pytest

from procurement_invoice_intelligence.ingestion import DocumentChunk
from procurement_invoice_intelligence.retrieval import (
    QdrantVectorStore,
    VectorStoreError,
)


@pytest.fixture
def store(tmp_path: Path) -> QdrantVectorStore:
    vector_store = QdrantVectorStore(
        path=tmp_path / "qdrant",
        collection_name="test_documents",
        dimensions=3,
    )
    yield vector_store
    vector_store.close()


@pytest.fixture
def chunks() -> tuple[DocumentChunk, ...]:
    return (
        DocumentChunk(
            chunk_id="policy-chunk-1",
            source_path="samples/policy.txt",
            file_type="txt",
            section_index=0,
            chunk_index=0,
            text="Invoices must be approved before payment.",
        ),
        DocumentChunk(
            chunk_id="policy-chunk-2",
            source_path="samples/policy.txt",
            file_type="txt",
            section_index=0,
            chunk_index=1,
            text="Purchase orders must include vendor details.",
        ),
    )


def test_upserts_document_chunks(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    count = store.upsert(
        chunks,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    assert count == 2


def test_search_returns_most_similar_chunk(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    store.upsert(
        chunks,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    results = store.search([0.9, 0.1, 0.0], limit=2)

    assert len(results) == 2
    assert results[0].chunk_id == "policy-chunk-1"
    assert results[0].text == "Invoices must be approved before payment."
    assert results[0].source_path == "samples/policy.txt"


def test_search_preserves_chunk_metadata(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    store.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    result = store.search([1.0, 0.0, 0.0], limit=1)[0]

    assert result.file_type == "txt"
    assert result.section_index == 0
    assert result.chunk_index == 0
    assert result.score == pytest.approx(1.0)


def test_persistence_after_reopening(
    tmp_path: Path,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    path = tmp_path / "persistent_qdrant"

    first_store = QdrantVectorStore(path, "documents", 3)
    first_store.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    first_store.close()

    second_store = QdrantVectorStore(path, "documents", 3)

    try:
        results = second_store.search([1.0, 0.0, 0.0], limit=2)
        assert len(results) == 2
        assert results[0].chunk_id == "policy-chunk-1"
    finally:
        second_store.close()


def test_reingesting_same_chunk_updates_existing_point(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    store.upsert(chunks[:1], [[1.0, 0.0, 0.0]])

    updated_chunk = chunks[0].model_copy(
        update={"text": "Updated invoice approval policy."}
    )
    store.upsert([updated_chunk], [[0.0, 1.0, 0.0]])

    results = store.search([0.0, 1.0, 0.0], limit=5)

    assert len(results) == 1
    assert results[0].text == "Updated invoice approval policy."


def test_rejects_mismatched_chunk_and_vector_counts(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    with pytest.raises(ValueError, match="one vector"):
        store.upsert(chunks, [[1.0, 0.0, 0.0]])


def test_rejects_wrong_vector_dimensions(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        store.upsert(chunks[:1], [[1.0, 0.0]])


def test_rejects_wrong_query_dimensions(
    store: QdrantVectorStore,
) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        store.search([1.0, 0.0])


def test_rejects_non_positive_search_limit(
    store: QdrantVectorStore,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        store.search([1.0, 0.0, 0.0], limit=0)


def test_rejects_empty_chunk_collection_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        QdrantVectorStore(tmp_path / "qdrant", " ", 3)


def test_rejects_non_positive_dimensions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        QdrantVectorStore(tmp_path / "qdrant", "documents", 0)


def test_rejects_existing_collection_with_wrong_dimensions(
    tmp_path: Path,
) -> None:
    first_store = QdrantVectorStore(tmp_path / "qdrant", "documents", 3)
    first_store.close()

    with pytest.raises(VectorStoreError, match="dimensions"):
        QdrantVectorStore(tmp_path / "qdrant", "documents", 4)


@pytest.mark.parametrize(
    "vector",
    [
        [0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
        [float("-inf"), 0.0, 1.0],
    ],
)
def test_rejects_invalid_document_vectors(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
    vector: list[float],
) -> None:
    with pytest.raises(ValueError):
        store.upsert(chunks[:1], [vector])


@pytest.mark.parametrize(
    "vector",
    [
        [0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
        [float("-inf"), 0.0, 1.0],
    ],
)
def test_rejects_invalid_query_vectors(
    store: QdrantVectorStore,
    vector: list[float],
) -> None:
    with pytest.raises(ValueError):
        store.search(vector)


def test_list_chunks_returns_persisted_document_chunks(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    store.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    results = store.list_chunks()

    assert len(results) == 2
    assert {chunk.chunk_id for chunk in results} == {chunk.chunk_id for chunk in chunks}
    assert {chunk.text for chunk in results} == {chunk.text for chunk in chunks}


def test_list_chunks_reads_all_pages(
    store: QdrantVectorStore,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    store.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    results = store.list_chunks(page_size=1)

    assert len(results) == 2
    assert {chunk.chunk_id for chunk in results} == {chunk.chunk_id for chunk in chunks}


def test_list_chunks_returns_empty_tuple_for_empty_collection(
    store: QdrantVectorStore,
) -> None:
    assert store.list_chunks() == ()


@pytest.mark.parametrize("page_size", [0, -1])
def test_list_chunks_rejects_non_positive_page_size(
    store: QdrantVectorStore,
    page_size: int,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        store.list_chunks(page_size=page_size)


def test_list_chunks_after_reopening_store(
    tmp_path: Path,
    chunks: tuple[DocumentChunk, ...],
) -> None:
    path = tmp_path / "persistent_chunks"

    first_store = QdrantVectorStore(path, "documents", 3)
    first_store.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    first_store.close()

    second_store = QdrantVectorStore(path, "documents", 3)

    try:
        results = second_store.list_chunks(page_size=1)
        assert {chunk.chunk_id for chunk in results} == {
            chunk.chunk_id for chunk in chunks
        }
    finally:
        second_store.close()
