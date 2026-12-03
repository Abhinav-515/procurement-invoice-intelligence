from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from procurement_invoice_intelligence.ingestion.document_chunker import (
    DocumentChunk,
)


class VectorStoreError(Exception):
    """Raised when vector storage or retrieval fails."""


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_path: str
    file_type: str
    section_index: int = Field(ge=0)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    score: float


def _validate_vector(
    vector: Sequence[float],
    dimensions: int,
) -> None:
    if len(vector) != dimensions:
        raise ValueError(f"Expected vector dimensions {dimensions}.")

    if any(not isfinite(value) for value in vector):
        raise ValueError("Vector values must be finite.")

    if not any(value != 0 for value in vector):
        raise ValueError("Vector must not be all zeros.")


class QdrantVectorStore:
    def __init__(
        self,
        path: Path,
        collection_name: str,
        dimensions: int,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name must not be empty.")

        if dimensions <= 0:
            raise ValueError("Vector dimensions must be positive.")

        self.collection_name = collection_name
        self.dimensions = dimensions
        self.client = QdrantClient(path=str(path))

        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=dimensions,
                    distance=Distance.COSINE,
                ),
            )
        else:
            collection = self.client.get_collection(collection_name)
            vector_config = collection.config.params.vectors

            if isinstance(vector_config, dict):
                self.client.close()
                raise VectorStoreError("Named vector collections are not supported.")

            if vector_config.size != dimensions:
                self.client.close()
                raise VectorStoreError(
                    f"Collection dimensions are {vector_config.size}, "
                    f"but {dimensions} were configured."
                )

    def upsert(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        if not chunks:
            raise ValueError("At least one document chunk is required.")

        if len(chunks) != len(vectors):
            raise ValueError("Each document chunk must have one vector.")

        points = []

        for chunk, vector in zip(chunks, vectors, strict=True):
            _validate_vector(vector, self.dimensions)

            points.append(
                PointStruct(
                    id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                    vector=list(vector),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "source_path": chunk.source_path,
                        "file_type": chunk.file_type,
                        "section_index": chunk.section_index,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                )
            )

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError("Failed to store document vectors.") from exc

        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
    ) -> tuple[RetrievedChunk, ...]:
        _validate_vector(query_vector, self.dimensions)

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=list(query_vector),
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError("Vector search failed.") from exc

        results = []

        for point in response.points:
            payload = point.payload or {}

            try:
                results.append(
                    RetrievedChunk(
                        chunk_id=payload["chunk_id"],
                        source_path=payload["source_path"],
                        file_type=payload["file_type"],
                        section_index=payload["section_index"],
                        chunk_index=payload["chunk_index"],
                        text=payload["text"],
                        score=point.score,
                    )
                )
            except (KeyError, ValueError) as exc:
                raise VectorStoreError(
                    "Retrieved point has invalid document metadata."
                ) from exc

        return tuple(results)

    def list_chunks(self, page_size: int = 100) -> tuple[DocumentChunk, ...]:
        if page_size <= 0:
            raise ValueError("Page size must be positive.")

        chunks = []
        offset = None

        while True:
            try:
                records, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=page_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception as exc:
                raise VectorStoreError(
                    "Failed to list stored document chunks."
                ) from exc

            for record in records:
                try:
                    chunks.append(DocumentChunk(**(record.payload or {})))
                except ValueError as exc:
                    raise VectorStoreError(
                        "Stored point has invalid document metadata."
                    ) from exc

            if next_offset is None:
                break

            offset = next_offset

        return tuple(chunks)

    def close(self) -> None:
        self.client.close()
