from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field


class EmbeddingError(Exception):
    """Raised when text embedding fails."""


class EmbeddingResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    dimensions: int = Field(gt=0)
    vectors: tuple[tuple[float, ...], ...]


class EmbeddingClient:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        dimensions: int,
    ) -> None:
        if not model.strip():
            raise ValueError("Embedding model must not be empty.")

        if dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive.")

        self.client = client
        self.model = model
        self.dimensions = dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        results = self.embed_many([text])
        return results.vectors[0]

    def embed_many(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            raise ValueError("At least one text is required.")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts must not be empty.")

        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts,
            )
        except Exception as exc:
            raise EmbeddingError("Embedding service request failed.") from exc

        data = sorted(response.data, key=lambda item: item.index)

        if len(data) != len(texts):
            raise EmbeddingError(
                "Embedding service returned an unexpected number of vectors."
            )

        vectors = tuple(tuple(item.embedding) for item in data)

        if any(len(vector) != self.dimensions for vector in vectors):
            raise EmbeddingError(f"Expected embedding dimensions {self.dimensions}.")

        return EmbeddingResult(
            model=self.model,
            dimensions=self.dimensions,
            vectors=vectors,
        )
