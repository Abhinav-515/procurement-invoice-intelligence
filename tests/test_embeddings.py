from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from procurement_invoice_intelligence.retrieval import (
    EmbeddingClient,
    EmbeddingError,
)


def make_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=vector)
            for index, vector in enumerate(vectors)
        ]
    )


def make_client(response=None, error=None) -> Mock:
    client = Mock()

    if error is not None:
        client.embeddings.create.side_effect = error
    else:
        client.embeddings.create.return_value = response

    return client


def test_embeds_single_text() -> None:
    client = make_client(make_response([[0.1, 0.2, 0.3]]))
    embedder = EmbeddingClient(client, "test-embedding", 3)

    vector = embedder.embed("Procurement policy")

    assert vector == (0.1, 0.2, 0.3)
    client.embeddings.create.assert_called_once_with(
        model="test-embedding",
        input=["Procurement policy"],
    )


def test_embeds_multiple_texts() -> None:
    client = make_client(make_response([[0.1, 0.2], [0.3, 0.4]]))
    embedder = EmbeddingClient(client, "test-embedding", 2)

    result = embedder.embed_many(["First policy", "Second policy"])

    assert result.model == "test-embedding"
    assert result.dimensions == 2
    assert result.vectors == ((0.1, 0.2), (0.3, 0.4))


def test_orders_vectors_by_response_index() -> None:
    response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.3, 0.4]),
            SimpleNamespace(index=0, embedding=[0.1, 0.2]),
        ]
    )
    embedder = EmbeddingClient(make_client(response), "test-model", 2)

    result = embedder.embed_many(["First", "Second"])

    assert result.vectors == ((0.1, 0.2), (0.3, 0.4))


@pytest.mark.parametrize("texts", [[], [""], ["   "]])
def test_rejects_empty_inputs(texts: list[str]) -> None:
    embedder = EmbeddingClient(make_client(), "test-model", 2)

    with pytest.raises(ValueError):
        embedder.embed_many(texts)


def test_rejects_wrong_vector_dimensions() -> None:
    client = make_client(make_response([[0.1, 0.2]]))
    embedder = EmbeddingClient(client, "test-model", 3)

    with pytest.raises(EmbeddingError, match="dimensions"):
        embedder.embed_many(["Policy text"])


def test_wraps_embedding_service_errors() -> None:
    client = make_client(error=RuntimeError("connection failed"))
    embedder = EmbeddingClient(client, "test-model", 2)

    with pytest.raises(EmbeddingError, match="request failed"):
        embedder.embed("Policy text")


def test_rejects_empty_model_name() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        EmbeddingClient(make_client(), " ", 2)


def test_rejects_non_positive_dimensions() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        EmbeddingClient(make_client(), "test-model", 0)


def test_rejects_unexpected_vector_count() -> None:
    client = make_client(make_response([[0.1, 0.2]]))
    embedder = EmbeddingClient(client, "test-model", 2)

    with pytest.raises(EmbeddingError, match="unexpected number"):
        embedder.embed_many(["First", "Second"])
