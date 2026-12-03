from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol

from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "which",
        "who",
        "with",
    }
)


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        limit: int,
    ) -> tuple[RetrievedChunk, ...]: ...


def _tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if token not in _STOPWORDS
    ]


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def default_cross_score(query: str, document_text: str) -> float:
    """Compute a deterministic cross-term, bigram, and exact-phrase score."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0

    doc_tokens = _tokenize(document_text)
    if not doc_tokens:
        return 0.0

    doc_set = set(doc_tokens)
    query_set = set(query_tokens)
    term_coverage = len(query_set & doc_set) / len(query_set)

    q_bigrams = _bigrams(query_tokens)
    d_bigrams = _bigrams(doc_tokens)
    bigram_coverage = (
        len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0
    )

    normalized_query = " ".join(query_tokens)
    normalized_doc = " ".join(doc_tokens)
    phrase_bonus = 0.25 if normalized_query in normalized_doc else 0.0

    return round(0.6 * term_coverage + 0.4 * bigram_coverage + phrase_bonus, 6)


def load_cross_encoder_scorer(
    model_name: str,
) -> Callable[[str, Sequence[str]], Sequence[float]]:
    """Load a real cross-encoder (sentence-transformers) as a ``score_fn``.

    Requires the optional ``rerank`` extra: ``pip install ".[rerank]"``.
    Raw logits are squashed through a sigmoid so they are comparable with the
    0-1 first-stage scores blended in ``CrossEncoderReranker``.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "A cross-encoder reranker model was configured but "
            "sentence-transformers is not installed. "
            'Install it with: pip install ".[rerank]"'
        ) from exc

    model = CrossEncoder(model_name)

    def score(query: str, documents: Sequence[str]) -> Sequence[float]:
        import math

        raw = model.predict([(query, doc) for doc in documents])
        return [1.0 / (1.0 + math.exp(-float(value))) for value in raw]

    return score


class CrossEncoderReranker:
    """Re-ranks chunks with a cross-encoder ``score_fn``.

    When no ``score_fn`` is supplied it falls back to a deterministic lexical
    scorer (term/bigram/phrase overlap). That fallback is NOT a neural
    cross-encoder; configure ``PII_RERANKER_MODEL`` to use a real one.
    """

    def __init__(
        self,
        score_fn: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        base_weight: float = 0.25,
    ) -> None:
        if not 0.0 <= base_weight <= 1.0:
            raise ValueError("base_weight must be between 0.0 and 1.0.")

        self.score_fn = score_fn
        self.base_weight = base_weight

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        limit: int,
    ) -> tuple[RetrievedChunk, ...]:
        if not query.strip():
            raise ValueError("Search query must not be empty.")
        if limit <= 0:
            raise ValueError("Search limit must be positive.")
        if not chunks:
            return ()

        if self.score_fn is not None:
            cross_scores = list(
                self.score_fn(query, [chunk.text for chunk in chunks])
            )
            if len(cross_scores) != len(chunks):
                raise ValueError(
                    "Reranker score_fn returned an unexpected number of scores."
                )
        else:
            cross_scores = [
                default_cross_score(query, chunk.text) for chunk in chunks
            ]

        scored = []
        for index, (chunk, cross_score) in enumerate(
            zip(chunks, cross_scores, strict=True)
        ):
            combined = (1.0 - self.base_weight) * float(cross_score) + (
                self.base_weight * float(chunk.score)
            )
            scored.append((combined, index, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))

        return tuple(
            chunk.model_copy(update={"score": score})
            for score, _, chunk in scored[:limit]
        )
