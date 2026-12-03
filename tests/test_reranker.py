import pytest

from procurement_invoice_intelligence.retrieval.reranker import (
    CrossEncoderReranker,
    default_cross_score,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


def _chunk(chunk_id, text, score=0.5):
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path="policy.txt",
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text=text,
        score=score,
    )


def test_default_cross_score_prefers_phrase_match():
    query = "purchase order threshold"
    exact = default_cross_score(query, "The purchase order threshold is 500.")
    unrelated = default_cross_score(query, "Travel is booked online.")
    assert exact > unrelated


def test_lexical_fallback_reorders_by_relevance():
    chunks = [
        _chunk("a", "Travel is booked online.", score=0.9),
        _chunk("b", "A purchase order is required above 500 USD.", score=0.1),
    ]
    result = CrossEncoderReranker(base_weight=0.0).rerank(
        "purchase order required", chunks, limit=2
    )
    assert [c.chunk_id for c in result] == ["b", "a"]


def test_custom_score_fn_is_used_and_limit_applied():
    chunks = [_chunk("a", "x"), _chunk("b", "y"), _chunk("c", "z")]
    scores = {"x": 0.1, "y": 0.9, "z": 0.5}
    reranker = CrossEncoderReranker(
        score_fn=lambda q, docs: [scores[d] for d in docs], base_weight=0.0
    )
    result = reranker.rerank("query", chunks, limit=2)
    assert [c.chunk_id for c in result] == ["b", "c"]


def test_score_fn_length_mismatch_raises():
    reranker = CrossEncoderReranker(score_fn=lambda q, docs: [0.1])
    with pytest.raises(ValueError):
        reranker.rerank("q", [_chunk("a", "x"), _chunk("b", "y")], limit=2)


def test_validation_errors():
    with pytest.raises(ValueError):
        CrossEncoderReranker(base_weight=1.5)
    reranker = CrossEncoderReranker()
    with pytest.raises(ValueError):
        reranker.rerank(" ", [_chunk("a", "x")], limit=1)
    with pytest.raises(ValueError):
        reranker.rerank("q", [_chunk("a", "x")], limit=0)
    assert reranker.rerank("q", [], limit=1) == ()
