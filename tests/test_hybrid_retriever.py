import pytest

from procurement_invoice_intelligence.retrieval.hybrid_retriever import (
    HybridRetriever,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


class FakeRetriever:
    def __init__(self, results: tuple[RetrievedChunk, ...]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, limit: int = 5) -> tuple[RetrievedChunk, ...]:
        self.calls.append((query, limit))
        return self.results[:limit]


def make_chunk(chunk_id: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path=f"{chunk_id}.txt",
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text=f"Content for {chunk_id}",
        score=score,
    )


@pytest.fixture
def retrievers():
    semantic = FakeRetriever((make_chunk("a"), make_chunk("b")))
    lexical = FakeRetriever((make_chunk("b", 4.0), make_chunk("c", 3.0)))
    return semantic, lexical


def test_fuses_rankings_and_deduplicates_chunks(retrievers) -> None:
    semantic, lexical = retrievers
    results = HybridRetriever(semantic, lexical).retrieve("invoice")

    assert [chunk.chunk_id for chunk in results] == ["b", "a", "c"]
    assert results[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert results[1].score == pytest.approx(1 / 61)
    assert results[2].score == pytest.approx(1 / 62)


def test_candidate_pool_is_passed_to_both_retrievers(retrievers) -> None:
    semantic, lexical = retrievers
    HybridRetriever(semantic, lexical).retrieve("invoice", limit=1, candidate_pool=7)
    assert semantic.calls == [("invoice", 7)]
    assert lexical.calls == [("invoice", 7)]


def test_respects_result_limit(retrievers) -> None:
    semantic, lexical = retrievers
    results = HybridRetriever(semantic, lexical).retrieve("invoice", limit=2)
    assert len(results) == 2


def test_preserves_first_seen_chunk_metadata(retrievers) -> None:
    semantic, lexical = retrievers
    result = HybridRetriever(semantic, lexical).retrieve("invoice")[0]
    assert result.chunk_id == "b"
    assert result.source_path == "b.txt"
    assert result.text == "Content for b"


@pytest.mark.parametrize("query", ["", "   "])
def test_rejects_empty_query(retrievers, query: str) -> None:
    semantic, lexical = retrievers
    with pytest.raises(ValueError, match="Search query must not be empty"):
        HybridRetriever(semantic, lexical).retrieve(query)


@pytest.mark.parametrize("limit", [0, -1])
def test_rejects_nonpositive_limit(retrievers, limit: int) -> None:
    semantic, lexical = retrievers
    with pytest.raises(ValueError, match="Search limit must be positive"):
        HybridRetriever(semantic, lexical).retrieve("invoice", limit=limit)


@pytest.mark.parametrize("candidate_pool", [0, -1])
def test_rejects_nonpositive_candidate_pool(retrievers, candidate_pool: int) -> None:
    semantic, lexical = retrievers
    with pytest.raises(ValueError, match="Candidate pool must be positive"):
        HybridRetriever(semantic, lexical).retrieve(
            "invoice", candidate_pool=candidate_pool
        )


@pytest.mark.parametrize("rrf_k", [0, -1])
def test_rejects_nonpositive_rrf_constant(retrievers, rrf_k: int) -> None:
    semantic, lexical = retrievers
    with pytest.raises(ValueError, match="RRF constant must be positive"):
        HybridRetriever(semantic, lexical).retrieve("invoice", rrf_k=rrf_k)


def test_returns_empty_when_both_retrievers_return_no_results() -> None:
    hybrid = HybridRetriever(FakeRetriever(()), FakeRetriever(()))
    assert hybrid.retrieve("invoice") == ()
