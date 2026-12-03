import pytest

from procurement_invoice_intelligence.evaluation import (
    PolicyFact,
    evaluate_retrieval,
    is_relevant,
    load_policy_facts,
    score_question,
)
from procurement_invoice_intelligence.ingestion import parse_document
from procurement_invoice_intelligence.ingestion.document_chunker import DocumentChunker
from procurement_invoice_intelligence.retrieval.bm25_retriever import BM25Retriever
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk
from tests.test_sample_fixtures import SAMPLES

FACT = PolicyFact(
    id="F1",
    question="What is the payment term?",
    answer_contains="net 30 days",
    source_file="invoice_handling_policy.txt",
)


def make_chunk(
    chunk_id: str,
    text: str = "Unrelated text.",
    source_path: str = "samples/policies/invoice_handling_policy.txt",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path=source_path,
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text=text,
        score=1.0,
    )


def good(chunk_id: str = "good") -> RetrievedChunk:
    return make_chunk(chunk_id, text="The standard term is net 30 days.")


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.limits: list[int] = []

    def retrieve(self, query: str, limit: int = 5) -> list[RetrievedChunk]:
        self.limits.append(limit)
        return self.chunks[:limit]


def test_relevant_chunk_at_rank_one() -> None:
    metrics = score_question(FACT, [good(), make_chunk("b"), make_chunk("c")], k=3)

    assert metrics.relevant_count == 1
    assert metrics.precision_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 1.0
    assert metrics.context_precision == 1.0


def test_relevant_chunk_at_rank_three() -> None:
    chunks = [make_chunk("a"), make_chunk("b"), good()]

    metrics = score_question(FACT, chunks, k=3)

    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == pytest.approx(1 / 3)
    assert metrics.context_precision == pytest.approx(1 / 3)


def test_two_relevant_chunks_use_rank_weighted_context_precision() -> None:
    chunks = [good("g1"), make_chunk("b"), good("g2")]

    metrics = score_question(FACT, chunks, k=3)

    assert metrics.relevant_count == 2
    assert metrics.precision_at_k == pytest.approx(2 / 3)
    assert metrics.context_precision == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_no_relevant_chunk_scores_zero() -> None:
    metrics = score_question(FACT, [make_chunk("a"), make_chunk("b")], k=2)

    assert metrics.relevant_count == 0
    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank == 0.0
    assert metrics.context_precision == 0.0


def test_relevant_chunk_below_cutoff_is_ignored() -> None:
    chunks = [make_chunk("a"), make_chunk("b"), make_chunk("c"), good()]

    metrics = score_question(FACT, chunks, k=3)

    assert metrics.recall_at_k == 0.0
    assert metrics.retrieved_count == 3


def test_right_phrase_in_wrong_file_is_not_relevant() -> None:
    chunk = make_chunk(
        "x",
        text="The standard term is net 30 days.",
        source_path="samples/policies/procurement_policy.txt",
    )

    assert is_relevant(chunk, FACT) is False


def test_matching_ignores_case_and_whitespace() -> None:
    chunk = make_chunk("x", text="Terms:\r\n  NET   30\n days apply.")

    assert is_relevant(chunk, FACT) is True


def test_matching_handles_windows_paths() -> None:
    chunk = make_chunk(
        "x",
        text="net 30 days",
        source_path="C:\\data\\Policies\\Invoice_Handling_Policy.txt",
    )

    assert is_relevant(chunk, FACT) is True


def test_report_averages_questions_and_passes_k_to_retriever() -> None:
    other = PolicyFact(
        id="F2",
        question="Unanswerable question?",
        answer_contains="never appears",
        source_file="procurement_policy.txt",
    )
    retriever = FakeRetriever([good(), make_chunk("b")])

    report = evaluate_retrieval(retriever, [FACT, other], k=2)

    assert retriever.limits == [2, 2]
    assert report.question_count == 2
    assert report.mean_recall_at_k == pytest.approx(0.5)
    assert report.mean_precision_at_k == pytest.approx(0.25)
    assert report.mean_reciprocal_rank == pytest.approx(0.5)
    assert [q.fact_id for q in report.questions] == ["F1", "F2"]


@pytest.mark.parametrize("k", [0, -1])
def test_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval(FakeRetriever([]), [FACT], k=k)


def test_rejects_empty_fact_list() -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval(FakeRetriever([]), [], k=3)


def test_loads_ground_truth_policy_facts() -> None:
    facts = load_policy_facts(SAMPLES / "expected_results.json")

    assert len(facts) == 11
    assert facts[0].id == "P01"
    assert facts[0].source_file == "procurement_policy.txt"


def test_bm25_over_sample_policies_gives_valid_metrics() -> None:
    chunker = DocumentChunker()
    chunks = []

    for path in sorted((SAMPLES / "policies").glob("*.txt")):
        chunks.extend(chunker.chunk(parse_document(path)))

    facts = load_policy_facts(SAMPLES / "expected_results.json")
    report = evaluate_retrieval(BM25Retriever(chunks), facts, k=5)

    assert report.question_count == 11
    assert 0.0 <= report.mean_precision_at_k <= 1.0
    assert 0.0 <= report.mean_context_precision <= 1.0
    assert report.mean_recall_at_k >= 0.5
