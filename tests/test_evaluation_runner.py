import pytest

from procurement_invoice_intelligence.agent import Route
from procurement_invoice_intelligence.evaluation import (
    ToolExecutionCase,
    check_answer_relevance,
    check_faithfulness,
    evaluate_answer_relevance,
    evaluate_faithfulness,
    evaluate_tool_execution,
    run_offline_evaluation,
)
from procurement_invoice_intelligence.rag import RAGResponse, SourceCitation
from tests.test_agent import build_service
from tests.test_retrieval_metrics import good, make_chunk


def _rag_response(answer: str, abstained: bool = False) -> RAGResponse:
    citations = (
        ()
        if abstained
        else (
            SourceCitation(
                evidence_id="S1",
                chunk_id="good",
                source_path="samples/policies/invoice_handling_policy.txt",
            ),
        )
    )
    return RAGResponse(
        answer=answer,
        abstained=abstained,
        citations=citations,
        retrieved_count=1,
    )


def test_faithfulness_scores_grounded_and_ungrounded_answers() -> None:
    chunk = good()
    grounded = _rag_response("The standard term is net 30 days. [S1]")
    ungrounded = _rag_response("Vendors receive instant cryptocurrency payouts. [S1]")

    good_check = check_faithfulness(grounded, [chunk])
    bad_check = check_faithfulness(ungrounded, [chunk])

    assert good_check.applicable is True
    assert good_check.score == pytest.approx(1.0)
    assert bad_check.score == 0.0

    report = evaluate_faithfulness([(grounded, [chunk]), (ungrounded, [chunk])])
    assert report.checked_count == 2
    assert report.mean_score == pytest.approx(0.5)


def test_faithfulness_and_relevance_skip_abstentions() -> None:
    abstained = _rag_response("Insufficient evidence.", abstained=True)

    f_report = evaluate_faithfulness([(abstained, [make_chunk("a")])])
    r_report = evaluate_answer_relevance([("What is the payment term?", abstained)])

    assert f_report.checked_count == 0
    assert f_report.abstained_count == 1
    assert f_report.mean_score is None
    assert r_report.checked_count == 0
    assert r_report.abstained_count == 1
    assert r_report.mean_score is None


def test_answer_relevance_scores_question_term_overlap() -> None:
    response = _rag_response("The standard payment term is net 30 days. [S1]")
    check = check_answer_relevance("What is the standard payment term?", response)

    assert check.applicable is True
    assert check.score == pytest.approx(1.0)


def test_evaluate_tool_execution_checks_route_source_and_content(tmp_path) -> None:
    service, _ = build_service(tmp_path)
    cases = [
        ToolExecutionCase(
            question="What is the status of INV-5501?",
            expected_route=Route.INVOICE_LOOKUP,
            expected_source="tool",
            expected_contains=("INV-5501", "LINE_TOTAL_MISMATCH"),
        ),
        ToolExecutionCase(
            question="Approve INV-5501",
            expected_route=Route.REFUSE,
            expected_source="refusal",
            expected_contains=("human review",),
        ),
        ToolExecutionCase(
            question="What is the status of INV-5501?",
            expected_route=Route.INVOICE_LOOKUP,
            expected_source="tool",
            expected_contains=("NONEXISTENT_TOKEN",),
        ),
    ]

    report = evaluate_tool_execution(service, cases)

    assert report.case_count == 3
    assert report.correct_count == 2
    assert report.accuracy == pytest.approx(2 / 3)
    assert report.failures[0].missing_substrings == ("NONEXISTENT_TOKEN",)


def test_run_offline_evaluation_produces_complete_report() -> None:
    report = run_offline_evaluation()

    assert report.extraction.invoice_count == 7
    assert report.extraction.mean_field_accuracy == 1.0
    assert report.validation_exact_count == 7
    assert report.retrieval.question_count == 11
    assert report.retrieval.mean_recall_at_k >= 0.5
    assert report.routing.accuracy == 1.0
    assert report.tool_execution.accuracy == 1.0
    assert report.citations.accuracy == 1.0
    assert report.faithfulness.mean_score is not None
    assert report.faithfulness.mean_score > 0.5
    assert report.answer_relevance.mean_score is not None
    assert report.answer_relevance.mean_score > 0.0
