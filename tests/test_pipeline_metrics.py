from decimal import Decimal

import pytest

from procurement_invoice_intelligence.agent import AgentRouter, Route
from procurement_invoice_intelligence.evaluation import (
    RoutingCase,
    check_citations,
    evaluate_citations,
    evaluate_extraction,
    evaluate_routing,
    load_invoice_truth,
    load_policy_facts,
    score_extraction,
)
from procurement_invoice_intelligence.rag import RAGResponse, SourceCitation
from tests.test_retrieval_metrics import FACT, good, make_chunk
from tests.test_sample_fixtures import SAMPLES, build_pipeline

TRUTHS = load_invoice_truth(SAMPLES / "expected_results.json")
VENDORS = ["Northwind Office Supplies Ltd", "Apex Industrial Services Inc"]


def extract_all() -> list:
    pipeline = build_pipeline()

    return [
        (pipeline.process(SAMPLES / "invoices" / truth.file).invoice, truth)
        for truth in TRUTHS
    ]


def make_response(
    chunk_ids: tuple[str, ...] = (),
    abstained: bool = False,
) -> RAGResponse:
    return RAGResponse(
        answer="Net 30 days applies.",
        abstained=abstained,
        citations=tuple(
            SourceCitation(
                evidence_id=f"S{index}",
                chunk_id=chunk_id,
                source_path="samples/policies/invoice_handling_policy.txt",
            )
            for index, chunk_id in enumerate(chunk_ids, start=1)
        ),
        retrieved_count=len(chunk_ids),
    )


def test_loads_invoice_ground_truth() -> None:
    assert len(TRUTHS) == 7
    assert TRUTHS[0].file == "invoice_001_clean.txt"
    assert TRUTHS[0].total == Decimal("440.00")


def test_extraction_over_all_sample_invoices_is_perfect() -> None:
    report = evaluate_extraction(extract_all())

    assert report.invoice_count == 7
    assert report.exact_invoice_count == 7
    assert report.mean_field_accuracy == 1.0


def test_wrong_vendor_name_costs_one_field() -> None:
    invoice, truth = extract_all()[0]
    wrong = invoice.model_copy(update={"vendor_name": "Someone Else"})

    result = score_extraction(wrong, truth)

    assert result.matches["vendor_name"] is False
    assert result.accuracy == pytest.approx(0.9)


def test_one_cent_difference_in_total_is_a_mismatch() -> None:
    invoice, truth = extract_all()[0]
    wrong = invoice.model_copy(update={"total": invoice.total + Decimal("0.01")})

    result = score_extraction(wrong, truth)

    assert result.matches["total"] is False
    assert result.matches["subtotal"] is True


def test_extraction_report_averages_across_invoices() -> None:
    pairs = extract_all()
    invoice, truth = pairs[0]
    pairs[0] = (invoice.model_copy(update={"currency": "XXX"}), truth)

    report = evaluate_extraction(pairs)

    assert report.exact_invoice_count == 6
    assert report.mean_field_accuracy == pytest.approx((0.9 + 6) / 7)


def test_extraction_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        evaluate_extraction([])


def test_routing_accuracy_over_policy_questions_and_tool_questions() -> None:
    facts = load_policy_facts(SAMPLES / "expected_results.json")
    cases = [
        RoutingCase(question=f.question, expected_route=Route.RETRIEVE) for f in facts
    ]
    cases += [
        RoutingCase(question="Approve INV-5501", expected_route=Route.REFUSE),
        RoutingCase(
            question="What is the status of INV-5501?",
            expected_route=Route.INVOICE_LOOKUP,
        ),
        RoutingCase(
            question="How many invalid invoices do we have?",
            expected_route=Route.INVOICE_QUERY,
        ),
    ]

    report = evaluate_routing(AgentRouter(), cases, VENDORS)

    assert report.case_count == 14
    assert report.accuracy == 1.0
    assert report.mismatches == ()


def test_routing_reports_mismatches() -> None:
    cases = [
        RoutingCase(question="Approve INV-5501", expected_route=Route.REFUSE),
        RoutingCase(question="Approve INV-5501", expected_route=Route.RETRIEVE),
    ]

    report = evaluate_routing(AgentRouter(), cases)

    assert report.correct_count == 1
    assert report.accuracy == pytest.approx(0.5)
    assert report.mismatches[0].expected is Route.RETRIEVE
    assert report.mismatches[0].actual is Route.REFUSE


def test_routing_rejects_empty_cases() -> None:
    with pytest.raises(ValueError):
        evaluate_routing(AgentRouter(), [])


def test_citation_to_relevant_retrieved_chunk_is_correct() -> None:
    check = check_citations(make_response(("good",)), [good(), make_chunk("b")], FACT)

    assert check.applicable is True
    assert check.correct is True


def test_citation_to_unretrieved_chunk_is_incorrect() -> None:
    check = check_citations(make_response(("ghost",)), [good()], FACT)

    assert check.all_citations_retrieved is False
    assert check.correct is False


def test_citation_to_irrelevant_chunk_is_incorrect() -> None:
    check = check_citations(make_response(("b",)), [good(), make_chunk("b")], FACT)

    assert check.all_citations_retrieved is True
    assert check.cites_relevant_chunk is False
    assert check.correct is False


def test_answer_without_citations_is_incorrect() -> None:
    check = check_citations(make_response(()), [good()], FACT)

    assert check.applicable is True
    assert check.correct is False


def test_abstained_response_is_not_applicable() -> None:
    check = check_citations(make_response((), abstained=True), [good()], FACT)

    assert check.applicable is False
    assert check.correct is None


def test_citation_report_excludes_abstentions_from_accuracy() -> None:
    items = [
        (make_response(("good",)), [good()], FACT),
        (make_response(("ghost",)), [good()], FACT),
        (make_response((), abstained=True), [good()], FACT),
    ]

    report = evaluate_citations(items)

    assert report.checked_count == 2
    assert report.abstained_count == 1
    assert report.correct_count == 1
    assert report.accuracy == pytest.approx(0.5)


def test_citation_report_accuracy_is_none_when_all_abstain() -> None:
    report = evaluate_citations([(make_response((), abstained=True), [], FACT)])

    assert report.accuracy is None


def test_citation_report_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        evaluate_citations([])
