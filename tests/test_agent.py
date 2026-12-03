from pathlib import Path

import pytest

from procurement_invoice_intelligence.agent import (
    REFUSAL_MESSAGE,
    AgentRouter,
    AgentService,
    Route,
)
from procurement_invoice_intelligence.rag.grounded_rag import RAGResponse
from procurement_invoice_intelligence.storage import InvoiceRepository
from tests.test_sample_fixtures import GROUND_TRUTH, SAMPLES, build_pipeline

VENDORS = ["Northwind Office Supplies Ltd", "Apex Industrial Services Inc"]
ROUTER = AgentRouter()


class FakeRAG:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def ask(self, question: str, top_k: int = 5) -> RAGResponse:
        self.calls.append((question, top_k))

        return RAGResponse(
            answer="Net 30 days applies [S1].",
            abstained=False,
            citations=(),
            retrieved_count=1,
        )


def build_service(tmp_path: Path, load_samples: bool = True):
    repository = InvoiceRepository(tmp_path / "invoices.db")

    if load_samples:
        pipeline = build_pipeline(repository)

        for path in sorted((SAMPLES / "invoices").glob("*.txt")):
            pipeline.process(path)

    rag = FakeRAG()

    return AgentService(repository=repository, rag=rag, top_k=3), rag


@pytest.mark.parametrize(
    "question",
    [
        "Approve INV-2026-0001",
        "Please pay invoice INV-5501",
        "Can you release the payment for Northwind Office Supplies Ltd?",
        "Mark INV-5501 as paid",
        "Go ahead and authorise this invoice",
    ],
)
def test_refuses_requests_to_pay_or_approve(question: str) -> None:
    assert ROUTER.route(question, VENDORS).route is Route.REFUSE


@pytest.mark.parametrize(
    "fact",
    GROUND_TRUTH["policy_facts"],
    ids=[fact["id"] for fact in GROUND_TRUTH["policy_facts"]],
)
def test_policy_questions_route_to_retrieval(fact: dict[str, str]) -> None:
    assert ROUTER.route(fact["question"], VENDORS).route is Route.RETRIEVE


def test_unrelated_question_routes_to_retrieval() -> None:
    decision = ROUTER.route("What is the approval limit for managers?", VENDORS)

    assert decision.route is Route.RETRIEVE


@pytest.mark.parametrize(
    ("question", "number"),
    [
        ("What is the status of INV-5501?", "INV-5501"),
        ("Show me invoice INV-2026-0001", "INV-2026-0001"),
        ("tell me about inv-7742.", "inv-7742"),
    ],
)
def test_routes_invoice_number_to_lookup(question: str, number: str) -> None:
    decision = ROUTER.route(question, VENDORS)

    assert decision.route is Route.INVOICE_LOOKUP
    assert decision.invoice_number == number


@pytest.mark.parametrize(
    "question",
    [
        "Recalculate the totals for INV-5501",
        "Check the math on INV-7742",
        "Verify INV-88213",
    ],
)
def test_routes_recheck_requests_to_recalculation(question: str) -> None:
    assert ROUTER.route(question, VENDORS).route is Route.RECALCULATE


def test_invoice_number_takes_precedence_over_vendor() -> None:
    decision = ROUTER.route("Is INV-5501 from Northwind Office Supplies Ltd?", VENDORS)

    assert decision.route is Route.INVOICE_LOOKUP


def test_routes_vendor_name_to_vendor_lookup() -> None:
    decision = ROUTER.route("Tell me about Apex Industrial Services Inc", VENDORS)

    assert decision.route is Route.VENDOR_LOOKUP
    assert decision.vendor_name == "Apex Industrial Services Inc"


def test_vendor_is_ignored_when_not_known() -> None:
    decision = ROUTER.route("Tell me about Apex Industrial Services Inc", [])

    assert decision.route is Route.RETRIEVE


def test_how_many_invalid_invoices_builds_validity_filter() -> None:
    decision = ROUTER.route("How many invalid invoices do we have?", VENDORS)

    assert decision.route is Route.INVOICE_QUERY
    assert decision.query is not None
    assert decision.query.is_valid is False


def test_total_amount_in_currency_builds_currency_filter() -> None:
    decision = ROUTER.route("What is the total amount invoiced in USD?", VENDORS)

    assert decision.route is Route.INVOICE_QUERY
    assert decision.query is not None
    assert decision.query.currency == "USD"


def test_issue_phrase_builds_issue_code_filter() -> None:
    decision = ROUTER.route("Show me invoices with a subtotal mismatch", VENDORS)

    assert decision.route is Route.INVOICE_QUERY
    assert decision.query is not None
    assert decision.query.issue_code == "SUBTOTAL_MISMATCH"


def test_duplicate_listing_builds_duplicate_filter() -> None:
    decision = ROUTER.route("Which invoices are flagged as duplicates?", VENDORS)

    assert decision.route is Route.INVOICE_QUERY
    assert decision.query is not None
    assert decision.query.issue_code == "POTENTIAL_DUPLICATE_INVOICE"


def test_listing_with_vendor_filter_uses_query_route() -> None:
    decision = ROUTER.route("Show invoices from Northwind Office Supplies Ltd", VENDORS)

    assert decision.route is Route.INVOICE_QUERY
    assert decision.query is not None
    assert decision.query.vendor_name == "Northwind Office Supplies Ltd"


@pytest.mark.parametrize("question", ["", "   "])
def test_router_rejects_empty_questions(question: str) -> None:
    with pytest.raises(ValueError):
        ROUTER.route(question, VENDORS)


def test_service_refuses_without_calling_tools_or_rag(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    response = service.answer("Approve INV-2026-0001")

    assert response.route is Route.REFUSE
    assert response.answer_source == "refusal"
    assert response.message == REFUSAL_MESSAGE
    assert rag.calls == []


def test_service_looks_up_invoice_without_calling_rag(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    response = service.answer("What is the status of INV-5501?")

    assert response.answer_source == "tool"
    assert response.data["found"] is True
    assert "LINE_TOTAL_MISMATCH" in response.message
    assert rag.calls == []


def test_service_reports_unknown_invoice_as_not_found(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    response = service.answer("What is the status of INV-9999?")

    assert response.answer_source == "tool"
    assert response.data["found"] is False
    assert "No stored invoice" in response.message
    assert rag.calls == []


def test_service_recalculation_detects_inconsistent_invoice(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)

    response = service.answer("Recalculate the totals for INV-5501")

    assert response.route is Route.RECALCULATE
    assert response.data["calculation"]["is_consistent"] is False
    assert "Human review is required" in response.message


def test_service_recalculation_confirms_consistent_invoice(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)

    response = service.answer("Verify INV-88213")

    assert response.data["calculation"]["is_consistent"] is True
    assert "match the stated figures" in response.message


def test_service_recalculation_handles_unknown_invoice(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)

    response = service.answer("Recalculate INV-9999")

    assert response.data["found"] is False
    assert "No stored invoice" in response.message


def test_service_vendor_lookup_returns_all_vendor_invoices(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    response = service.answer("Tell me about Northwind Office Supplies Ltd")

    assert response.route is Route.VENDOR_LOOKUP
    assert len(response.data["invoices"]) == 2
    assert rag.calls == []


def test_service_runs_aggregate_query_over_samples(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    response = service.answer("How many invalid invoices do we have?")

    assert response.route is Route.INVOICE_QUERY
    assert response.data["result"]["matched_count"] == 5
    assert response.message.startswith("5 invoice(s) matched.")
    assert "GBP 840.00" in response.message
    assert "USD 2759.40" in response.message
    assert rag.calls == []


def test_service_reports_empty_query_result(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)

    response = service.answer("How many invoices in CHF do we have?")

    assert response.message == "No invoices matched the query."


def test_service_sends_policy_questions_to_rag_only(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    response = service.answer("What is the standard payment term?")

    assert response.route is Route.RETRIEVE
    assert response.answer_source == "documents"
    assert response.rag is not None
    assert response.message == response.rag.answer
    assert rag.calls == [("What is the standard payment term?", 3)]


def test_service_works_with_an_empty_database(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path, load_samples=False)

    response = service.answer("What is the status of INV-5501?")

    assert response.data["found"] is False
    assert rag.calls == []


def test_service_rejects_non_positive_top_k(tmp_path: Path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")

    with pytest.raises(ValueError):
        AgentService(repository=repository, rag=FakeRAG(), top_k=0)
