from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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


def make_tool_call(name: str, arguments: str):
    return SimpleNamespace(
        id="call_test_1",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeToolCallingClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return next(self.responses)


def make_completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_llm_tool_lookup_returns_tool_result(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            "lookup_invoice", '{"invoice_number":"INV-9999"}'
                        )
                    ],
                )
            ),
            make_completion(
                SimpleNamespace(
                    content="No stored invoice was found.",
                    tool_calls=None,
                )
            ),
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Look up invoice INV-9999")

    assert response is not None
    assert response.answer_source == "tool"
    assert response.message == "No stored invoice was found."
    assert response.data["tool_results"][0]["tool"] == "lookup_invoice"
    assert response.data["tool_results"][0]["result"]["found"] is False
    assert len(client.requests) == 2


def test_llm_tool_query_returns_tool_result(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content=None,
                    tool_calls=[make_tool_call("query_invoices", "{}")],
                )
            ),
            make_completion(
                SimpleNamespace(
                    content="The invoice search completed.",
                    tool_calls=None,
                )
            ),
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Search the stored invoice records")

    assert response is not None
    assert response.answer_source == "tool"
    assert response.data["tool_results"][0]["tool"] == "query_invoices"
    assert response.data["tool_results"][0]["result"]["matched_count"] == 7


def test_llm_tool_rejects_invalid_arguments(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            "lookup_invoice",
                            '{"invoice_number":"","unexpected":"value"}',
                        )
                    ],
                )
            ),
            make_completion(
                SimpleNamespace(
                    content="The invoice lookup arguments were invalid.",
                    tool_calls=None,
                )
            ),
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Look up an invoice")

    assert response is None
    tool_message = client.requests[1]["messages"][-1]
    assert '"error"' in tool_message["content"]


def test_llm_tool_rejects_unknown_tool(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content=None,
                    tool_calls=[make_tool_call("delete_invoice", "{}")],
                )
            ),
            make_completion(
                SimpleNamespace(
                    content="That operation is not permitted.",
                    tool_calls=None,
                )
            ),
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Search invoice records")

    assert response is None
    tool_message = client.requests[1]["messages"][-1]
    assert '"error"' in tool_message["content"]


def test_llm_tool_falls_back_when_model_requests_no_tool(
    tmp_path: Path,
) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content="A direct unsupported answer.",
                    tool_calls=None,
                )
            )
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("What is the payment policy?")

    assert response is None
    assert len(client.requests) == 1


def test_deterministic_refusal_prevents_llm_tool_calling(
    tmp_path: Path,
) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient([])
    service.llm_client = client
    service.model = "test-model"

    response = service.answer("Approve invoice INV-5501")

    assert response.route == Route.REFUSE
    assert response.answer_source == "refusal"
    assert client.requests == []


def test_stream_answer_uses_llm_tool_result(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            "lookup_invoice",
                            '{"invoice_number":"INV-9999"}',
                        )
                    ],
                )
            ),
            make_completion(
                SimpleNamespace(
                    content="No stored invoice was found.",
                    tool_calls=None,
                )
            ),
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    events = list(
        service.stream_answer(
            "Find the stored invoice record in the procurement database"
        )
    )

    assert [event.event for event in events] == ["route", "delta", "done"]
    assert events[0].route == Route.RETRIEVE
    assert events[1].delta == "No stored invoice was found."
    assert events[2].response is not None
    assert events[2].response.answer_source == "tool"
    assert events[2].response.data["tool_results"][0]["tool"] == "lookup_invoice"
    assert rag.calls == []


def test_stream_answer_falls_back_to_rag_when_no_tool_is_requested(
    tmp_path: Path,
) -> None:
    service, rag = build_service(tmp_path)
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content="No tool needed.",
                    tool_calls=None,
                )
            )
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    events = list(service.stream_answer("What is the payment policy?"))

    assert events[0].event == "route"
    assert events[-1].event == "done"
    assert events[-1].response is not None
    assert events[-1].response.answer_source == "documents"
    assert rag.calls == [("What is the payment policy?", 3)]


def test_llm_tool_falls_back_when_client_raises(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    client = FakeToolCallingClient([])
    create_mock = Mock(side_effect=RuntimeError("LLM unavailable"))
    client.chat.completions.create = create_mock
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Search stored invoice records")

    assert response is None
    create_mock.assert_called_once()


def test_llm_tool_returns_safe_error_when_execution_fails(
    tmp_path: Path,
) -> None:
    service, _ = build_service(tmp_path)
    service.lookup.by_invoice_number = Mock(
        side_effect=RuntimeError("Database unavailable")
    )
    client = FakeToolCallingClient(
        [
            make_completion(
                SimpleNamespace(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            "lookup_invoice",
                            '{"invoice_number":"INV-9999"}',
                        )
                    ],
                )
            ),
            make_completion(
                SimpleNamespace(
                    content="The invoice lookup could not be completed.",
                    tool_calls=None,
                )
            ),
        ]
    )
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Find the stored invoice record")

    assert response is None
    tool_message = client.requests[1]["messages"][-1]
    assert (
        '"error": "The requested read-only tool call failed."'
        in (tool_message["content"])
    )


def test_llm_tool_stops_after_three_completion_attempts(
    tmp_path: Path,
) -> None:
    service, _ = build_service(tmp_path)
    repeated_tool_call = make_completion(
        SimpleNamespace(
            content=None,
            tool_calls=[
                make_tool_call(
                    "lookup_invoice",
                    '{"invoice_number":"INV-9999"}',
                )
            ],
        )
    )
    client = FakeToolCallingClient([repeated_tool_call] * 3)
    service.llm_client = client
    service.model = "test-model"

    response = service._llm_tool_answer("Find the stored invoice record")

    assert response is None
    assert len(client.requests) == 3


def build_clean_invoice_service(tmp_path: Path):
    repository = InvoiceRepository(tmp_path / "clean-invoice.db")
    pipeline = build_pipeline(repository)
    pipeline.process(SAMPLES / "invoices" / "invoice_001_clean.txt")
    rag = FakeRAG()
    service = AgentService(repository=repository, rag=rag, top_k=3)
    return service, rag


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "What is the due date of invoice INV-2026-0001?",
            "2026-04-01",
        ),
        (
            "What is the total amount and due date of invoice INV-2026-0001?",
            "USD 440.00",
        ),
        (
            "What is the invoice date of INV-2026-0001?",
            "2026-03-02",
        ),
        (
            "What is the total amount of INV-2026-0001?",
            "USD 440",
        ),
        (
            "What is the subtotal of INV-2026-0001?",
            "USD 400",
        ),
        (
            "What is the tax amount of INV-2026-0001?",
            "USD 40",
        ),
    ],
)
def test_invoice_lookup_answers_specific_field_questions(
    tmp_path: Path, question: str, expected: str
) -> None:
    service, rag = build_clean_invoice_service(tmp_path)

    response = service.answer(question)

    assert response.route is Route.INVOICE_LOOKUP
    assert expected in response.message
    assert rag.calls == []


def test_invoice_lookup_preserves_generic_status_answer(tmp_path: Path) -> None:
    service, _ = build_clean_invoice_service(tmp_path)

    response = service.answer("What is the status of INV-2026-0001?")

    assert "passed validation with no issues" in response.message
