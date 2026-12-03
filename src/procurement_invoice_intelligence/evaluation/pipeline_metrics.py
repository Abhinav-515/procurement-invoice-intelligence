import json
from collections.abc import Iterable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.agent import AgentRouter, AgentService, Route
from procurement_invoice_intelligence.evaluation.retrieval_metrics import (
    PolicyFact,
    is_relevant,
)
from procurement_invoice_intelligence.models import InvoiceRecord
from procurement_invoice_intelligence.rag import RAGResponse
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk

EXTRACTION_FIELDS = (
    "invoice_number",
    "vendor_name",
    "vendor_id",
    "invoice_date",
    "due_date",
    "currency",
    "line_item_count",
    "subtotal",
    "tax_total",
    "total",
)


class InvoiceTruth(BaseModel):
    """Ground-truth entry for one sample invoice."""

    model_config = ConfigDict(frozen=True)

    file: str
    invoice_number: str
    vendor_name: str
    vendor_id: str | None = None
    invoice_date: str
    due_date: str | None = None
    currency: str
    line_item_count: int
    subtotal: Decimal
    tax_total: Decimal
    total: Decimal
    expected_issue_codes: tuple[str, ...] = ()
    requires_processed_first: str | None = None


class InvoiceFieldResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    file: str
    matches: dict[str, bool]
    accuracy: float


class ExtractionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    invoice_count: int
    mean_field_accuracy: float
    exact_invoice_count: int
    invoices: tuple[InvoiceFieldResult, ...]


class RoutingCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    expected_route: Route


class RoutingMismatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    expected: Route
    actual: Route


class RoutingReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_count: int
    correct_count: int
    accuracy: float
    mismatches: tuple[RoutingMismatch, ...]


class CitationCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    fact_id: str
    applicable: bool
    all_citations_retrieved: bool
    cites_relevant_chunk: bool
    correct: bool | None


class CitationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    checked_count: int
    abstained_count: int
    correct_count: int
    accuracy: float | None
    checks: tuple[CitationCheck, ...]


def load_invoice_truth(path: str | Path) -> tuple[InvoiceTruth, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    return tuple(InvoiceTruth.model_validate(item) for item in data["invoices"])


def score_extraction(invoice: InvoiceRecord, truth: InvoiceTruth) -> InvoiceFieldResult:
    actual = {
        "invoice_number": invoice.invoice_number,
        "vendor_name": invoice.vendor_name,
        "vendor_id": invoice.vendor_id,
        "invoice_date": invoice.invoice_date.isoformat(),
        "due_date": invoice.due_date.isoformat() if invoice.due_date else None,
        "currency": invoice.currency,
        "line_item_count": len(invoice.line_items),
        "subtotal": invoice.subtotal,
        "tax_total": invoice.tax_total,
        "total": invoice.total,
    }
    matches = {name: actual[name] == getattr(truth, name) for name in EXTRACTION_FIELDS}

    return InvoiceFieldResult(
        file=truth.file,
        matches=matches,
        accuracy=sum(matches.values()) / len(matches),
    )


def evaluate_extraction(
    pairs: Sequence[tuple[InvoiceRecord, InvoiceTruth]],
) -> ExtractionReport:
    if not pairs:
        raise ValueError("At least one extracted invoice is required.")

    results = tuple(score_extraction(invoice, truth) for invoice, truth in pairs)

    return ExtractionReport(
        invoice_count=len(results),
        mean_field_accuracy=sum(r.accuracy for r in results) / len(results),
        exact_invoice_count=sum(1 for r in results if r.accuracy == 1.0),
        invoices=results,
    )


def evaluate_routing(
    router: AgentRouter,
    cases: Sequence[RoutingCase],
    known_vendors: Iterable[str] = (),
) -> RoutingReport:
    if not cases:
        raise ValueError("At least one routing case is required.")

    vendors = list(known_vendors)
    mismatches = []

    for case in cases:
        actual = router.route(case.question, vendors).route

        if actual is not case.expected_route:
            mismatches.append(
                RoutingMismatch(
                    question=case.question,
                    expected=case.expected_route,
                    actual=actual,
                )
            )

    correct = len(cases) - len(mismatches)

    return RoutingReport(
        case_count=len(cases),
        correct_count=correct,
        accuracy=correct / len(cases),
        mismatches=tuple(mismatches),
    )


def check_citations(
    response: RAGResponse,
    retrieved: Sequence[RetrievedChunk],
    fact: PolicyFact,
) -> CitationCheck:
    if response.abstained:
        return CitationCheck(
            fact_id=fact.id,
            applicable=False,
            all_citations_retrieved=True,
            cites_relevant_chunk=False,
            correct=None,
        )

    by_id = {chunk.chunk_id: chunk for chunk in retrieved}
    cited_ids = [citation.chunk_id for citation in response.citations]
    all_retrieved = bool(cited_ids) and all(cid in by_id for cid in cited_ids)
    cites_relevant = any(
        is_relevant(by_id[cid], fact) for cid in cited_ids if cid in by_id
    )

    return CitationCheck(
        fact_id=fact.id,
        applicable=True,
        all_citations_retrieved=all_retrieved,
        cites_relevant_chunk=cites_relevant,
        correct=all_retrieved and cites_relevant,
    )


def evaluate_citations(
    items: Sequence[tuple[RAGResponse, Sequence[RetrievedChunk], PolicyFact]],
) -> CitationReport:
    if not items:
        raise ValueError("At least one response is required.")

    checks = tuple(
        check_citations(response, retrieved, fact)
        for response, retrieved, fact in items
    )
    applicable = [check for check in checks if check.applicable]
    correct = sum(1 for check in applicable if check.correct)

    return CitationReport(
        checked_count=len(applicable),
        abstained_count=len(checks) - len(applicable),
        correct_count=correct,
        accuracy=correct / len(applicable) if applicable else None,
        checks=checks,
    )


class ToolExecutionCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    expected_route: Route
    expected_source: Literal["tool", "documents", "refusal"]
    expected_contains: tuple[str, ...] = ()


class ToolExecutionFailure(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    expected_route: Route
    actual_route: Route
    expected_source: str
    actual_source: str
    missing_substrings: tuple[str, ...] = ()


class ToolExecutionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_count: int
    correct_count: int
    accuracy: float
    failures: tuple[ToolExecutionFailure, ...]


def evaluate_tool_execution(
    agent: AgentService,
    cases: Sequence[ToolExecutionCase],
) -> ToolExecutionReport:
    if not cases:
        raise ValueError("At least one tool execution case is required.")

    failures: list[ToolExecutionFailure] = []

    for case in cases:
        response = agent.answer(case.question)
        lowered_message = response.message.casefold()
        missing = tuple(
            phrase
            for phrase in case.expected_contains
            if phrase.casefold() not in lowered_message
        )

        if (
            response.route is not case.expected_route
            or response.answer_source != case.expected_source
            or missing
        ):
            failures.append(
                ToolExecutionFailure(
                    question=case.question,
                    expected_route=case.expected_route,
                    actual_route=response.route,
                    expected_source=case.expected_source,
                    actual_source=response.answer_source,
                    missing_substrings=missing,
                )
            )

    correct = len(cases) - len(failures)

    return ToolExecutionReport(
        case_count=len(cases),
        correct_count=correct,
        accuracy=correct / len(cases),
        failures=tuple(failures),
    )
