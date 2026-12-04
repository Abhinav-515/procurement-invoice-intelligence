from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Iterator, Sequence
from typing import Any, Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from procurement_invoice_intelligence.agent.router import (
    _INVOICE_NUMBER,
    AgentRouter,
    Route,
    RouteDecision,
    _find_vendor,
)
from procurement_invoice_intelligence.logging_utils import get_logger, log_event
from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.rag.grounded_rag import RAGResponse
from procurement_invoice_intelligence.storage import InvoiceRepository
from procurement_invoice_intelligence.storage.conversation_store import (
    ConversationTurn,
)
from procurement_invoice_intelligence.tools import (
    FinancialCalculatorTool,
    InvoiceLookupTool,
    InvoiceQuery,
    InvoiceQueryTool,
)

_LOGGER = get_logger(__name__)

REFUSAL_MESSAGE = (
    "I cannot pay, approve or release invoices. Those decisions require human "
    "review. I can look up the invoice, recheck its arithmetic or show its "
    "validation issues for the reviewer."
)

_INVOICE_PRONOUN_CUE = re.compile(
    r"\b(?:it|its|that invoice|this invoice|the invoice|same invoice)\b",
    re.IGNORECASE,
)
_VENDOR_PRONOUN_CUE = re.compile(
    r"\b(?:that vendor|this vendor|the vendor|same vendor|them|their)\b",
    re.IGNORECASE,
)


class AgentResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    route: Route
    answer_source: Literal["tool", "documents", "refusal"]
    message: str
    data: dict[str, Any] | None = None
    rag: RAGResponse | None = None


class AgentStreamEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event: Literal["route", "delta", "done"]
    route: Route | None = None
    delta: str | None = None
    response: AgentResponse | None = None


def _require[T](value: T | None, name: str) -> T:
    if value is None:
        raise ValueError(f"Route decision is missing {name}.")

    return value


def _describe_validation(result: InvoiceProcessingResult) -> str:
    validation = result.validation

    if validation.is_valid:
        return "passed validation with no issues"

    codes = ", ".join(issue.code for issue in validation.issues)

    return f"has validation issues: {codes}"


def _accepts_history(callable_obj: Any) -> bool:
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False

    return "history" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _resolve_contextual_question(
    question: str,
    history: Sequence[ConversationTurn],
    known_vendors: Sequence[str],
) -> str:
    if not history:
        return question

    has_invoice = bool(_INVOICE_NUMBER.search(question))
    has_vendor = _find_vendor(question, known_vendors) is not None

    if not has_invoice and _INVOICE_PRONOUN_CUE.search(question):
        for turn in reversed(history):
            if turn.invoice_number:
                return f"{question} {turn.invoice_number}"
            match = _INVOICE_NUMBER.search(turn.content)
            if match:
                return f"{question} {match.group(0).rstrip('-')}"

    if not has_vendor and _VENDOR_PRONOUN_CUE.search(question):
        for turn in reversed(history):
            if turn.vendor_name:
                return f"{question} {turn.vendor_name}"
            vendor = _find_vendor(turn.content, known_vendors)
            if vendor:
                return f"{question} {vendor}"

    return question


class InvoiceLookupArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    invoice_number: str = Field(min_length=1)


class InvoiceQueryArguments(InvoiceQuery):
    pass


class AgentService:
    def __init__(
        self,
        repository: InvoiceRepository,
        rag: Any,
        router: AgentRouter | None = None,
        top_k: int = 5,
        llm_client: OpenAI | None = None,
        model: str | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        self.repository = repository
        self.rag = rag
        self.llm_client = llm_client
        self.model = model
        self.router = router or AgentRouter()
        self.top_k = top_k
        self.lookup = InvoiceLookupTool(repository)
        self.query_tool = InvoiceQueryTool(repository)
        self.calculator = FinancialCalculatorTool()

    def _known_vendors(self) -> list[str]:
        return sorted({item.invoice.vendor_name for item in self.repository.list_all()})

    def _route_question(
        self,
        question: str,
        history: Sequence[ConversationTurn] = (),
    ) -> RouteDecision:
        vendors = self._known_vendors()
        resolved = _resolve_contextual_question(question, history, vendors)
        return self.router.route(resolved, vendors)

    def answer(
        self,
        question: str,
        history: Sequence[ConversationTurn] = (),
    ) -> AgentResponse:
        decision = self._route_question(question, history)
        log_event(
            _LOGGER,
            logging.INFO,
            "agent_routed",
            route=str(decision.route),
            invoice_number=decision.invoice_number,
            vendor_name=decision.vendor_name,
        )

        match decision.route:
            case Route.REFUSE:
                return AgentResponse(
                    route=decision.route,
                    answer_source="refusal",
                    message=REFUSAL_MESSAGE,
                )
            case Route.INVOICE_LOOKUP:
                return self._invoice_lookup(decision, question)
            case Route.RECALCULATE:
                return self._recalculate(decision)
            case Route.VENDOR_LOOKUP:
                return self._vendor_lookup(decision)
            case Route.INVOICE_QUERY:
                return self._invoice_query(decision)
            case _:
                planned = self._llm_tool_answer(question)
                if planned is not None:
                    return planned
                return self._retrieve(question, history)

    def stream_answer(
        self,
        question: str,
        history: Sequence[ConversationTurn] = (),
    ) -> Iterator[AgentStreamEvent]:
        decision = self._route_question(question, history)
        log_event(
            _LOGGER,
            logging.INFO,
            "agent_stream_routed",
            route=str(decision.route),
            invoice_number=decision.invoice_number,
            vendor_name=decision.vendor_name,
        )
        yield AgentStreamEvent(event="route", route=decision.route)

        if decision.route is Route.RETRIEVE:
            planned = self._llm_tool_answer(question)
            if planned is not None:
                yield AgentStreamEvent(event="delta", delta=planned.message)
                yield AgentStreamEvent(
                    event="done",
                    route=decision.route,
                    response=planned,
                )
                return

        if decision.route is Route.RETRIEVE and hasattr(self.rag, "stream_ask"):
            stream_fn = self.rag.stream_ask
            if history and _accepts_history(stream_fn):
                rag_stream = stream_fn(
                    question=question,
                    top_k=self.top_k,
                    history=history,
                )
            else:
                rag_stream = stream_fn(question=question, top_k=self.top_k)

            final_rag: RAGResponse | None = None
            for event in rag_stream:
                if event.event == "delta" and event.delta:
                    yield AgentStreamEvent(event="delta", delta=event.delta)
                elif event.event == "done" and event.response is not None:
                    final_rag = event.response

            if final_rag is None:
                raise RuntimeError("RAG stream ended without a final response.")

            response = AgentResponse(
                route=Route.RETRIEVE,
                answer_source="documents",
                message=final_rag.answer,
                rag=final_rag,
            )
            yield AgentStreamEvent(
                event="done",
                route=decision.route,
                response=response,
            )
            return

        match decision.route:
            case Route.REFUSE:
                response = AgentResponse(
                    route=decision.route,
                    answer_source="refusal",
                    message=REFUSAL_MESSAGE,
                )
            case Route.INVOICE_LOOKUP:
                response = self._invoice_lookup(decision, question)
            case Route.RECALCULATE:
                response = self._recalculate(decision)
            case Route.VENDOR_LOOKUP:
                response = self._vendor_lookup(decision)
            case Route.INVOICE_QUERY:
                response = self._invoice_query(decision)
            case _:
                response = self._retrieve(question, history)

        yield AgentStreamEvent(event="delta", delta=response.message)
        yield AgentStreamEvent(event="done", route=decision.route, response=response)

    def _invoice_lookup(self, decision: RouteDecision, question: str) -> AgentResponse:
        number = _require(decision.invoice_number, "invoice_number")
        result = self.lookup.by_invoice_number(number)

        if not result.found:
            message = f"No stored invoice was found for {number}."
        else:
            stored = result.invoices[0]
            invoice = stored.invoice
            lowered = question.casefold()
            answers = []

            if re.search(r"\bdue\s+date\b", lowered):
                value = invoice.due_date
                answers.append(
                    f"The due date for invoice {invoice.invoice_number} is "
                    f"{value.isoformat()}."
                    if value is not None
                    else f"No due date is recorded for {invoice.invoice_number}."
                )

            if re.search(r"\binvoice\s+date\b|\bwhen\s+was\b", lowered):
                answers.append(
                    f"The invoice date for {invoice.invoice_number} is "
                    f"{invoice.invoice_date.isoformat()}."
                )

            if re.search(r"\bsubtotal\b", lowered):
                answers.append(
                    f"The subtotal for invoice {invoice.invoice_number} is "
                    f"{invoice.currency} {invoice.subtotal}."
                )

            if re.search(r"\btax\b", lowered):
                answers.append(
                    f"The tax amount for invoice {invoice.invoice_number} is "
                    f"{invoice.currency} {invoice.tax_total}."
                )

            if re.search(r"\btotal\b|\bamount\b", lowered) and not re.search(
                r"\bsubtotal\b|\btax\b", lowered
            ):
                answers.append(
                    f"The total amount for invoice {invoice.invoice_number} is "
                    f"{invoice.currency} {invoice.total}."
                )

            if re.search(r"\bvendor\b|\bwho\b", lowered):
                answers.append(
                    f"Invoice {invoice.invoice_number} is from {invoice.vendor_name}."
                )

            message = (
                " ".join(answers)
                if answers
                else (
                    f"Invoice {invoice.invoice_number} from {invoice.vendor_name} "
                    f"({invoice.currency} {invoice.total}) "
                    f"{_describe_validation(stored)}."
                )
            )

        return AgentResponse(
            route=decision.route,
            answer_source="tool",
            message=message,
            data=result.model_dump(mode="json"),
        )

    def _recalculate(self, decision: RouteDecision) -> AgentResponse:
        number = _require(decision.invoice_number, "invoice_number")
        result = self.lookup.by_invoice_number(number)

        if not result.found:
            return AgentResponse(
                route=decision.route,
                answer_source="tool",
                message=f"No stored invoice was found for {number}.",
                data=result.model_dump(mode="json"),
            )

        invoice = result.invoices[0].invoice
        calculation = self.calculator.calculate(
            quantities=[item.quantity for item in invoice.line_items],
            unit_prices=[item.unit_price for item in invoice.line_items],
            tax_total=invoice.tax_total,
            supplied_subtotal=invoice.subtotal,
            supplied_total=invoice.total,
        )

        if calculation.is_consistent:
            message = (
                f"Recalculated invoice {invoice.invoice_number}: subtotal "
                f"{calculation.calculated_subtotal} and total "
                f"{calculation.calculated_total} match the stated figures."
            )
        else:
            message = (
                f"Recalculated invoice {invoice.invoice_number}: calculated "
                f"subtotal {calculation.calculated_subtotal} and total "
                f"{calculation.calculated_total}, but the invoice states "
                f"subtotal {calculation.supplied_subtotal} and total "
                f"{calculation.supplied_total}. Human review is required."
            )

        return AgentResponse(
            route=decision.route,
            answer_source="tool",
            message=message,
            data={
                "invoice_number": invoice.invoice_number,
                "calculation": calculation.model_dump(mode="json"),
            },
        )

    def _vendor_lookup(self, decision: RouteDecision) -> AgentResponse:
        vendor = _require(decision.vendor_name, "vendor_name")
        result = self.lookup.by_vendor(vendor)

        if result.found:
            message = f"Found {len(result.invoices)} stored invoice(s) for {vendor}."
        else:
            message = f"No stored invoices were found for {vendor}."

        return AgentResponse(
            route=decision.route,
            answer_source="tool",
            message=message,
            data=result.model_dump(mode="json"),
        )

    def _invoice_query(self, decision: RouteDecision) -> AgentResponse:
        query = _require(decision.query, "query")
        result = self.query_tool.query(query)

        if result.matched_count == 0:
            message = "No invoices matched the query."
        else:
            message = f"{result.matched_count} invoice(s) matched."

            if result.totals_by_currency:
                totals = "; ".join(
                    f"{currency} {amount}"
                    for currency, amount in result.totals_by_currency.items()
                )
                message += f" Totals: {totals}."

        return AgentResponse(
            route=decision.route,
            answer_source="tool",
            message=message,
            data={
                "filters": query.model_dump(mode="json", exclude_none=True),
                "result": result.model_dump(mode="json"),
            },
        )

    def _llm_tool_answer(self, question: str) -> AgentResponse | None:
        if self.llm_client is None or not self.model:
            return None

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_invoice",
                    "description": (
                        "Look up a stored invoice using its exact invoice number."
                    ),
                    "parameters": InvoiceLookupArguments.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_invoices",
                    "description": (
                        "Search stored invoices using supported invoice filters."
                    ),
                    "parameters": InvoiceQueryArguments.model_json_schema(),
                },
            },
        ]

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a read-only procurement invoice assistant. "
                    "Use the available tools when stored invoice records are needed. "
                    "Never claim to pay, approve, release, or modify an invoice. "
                    "Never invent invoice data. If no tool is needed, do not answer; "
                    "allow the application to use its grounded document retrieval "
                    "fallback. After receiving tool results, "
                    "answer only from those results."
                ),
            },
            {"role": "user", "content": question},
        ]

        tool_results: list[dict[str, Any]] = []

        try:
            for _ in range(3):
                completion = self.llm_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    parallel_tool_calls=False,
                )

                assistant_message = completion.choices[0].message
                calls = assistant_message.tool_calls or []

                if not calls:
                    if not tool_results or not assistant_message.content:
                        return None

                    return AgentResponse(
                        route=Route.RETRIEVE,
                        answer_source="tool",
                        message=assistant_message.content.strip(),
                        data={"tool_results": tool_results},
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_message.content,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                },
                            }
                            for call in calls
                        ],
                    }
                )

                for call in calls:
                    name = call.function.name

                    try:
                        raw_arguments = json.loads(call.function.arguments)

                        if name == "lookup_invoice":
                            arguments = InvoiceLookupArguments.model_validate(
                                raw_arguments
                            )
                            result = self.lookup.by_invoice_number(
                                arguments.invoice_number
                            )
                        elif name == "query_invoices":
                            arguments = InvoiceQueryArguments.model_validate(
                                raw_arguments
                            )
                            result = self.query_tool.query(arguments)
                        else:
                            raise ValueError("Tool is not allowlisted.")

                        result_data = result.model_dump(mode="json")
                        tool_results.append({"tool": name, "result": result_data})
                        tool_output = json.dumps(result_data)

                    except Exception:
                        _LOGGER.warning(
                            "Invoice tool call rejected or failed: %s",
                            name,
                            exc_info=True,
                        )
                        tool_output = json.dumps(
                            {"error": "The requested read-only tool call failed."}
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": tool_output,
                        }
                    )

        except Exception:
            _LOGGER.exception(
                "LLM tool planning failed; falling back to grounded retrieval."
            )
            return None

        return None

    def _retrieve(
        self,
        question: str,
        history: Sequence[ConversationTurn] = (),
    ) -> AgentResponse:
        if history and _accepts_history(self.rag.ask):
            response = self.rag.ask(
                question=question,
                top_k=self.top_k,
                history=history,
            )
        else:
            response = self.rag.ask(question=question, top_k=self.top_k)

        return AgentResponse(
            route=Route.RETRIEVE,
            answer_source="documents",
            message=response.answer,
            rag=response,
        )
