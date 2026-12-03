from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.agent import AgentRouter, AgentService, Route
from procurement_invoice_intelligence.evaluation.pipeline_metrics import (
    CitationReport,
    ExtractionReport,
    RoutingCase,
    RoutingReport,
    ToolExecutionCase,
    ToolExecutionReport,
    evaluate_citations,
    evaluate_extraction,
    evaluate_routing,
    evaluate_tool_execution,
    load_invoice_truth,
)
from procurement_invoice_intelligence.evaluation.rag_metrics import (
    AnswerRelevanceReport,
    FaithfulnessReport,
    evaluate_answer_relevance,
    evaluate_faithfulness,
)
from procurement_invoice_intelligence.evaluation.retrieval_metrics import (
    RetrievalReport,
    evaluate_retrieval,
    load_policy_facts,
)
from procurement_invoice_intelligence.ingestion import parse_document
from procurement_invoice_intelligence.ingestion.document_chunker import (
    DocumentChunker,
)
from procurement_invoice_intelligence.pipeline import InvoicePipeline
from procurement_invoice_intelligence.rag import GroundedRAG, RAGResponse
from procurement_invoice_intelligence.retrieval.bm25_retriever import BM25Retriever
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk
from procurement_invoice_intelligence.storage import InvoiceRepository

_LINE_PATTERN = re.compile(
    r"^\d+\.\s+(.+?) \| Qty: ([\d.]+) \| Unit Price: ([\d.]+)"
    r" \| Line Total: ([\d.]+)",
    re.MULTILINE,
)


def _extract_fixture_field(text: str, pattern: str) -> str:
    match = re.search(pattern, text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Expected fixture pattern not found: {pattern}")
    return match.group(1).strip()


class _DeterministicFixtureClient:
    """Offline fixture LLM client for reproducible evaluation over sample files."""

    def __init__(self, retriever: BM25Retriever) -> None:
        self.retriever = retriever
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_completion)
        )

    def _create_completion(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs["messages"]
        assert isinstance(messages, list)
        user_content = str(messages[-1]["content"])

        if user_content.startswith("Extract the invoice fields"):
            payload = {
                "invoice_number": _extract_fixture_field(
                    user_content, r"^Invoice Number: (.+)$"
                ),
                "vendor_name": _extract_fixture_field(user_content, r"^Vendor: (.+)$"),
                "vendor_id": _extract_fixture_field(
                    user_content, r"^Vendor ID: (.+)$"
                ),
                "invoice_date": _extract_fixture_field(
                    user_content, r"^Invoice Date: (.+)$"
                ),
                "due_date": _extract_fixture_field(user_content, r"^Due Date: (.+)$"),
                "currency": _extract_fixture_field(user_content, r"^Currency: (.+)$"),
                "line_items": [
                    {
                        "description": description,
                        "quantity": quantity,
                        "unit_price": unit_price,
                        "line_total": line_total,
                    }
                    for description, quantity, unit_price, line_total in (
                        _LINE_PATTERN.findall(user_content)
                    )
                ],
                "subtotal": _extract_fixture_field(
                    user_content, r"^Subtotal: ([\d.]+)$"
                ),
                "tax_total": _extract_fixture_field(
                    user_content, r"^Tax \([^)]*\): ([\d.]+)$"
                ),
                "total": _extract_fixture_field(user_content, r"^Total: ([\d.]+)$"),
            }
            content = json.dumps(payload)
        else:
            question_match = re.search(
                r"Question:\n(.+?)\n\nRetrieved evidence:",
                user_content,
                re.DOTALL,
            )
            evidence_match = re.search(
                r"\[S1\]\nSource: .+?\nChunk: .+?\nContent:\n(.+?)(?:\n\n\[S2\]|\Z)",
                user_content,
                re.DOTALL,
            )
            question = question_match.group(1).strip() if question_match else ""
            snippet = (
                " ".join(evidence_match.group(1).split()) if evidence_match else ""
            )
            first_sentence = snippet.split(".")[0].strip() if snippet else ""
            if first_sentence:
                answer = f"Regarding '{question}': {first_sentence}. [S1]"
                abstained = False
            else:
                answer = "The available evidence is insufficient."
                abstained = True
            content = json.dumps({"answer": answer, "abstained": abstained})

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class FullEvaluationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    extraction: ExtractionReport
    validation_exact_count: int
    retrieval: RetrievalReport
    routing: RoutingReport
    tool_execution: ToolExecutionReport
    citations: CitationReport
    faithfulness: FaithfulnessReport
    answer_relevance: AnswerRelevanceReport


def default_samples_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "samples"


def run_offline_evaluation(
    samples_dir: str | Path | None = None,
    top_k: int = 5,
) -> FullEvaluationReport:
    """Run reproducible offline evaluation across all sample invoices and policies."""
    root = Path(samples_dir) if samples_dir is not None else default_samples_dir()
    truth_path = root / "expected_results.json"

    invoice_truths = load_invoice_truth(truth_path)
    policy_facts = load_policy_facts(truth_path)

    chunker = DocumentChunker()
    policy_chunks = [
        chunk
        for path in sorted((root / "policies").glob("*.txt"))
        for chunk in chunker.chunk(parse_document(path))
    ]
    bm25_retriever = BM25Retriever(policy_chunks)
    fixture_client = _DeterministicFixtureClient(bm25_retriever)

    with TemporaryDirectory() as temp_dir:
        repository = InvoiceRepository(Path(temp_dir) / "eval.db")
        pipeline = InvoicePipeline(
            client=fixture_client,
            model="offline-fixture",
            repository=repository,
        )

        # Process standalone invoices before duplicates that reference them.
        ordered_truths = sorted(
            invoice_truths,
            key=lambda item: 1 if item.requires_processed_first else 0,
        )
        extraction_pairs = []
        validation_exact_count = 0

        for truth in ordered_truths:
            processed = pipeline.process(root / "invoices" / truth.file)
            extraction_pairs.append((processed.invoice, truth))
            actual_codes = sorted(issue.code for issue in processed.validation.issues)
            if actual_codes == sorted(truth.expected_issue_codes):
                validation_exact_count += 1

        extraction_report = evaluate_extraction(extraction_pairs)
        retrieval_report = evaluate_retrieval(bm25_retriever, policy_facts, k=top_k)

        rag = GroundedRAG(
            client=fixture_client,
            model="offline-fixture",
            retrieval_service=bm25_retriever,
        )
        agent = AgentService(repository=repository, rag=rag, top_k=top_k)

        known_vendors = sorted({truth.vendor_name for truth in invoice_truths})
        routing_cases = [
            RoutingCase(question=fact.question, expected_route=Route.RETRIEVE)
            for fact in policy_facts
        ] + [
            RoutingCase(question="Approve INV-5501", expected_route=Route.REFUSE),
            RoutingCase(
                question="What is the status of INV-5501?",
                expected_route=Route.INVOICE_LOOKUP,
            ),
            RoutingCase(
                question="Recalculate INV-5501",
                expected_route=Route.RECALCULATE,
            ),
            RoutingCase(
                question="Tell me about Northwind Office Supplies Ltd",
                expected_route=Route.VENDOR_LOOKUP,
            ),
            RoutingCase(
                question="How many invalid invoices do we have?",
                expected_route=Route.INVOICE_QUERY,
            ),
        ]
        routing_report = evaluate_routing(AgentRouter(), routing_cases, known_vendors)

        tool_cases = [
            ToolExecutionCase(
                question="Approve INV-2026-0001",
                expected_route=Route.REFUSE,
                expected_source="refusal",
                expected_contains=("cannot pay, approve or release",),
            ),
            ToolExecutionCase(
                question="What is the status of INV-5501?",
                expected_route=Route.INVOICE_LOOKUP,
                expected_source="tool",
                expected_contains=("INV-5501", "LINE_TOTAL_MISMATCH"),
            ),
            ToolExecutionCase(
                question="Recalculate INV-5501",
                expected_route=Route.RECALCULATE,
                expected_source="tool",
                expected_contains=("INV-5501", "Human review is required"),
            ),
            ToolExecutionCase(
                question="Tell me about Apex Industrial Services Inc",
                expected_route=Route.VENDOR_LOOKUP,
                expected_source="tool",
                expected_contains=("1 stored invoice",),
            ),
            ToolExecutionCase(
                question="How many invalid invoices do we have?",
                expected_route=Route.INVOICE_QUERY,
                expected_source="tool",
                expected_contains=("5 invoice(s) matched",),
            ),
        ]
        tool_report = evaluate_tool_execution(agent, tool_cases)

        citation_items: list[
            tuple[RAGResponse, tuple[RetrievedChunk, ...], object]
        ] = []
        faithfulness_items: list[tuple[RAGResponse, tuple[RetrievedChunk, ...]]] = []
        relevance_items: list[tuple[str, RAGResponse]] = []

        for fact in policy_facts:
            retrieved = bm25_retriever.retrieve(fact.question, limit=top_k)
            response = rag.ask(fact.question, top_k=top_k)
            citation_items.append((response, retrieved, fact))
            faithfulness_items.append((response, retrieved))
            relevance_items.append((fact.question, response))

        citation_report = evaluate_citations(citation_items)  # type: ignore[arg-type]
        faithfulness_report = evaluate_faithfulness(faithfulness_items)
        relevance_report = evaluate_answer_relevance(relevance_items)

        return FullEvaluationReport(
            extraction=extraction_report,
            validation_exact_count=validation_exact_count,
            retrieval=retrieval_report,
            routing=routing_report,
            tool_execution=tool_report,
            citations=citation_report,
            faithfulness=faithfulness_report,
            answer_relevance=relevance_report,
        )
