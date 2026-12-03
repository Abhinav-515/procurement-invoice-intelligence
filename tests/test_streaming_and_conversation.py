import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from procurement_invoice_intelligence.agent import AgentService, Route
from procurement_invoice_intelligence.api import create_app
from procurement_invoice_intelligence.rag import CitationValidationError, GroundedRAG
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk
from procurement_invoice_intelligence.settings import Settings
from procurement_invoice_intelligence.storage import (
    ConversationStore,
    ConversationTurn,
    InvoiceRepository,
)
from procurement_invoice_intelligence.tools import InvoiceQueryTool
from tests.test_agent import build_service
from tests.test_sample_fixtures import SAMPLES, build_pipeline


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-p01",
        source_path="samples/policies/procurement_policy.txt",
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text="Purchases above 10,000 USD require Chief Financial Officer approval.",
        score=0.9,
    )


class FakeStreamingClient:
    def __init__(self, json_chunks: list[str]) -> None:
        self.json_chunks = json_chunks
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=part))]
                )
                for part in self.json_chunks
            )

        content = "".join(self.json_chunks)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class FakeRetriever:
    def __init__(self, chunks: tuple[RetrievedChunk, ...]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    def retrieve(self, query: str, limit: int = 5) -> tuple[RetrievedChunk, ...]:
        self.queries.append(query)
        return self.chunks[:limit]


def test_grounded_rag_uses_history_in_retrieval_and_messages() -> None:
    retriever = FakeRetriever((_sample_chunk(),))
    payload = json.dumps(
        {
            "answer": "Purchases above 10,000 USD need CFO approval. [S1]",
            "abstained": False,
        }
    )
    client = FakeStreamingClient([payload])
    rag = GroundedRAG(client=client, model="test-model", retrieval_service=retriever)

    history = (
        ConversationTurn(
            role="user", content="Who approves purchases above 10,000 USD?"
        ),
        ConversationTurn(
            role="assistant",
            content=(
                "The Chief Financial Officer approves purchases above 10,000 USD. [S1]"
            ),
        ),
    )

    response = rag.ask("What about threshold details?", top_k=3, history=history)

    assert response.abstained is False
    assert "Chief Financial Officer" not in retriever.queries[0]
    assert "Who approves purchases above 10,000 USD?" in retriever.queries[0]
    assert "What about threshold details?" in retriever.queries[0]
    sent_messages = client.calls[0]["messages"]
    assert len(sent_messages) == 4
    assert sent_messages[1]["role"] == "user"
    assert sent_messages[2]["role"] == "assistant"


def test_grounded_rag_repairs_missing_citation_with_one_retry() -> None:
    retriever = FakeRetriever((_sample_chunk(),))
    responses = iter(
        [
            '{"answer": "The Chief Financial Officer.", "abstained": false}',
            (
                '{"answer": "The Chief Financial Officer must approve purchases '
                'above 10,000 USD [S1].", "abstained": false}'
            ),
        ]
    )
    calls: list[dict] = []

    def create_completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_completion))
    )
    rag = GroundedRAG(client=client, model="test-model", retrieval_service=retriever)

    result = rag.ask("Who must approve purchases above 10,000 USD?")

    assert len(calls) == 2
    assert result.abstained is False
    assert result.citations[0].evidence_id == "S1"


def test_grounded_rag_stream_ask_extracts_answer_deltas_across_escaped_chunks() -> None:
    retriever = FakeRetriever((_sample_chunk(),))
    # Split mid-key and mid-escape sequence to exercise chunk boundary handling.
    chunks = [
        '{"ans',
        'wer": "Line 1 [S1].\\',
        'nCFO approves purchases [S1].", ',
        '"abstained": false}',
    ]
    client = FakeStreamingClient(chunks)
    rag = GroundedRAG(client=client, model="test-model", retrieval_service=retriever)

    events = list(rag.stream_ask("Who approves purchases?", top_k=2))

    deltas = [event.delta for event in events if event.event == "delta"]
    done_events = [event for event in events if event.event == "done"]

    assert "".join(deltas) == "Line 1 [S1].\nCFO approves purchases [S1]."
    assert len(done_events) == 1
    assert done_events[0].response is not None
    assert done_events[0].response.citations[0].chunk_id == "chunk-p01"


def test_grounded_rag_stream_ask_rejects_uncited_response() -> None:
    retriever = FakeRetriever((_sample_chunk(),))
    chunks = ['{"answer": "Uncited claim.", "abstained": false}']
    rag = GroundedRAG(
        client=FakeStreamingClient(chunks),
        model="test-model",
        retrieval_service=retriever,
    )

    with pytest.raises(CitationValidationError):
        list(rag.stream_ask("Who approves purchases?"))


def test_agent_service_resolves_followup_pronouns_and_streams(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    history = (
        ConversationTurn(
            role="user",
            content="What is the status of INV-5501?",
            invoice_number="INV-5501",
        ),
        ConversationTurn(
            role="assistant",
            content="Invoice INV-5501 has validation issues: LINE_TOTAL_MISMATCH.",
            route="invoice_lookup",
            invoice_number="INV-5501",
        ),
    )

    followup = service.answer("Recalculate it", history=history)

    assert followup.route is Route.RECALCULATE
    assert followup.data["invoice_number"] == "INV-5501"
    assert followup.data["calculation"]["is_consistent"] is False

    events = list(service.stream_answer("Recalculate it", history=history))
    assert events[0].event == "route"
    assert events[0].route is Route.RECALCULATE
    assert events[-1].event == "done"
    assert events[-1].response == followup


def test_invoice_query_tool_dataframe_and_pandas_summary(tmp_path: Path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    pipeline = build_pipeline(repository)
    for path in sorted((SAMPLES / "invoices").glob("*.txt")):
        pipeline.process(path)

    tool = InvoiceQueryTool(repository)
    df = tool.to_dataframe()
    summary = tool.summarize_by_currency_and_vendor()

    assert len(df) == 7
    assert "vendor_name" in df.columns
    northwind_usd = [
        row
        for row in summary
        if row["vendor_name"] == "Northwind Office Supplies Ltd"
        and row["currency"] == "USD"
    ]
    assert len(northwind_usd) == 1
    assert northwind_usd[0]["invoice_count"] == 2
    assert northwind_usd[0]["invalid_count"] == 1
    assert northwind_usd[0]["total_amount"] == 506.0


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        lines = block.splitlines()
        event_name = lines[0].removeprefix("event: ").strip()
        payload = json.loads(lines[1].removeprefix("data: ").strip())
        events.append((event_name, payload))
    return events


def test_api_conversational_and_streaming_endpoints(tmp_path: Path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    pipeline = build_pipeline(repository)
    for path in sorted((SAMPLES / "invoices").glob("*.txt")):
        pipeline.process(path)

    retriever = FakeRetriever((_sample_chunk(),))
    rag_client = FakeStreamingClient(
        [
            '{"answer": "Purchases above 10,000 USD need CFO approval. [S1]", '
            '"abstained": false}'
        ]
    )
    rag = GroundedRAG(
        client=rag_client,
        model="test-model",
        retrieval_service=retriever,
    )
    agent = AgentService(repository=repository, rag=rag, top_k=3)
    conversation_store = ConversationStore(tmp_path / "invoices.db")

    services = SimpleNamespace(
        repository=repository,
        rag=rag,
        agent=agent,
        conversation_store=conversation_store,
    )
    app = create_app(settings=Settings(_env_file=None), services=services)

    with TestClient(app) as client:
        first = client.post(
            "/agent/ask",
            json={
                "question": "What is the status of INV-5501?",
                "conversation_id": "c1",
            },
        )
        assert first.status_code == 200
        assert first.json()["conversation_id"] == "c1"

        followup = client.post(
            "/agent/ask",
            json={"question": "Recalculate it", "conversation_id": "c1"},
        )
        assert followup.status_code == 200
        assert followup.json()["route"] == "recalculate"
        assert followup.json()["data"]["invoice_number"] == "INV-5501"

        history_resp = client.get("/conversations/c1")
        assert history_resp.status_code == 200
        assert len(history_resp.json()["turns"]) == 4

        stream_q = client.post(
            "/questions/stream",
            json={
                "question": "Who approves above 10,000 USD?",
                "conversation_id": "c2",
            },
        )
        assert stream_q.status_code == 200
        sse_q = _parse_sse(stream_q.text)
        assert sse_q[0][0] == "delta"
        assert sse_q[-1][0] == "done"
        assert sse_q[-1][1]["conversation_id"] == "c2"

        stream_a = client.post(
            "/agent/ask/stream",
            json={"question": "Who approves above 10,000 USD?"},
        )
        assert stream_a.status_code == 200
        sse_a = _parse_sse(stream_a.text)
        assert sse_a[0] == ("route", {"route": "retrieve"})
        assert sse_a[-1][0] == "done"
        assert sse_a[-1][1]["answer_source"] == "documents"

        summary_resp = client.get("/invoices/summary")
        assert summary_resp.status_code == 200
        assert len(summary_resp.json()["groups"]) == 6

        deleted = client.delete("/conversations/c1")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_turns"] == 4
