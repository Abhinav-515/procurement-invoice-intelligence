from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from procurement_invoice_intelligence.agent import AgentResponse, Route
from procurement_invoice_intelligence.rag import RAGError
from procurement_invoice_intelligence.storage.conversation_store import (
    ConversationStore,
)
from tests.test_agent import (
    FakeToolCallingClient,
    build_service,
    make_completion,
    make_tool_call,
)
from tests.test_api import create_test_app


def make_client(agent: object | None) -> TestClient:
    services = SimpleNamespace() if agent is None else SimpleNamespace(agent=agent)

    return TestClient(create_test_app(services))


def test_agent_endpoint_returns_agent_response() -> None:
    fake_agent = SimpleNamespace(
        answer=lambda question: AgentResponse(
            route=Route.REFUSE,
            answer_source="refusal",
            message=f"Refused: {question}",
        )
    )

    with make_client(fake_agent) as client:
        response = client.post("/agent/ask", json={"question": "Approve INV-1"})

    assert response.status_code == 200
    assert response.json()["route"] == "refuse"
    assert response.json()["answer_source"] == "refusal"
    assert response.json()["message"] == "Refused: Approve INV-1"


def test_agent_endpoint_answers_invoice_question_from_tools(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    with make_client(service) as client:
        response = client.post(
            "/agent/ask",
            json={"question": "What is the status of INV-5501?"},
        )

    body = response.json()

    assert response.status_code == 200
    assert body["route"] == "invoice_lookup"
    assert body["answer_source"] == "tool"
    assert body["data"]["found"] is True
    assert "LINE_TOTAL_MISMATCH" in body["message"]
    assert rag.calls == []


def test_agent_endpoint_refuses_payment_requests(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    with make_client(service) as client:
        response = client.post(
            "/agent/ask",
            json={"question": "Approve INV-2026-0001"},
        )

    assert response.status_code == 200
    assert response.json()["answer_source"] == "refusal"
    assert rag.calls == []


def test_agent_endpoint_sends_policy_questions_to_rag(tmp_path: Path) -> None:
    service, rag = build_service(tmp_path)

    with make_client(service) as client:
        response = client.post(
            "/agent/ask",
            json={"question": "What is the standard payment term?"},
        )

    assert response.status_code == 200
    assert response.json()["route"] == "retrieve"
    assert response.json()["answer_source"] == "documents"
    assert len(rag.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "   "}, {}],
    ids=["empty", "whitespace", "missing"],
)
def test_agent_endpoint_rejects_invalid_questions(
    tmp_path: Path, payload: dict[str, str]
) -> None:
    service, _ = build_service(tmp_path)

    with make_client(service) as client:
        response = client.post("/agent/ask", json=payload)

    assert response.status_code == 422


def test_agent_endpoint_maps_rag_errors_to_502() -> None:
    def failing_answer(question: str) -> AgentResponse:
        raise RAGError("Document retrieval failed.")

    with make_client(SimpleNamespace(answer=failing_answer)) as client:
        response = client.post("/agent/ask", json={"question": "Anything"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Document retrieval failed."


def test_agent_endpoint_returns_503_when_agent_is_not_configured() -> None:
    with make_client(None) as client:
        response = client.post("/agent/ask", json={"question": "Anything"})

    assert response.status_code == 503


def test_agent_stream_endpoint_persists_tool_answer_to_conversation(
    tmp_path: Path,
) -> None:
    service, _ = build_service(tmp_path)
    service.llm_client = FakeToolCallingClient(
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
    service.model = "test-model"

    conversation_id = "tool-stream-test"
    question = "Find the stored invoice record in the procurement database"
    store = ConversationStore(":memory:")
    services = SimpleNamespace(
        agent=service,
        repository=service.repository,
        conversation_store=store,
    )

    with TestClient(create_test_app(services)) as client:
        response = client.post(
            "/agent/ask/stream",
            json={
                "question": question,
                "conversation_id": conversation_id,
            },
        )

        history_response = client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: route" in response.text
    assert "event: delta" in response.text
    assert "event: done" in response.text
    assert "No stored invoice was found." in response.text

    assert history_response.status_code == 200
    turns = history_response.json()["turns"]
    assert len(turns) == 2
    assert turns[0]["role"] == "user"
    assert turns[0]["content"] == question
    assert turns[1]["role"] == "assistant"
    assert turns[1]["content"] == "No stored invoice was found."
    assert turns[1]["route"] == "retrieve"
