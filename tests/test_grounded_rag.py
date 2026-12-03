import json
from types import SimpleNamespace

import pytest

from procurement_invoice_intelligence.rag import (
    CitationValidationError,
    Evidence,
    GroundedRAG,
    RAGError,
    build_evidence_context,
    validate_citations,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


def make_chunk(
    chunk_id: str = "chunk-1",
    source_path: str = "samples/procurement_policy.txt",
    text: str = "Purchase orders require approval.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path=source_path,
        file_type="txt",
        section_index=0,
        chunk_index=0,
        text=text,
        score=0.75,
    )


class FakeRetrievalService:
    def __init__(self, chunks=()):
        self.chunks = chunks
        self.query = None
        self.limit = None

    def retrieve(self, query, limit):
        self.query = query
        self.limit = limit
        return self.chunks


class FakeLLMClient:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.calls = []

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)

        if self.error:
            raise self.error

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def make_llm_content(answer, abstained=False):
    return json.dumps({"answer": answer, "abstained": abstained})


def test_build_evidence_context_assigns_stable_ordered_ids():
    chunks = (
        make_chunk(),
        make_chunk(
            chunk_id="chunk-2",
            source_path="samples/vendor_directory.csv",
            text="Vendor ABC is an approved supplier.",
        ),
    )

    evidence, context = build_evidence_context(chunks)

    assert [item.evidence_id for item in evidence] == ["S1", "S2"]
    assert evidence[0].chunk_id == "chunk-1"
    assert "[S1]" in context
    assert "[S2]" in context
    assert "samples/vendor_directory.csv" in context


def test_validate_citations_returns_only_referenced_sources():
    evidence = (
        Evidence(
            evidence_id="S1",
            chunk_id="chunk-1",
            source_path="policy.txt",
            text="Approval is required.",
        ),
        Evidence(
            evidence_id="S2",
            chunk_id="chunk-2",
            source_path="vendors.csv",
            text="Vendor ABC is approved.",
        ),
    )

    citations = validate_citations(
        "Approval is required [S1].",
        evidence,
    )

    assert len(citations) == 1
    assert citations[0].evidence_id == "S1"
    assert citations[0].source_path == "policy.txt"


def test_validate_citations_rejects_unknown_evidence_id():
    evidence = (
        Evidence(
            evidence_id="S1",
            chunk_id="chunk-1",
            source_path="policy.txt",
            text="Approval is required.",
        ),
    )

    with pytest.raises(CitationValidationError, match="unknown evidence"):
        validate_citations("The policy says so [S9].", evidence)


def test_validate_citations_rejects_uncited_answer():
    evidence = (
        Evidence(
            evidence_id="S1",
            chunk_id="chunk-1",
            source_path="policy.txt",
            text="Approval is required.",
        ),
    )

    with pytest.raises(CitationValidationError, match="must cite"):
        validate_citations("Approval is required.", evidence)


def test_ask_returns_grounded_answer_with_verified_citation():
    retrieval = FakeRetrievalService((make_chunk(),))
    client = FakeLLMClient(make_llm_content("Purchase orders require approval [S1]."))
    rag = GroundedRAG(client, "test-model", retrieval)

    result = rag.ask("What is the purchase order approval rule?")

    assert result.abstained is False
    assert result.retrieved_count == 1
    assert result.citations[0].evidence_id == "S1"
    assert result.citations[0].chunk_id == "chunk-1"
    assert retrieval.limit == 5
    assert len(client.calls) == 1
    assert "[S1]" in client.calls[0]["messages"][1]["content"]


def test_ask_abstains_without_calling_llm_when_no_evidence_exists():
    retrieval = FakeRetrievalService()
    client = FakeLLMClient()
    rag = GroundedRAG(client, "test-model", retrieval)

    result = rag.ask("What is the approval policy?")

    assert result.abstained is True
    assert result.citations == ()
    assert result.retrieved_count == 0
    assert client.calls == []


def test_ask_preserves_llm_abstention():
    retrieval = FakeRetrievalService((make_chunk(),))
    client = FakeLLMClient(
        make_llm_content(
            "The available evidence does not answer this question.",
            abstained=True,
        )
    )
    rag = GroundedRAG(client, "test-model", retrieval)

    result = rag.ask("What is the company's tax registration number?")

    assert result.abstained is True
    assert result.citations == ()
    assert result.retrieved_count == 1


def test_ask_rejects_unknown_llm_citation():
    retrieval = FakeRetrievalService((make_chunk(),))
    client = FakeLLMClient(make_llm_content("The rule is approval [S8]."))
    rag = GroundedRAG(client, "test-model", retrieval)

    with pytest.raises(CitationValidationError, match="unknown evidence"):
        rag.ask("What is the approval rule?")


def test_ask_wraps_llm_request_errors():
    retrieval = FakeRetrievalService((make_chunk(),))
    client = FakeLLMClient(error=RuntimeError("connection failed"))
    rag = GroundedRAG(client, "test-model", retrieval)

    with pytest.raises(RAGError, match="request failed"):
        rag.ask("What is the approval rule?")


def test_ask_rejects_malformed_llm_json():
    retrieval = FakeRetrievalService((make_chunk(),))
    client = FakeLLMClient("not-json")
    rag = GroundedRAG(client, "test-model", retrieval)

    with pytest.raises(RAGError, match="required schema"):
        rag.ask("What is the approval rule?")


@pytest.mark.parametrize(
    ("question", "top_k"),
    [
        ("", 5),
        ("   ", 5),
        ("What is the policy?", 0),
        ("What is the policy?", -1),
    ],
)
def test_ask_rejects_invalid_arguments(question, top_k):
    rag = GroundedRAG(
        FakeLLMClient(),
        "test-model",
        FakeRetrievalService(),
    )

    with pytest.raises(ValueError):
        rag.ask(question, top_k=top_k)


def test_constructor_rejects_empty_model_name():
    with pytest.raises(ValueError, match="Model name"):
        GroundedRAG(
            FakeLLMClient(),
            " ",
            FakeRetrievalService(),
        )


def test_validate_citations_rejects_uncited_sentence_in_mixed_answer():
    evidence = (
        Evidence(
            evidence_id="S1",
            chunk_id="chunk-1",
            source_path="policy.txt",
            text="Approval is required.",
        ),
    )

    answer = (
        "Purchase orders require approval [S1]. All vendors are paid within seven days."
    )

    with pytest.raises(CitationValidationError, match="Every answer sentence"):
        validate_citations(answer, evidence)


def test_validate_citations_deduplicates_repeated_source():
    evidence = (
        Evidence(
            evidence_id="S1",
            chunk_id="chunk-1",
            source_path="policy.txt",
            text="Approval is required.",
        ),
    )

    citations = validate_citations(
        "Approval is required [S1]. Further approval details are listed [S1].",
        evidence,
    )

    assert len(citations) == 1
    assert citations[0].evidence_id == "S1"


def test_ask_wraps_retrieval_service_errors():
    class FailingRetrievalService:
        def retrieve(self, query, limit):
            raise RuntimeError("vector store unavailable")

    rag = GroundedRAG(
        FakeLLMClient(),
        "test-model",
        FailingRetrievalService(),
    )

    with pytest.raises(RAGError, match="Document retrieval failed"):
        rag.ask("What is the approval policy?")


def test_ask_rejects_empty_llm_choices():
    client = FakeLLMClient()
    client.chat.completions.create = lambda **kwargs: SimpleNamespace(choices=[])

    rag = GroundedRAG(
        client,
        "test-model",
        FakeRetrievalService((make_chunk(),)),
    )

    with pytest.raises(RAGError, match="response was malformed"):
        rag.ask("What is the approval policy?")
