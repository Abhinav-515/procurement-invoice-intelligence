import json
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


class PolicyFact(BaseModel):
    """One ground-truth fact: a question and the passage that answers it."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    answer_contains: str
    source_file: str
    section: str | None = None


class Retriever(Protocol):
    def retrieve(self, query: str, limit: int = 5) -> Sequence[RetrievedChunk]: ...


class QuestionMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    fact_id: str
    k: int
    retrieved_count: int
    relevant_count: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    context_precision: float


class RetrievalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    k: int
    question_count: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    mean_context_precision: float
    questions: tuple[QuestionMetrics, ...] = Field(default_factory=tuple)


def load_policy_facts(path: str | Path) -> tuple[PolicyFact, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    return tuple(PolicyFact.model_validate(item) for item in data["policy_facts"])


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def _file_name(source_path: str) -> str:
    return PurePosixPath(source_path.replace("\\", "/")).name.casefold()


def is_relevant(chunk: RetrievedChunk, fact: PolicyFact) -> bool:
    """A chunk is relevant if it is from the fact's file and holds its phrase."""
    if _file_name(chunk.source_path) != fact.source_file.casefold():
        return False

    return _normalise(fact.answer_contains) in _normalise(chunk.text)


def score_question(
    fact: PolicyFact,
    chunks: Sequence[RetrievedChunk],
    k: int,
) -> QuestionMetrics:
    top = list(chunks)[:k]
    flags = [is_relevant(chunk, fact) for chunk in top]
    relevant_count = sum(flags)

    reciprocal_rank = 0.0
    hits = 0
    precisions: list[float] = []

    for rank, flag in enumerate(flags, start=1):
        if not flag:
            continue

        hits += 1
        precisions.append(hits / rank)

        if reciprocal_rank == 0.0:
            reciprocal_rank = 1.0 / rank

    return QuestionMetrics(
        fact_id=fact.id,
        k=k,
        retrieved_count=len(top),
        relevant_count=relevant_count,
        precision_at_k=relevant_count / k,
        recall_at_k=1.0 if relevant_count else 0.0,
        reciprocal_rank=reciprocal_rank,
        context_precision=sum(precisions) / len(precisions) if precisions else 0.0,
    )


def evaluate_retrieval(
    retriever: Retriever,
    facts: Sequence[PolicyFact],
    k: int = 5,
) -> RetrievalReport:
    if k <= 0:
        raise ValueError("k must be positive.")

    if not facts:
        raise ValueError("At least one policy fact is required.")

    questions = tuple(
        score_question(fact, retriever.retrieve(fact.question, limit=k), k)
        for fact in facts
    )
    count = len(questions)

    return RetrievalReport(
        k=k,
        question_count=count,
        mean_precision_at_k=sum(q.precision_at_k for q in questions) / count,
        mean_recall_at_k=sum(q.recall_at_k for q in questions) / count,
        mean_reciprocal_rank=sum(q.reciprocal_rank for q in questions) / count,
        mean_context_precision=sum(q.context_precision for q in questions) / count,
        questions=questions,
    )
