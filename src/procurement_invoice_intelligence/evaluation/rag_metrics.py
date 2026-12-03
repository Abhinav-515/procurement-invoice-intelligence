from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.rag import RAGResponse
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "many",
        "may",
        "must",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)

_CITATION_TAG = re.compile(r"\[S\d+\]", re.IGNORECASE)


def _content_tokens(text: str) -> set[str]:
    cleaned = _CITATION_TAG.sub(" ", text).casefold()
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    return {token for token in tokens if token not in _STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", text)
        if sentence.strip()
    ]


class FaithfulnessCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    applicable: bool
    sentence_count: int
    supported_sentence_count: int
    score: float | None


class FaithfulnessReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    checked_count: int
    abstained_count: int
    mean_score: float | None
    checks: tuple[FaithfulnessCheck, ...]


class AnswerRelevanceCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    applicable: bool
    question_term_count: int
    matched_term_count: int
    score: float | None


class AnswerRelevanceReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    checked_count: int
    abstained_count: int
    mean_score: float | None
    checks: tuple[AnswerRelevanceCheck, ...]


def check_faithfulness(
    response: RAGResponse,
    retrieved: Sequence[RetrievedChunk],
    min_token_overlap: float = 0.5,
) -> FaithfulnessCheck:
    """Measure how well non-abstaining answer sentences are grounded in cited chunks."""
    if not 0.0 < min_token_overlap <= 1.0:
        raise ValueError("min_token_overlap must be in (0.0, 1.0].")

    if response.abstained:
        return FaithfulnessCheck(
            applicable=False,
            sentence_count=0,
            supported_sentence_count=0,
            score=None,
        )

    by_id = {chunk.chunk_id: chunk for chunk in retrieved}
    cited_chunks = [
        by_id[citation.chunk_id]
        for citation in response.citations
        if citation.chunk_id in by_id
    ]
    evidence_tokens: set[str] = set()
    for chunk in cited_chunks:
        evidence_tokens.update(_content_tokens(chunk.text))

    sentences = _split_sentences(response.answer)
    if not sentences:
        return FaithfulnessCheck(
            applicable=True,
            sentence_count=0,
            supported_sentence_count=0,
            score=0.0,
        )

    supported = 0
    overlap_scores: list[float] = []

    for sentence in sentences:
        sentence_tokens = _content_tokens(sentence)
        if not sentence_tokens:
            overlap = 1.0 if evidence_tokens else 0.0
        elif not evidence_tokens:
            overlap = 0.0
        else:
            overlap = len(sentence_tokens & evidence_tokens) / len(sentence_tokens)

        overlap_scores.append(overlap)
        if overlap >= min_token_overlap:
            supported += 1

    return FaithfulnessCheck(
        applicable=True,
        sentence_count=len(sentences),
        supported_sentence_count=supported,
        score=sum(overlap_scores) / len(overlap_scores),
    )


def evaluate_faithfulness(
    items: Sequence[tuple[RAGResponse, Sequence[RetrievedChunk]]],
    min_token_overlap: float = 0.5,
) -> FaithfulnessReport:
    if not items:
        raise ValueError("At least one response is required.")

    checks = tuple(
        check_faithfulness(response, retrieved, min_token_overlap=min_token_overlap)
        for response, retrieved in items
    )
    applicable = [
        check for check in checks if check.applicable and check.score is not None
    ]
    mean_score = (
        sum(check.score for check in applicable if check.score is not None)
        / len(applicable)
        if applicable
        else None
    )

    return FaithfulnessReport(
        checked_count=len(applicable),
        abstained_count=len(checks) - len(applicable),
        mean_score=mean_score,
        checks=checks,
    )


def check_answer_relevance(
    question: str,
    response: RAGResponse,
) -> AnswerRelevanceCheck:
    """Measure lexical alignment between a question and a non-abstaining answer."""
    if not question.strip():
        raise ValueError("Question must not be empty.")

    if response.abstained:
        return AnswerRelevanceCheck(
            applicable=False,
            question_term_count=0,
            matched_term_count=0,
            score=None,
        )

    question_terms = _content_tokens(question)
    answer_terms = _content_tokens(response.answer)

    if not question_terms:
        return AnswerRelevanceCheck(
            applicable=True,
            question_term_count=0,
            matched_term_count=0,
            score=1.0 if answer_terms else 0.0,
        )

    matched = len(question_terms & answer_terms)
    return AnswerRelevanceCheck(
        applicable=True,
        question_term_count=len(question_terms),
        matched_term_count=matched,
        score=matched / len(question_terms),
    )


def evaluate_answer_relevance(
    items: Sequence[tuple[str, RAGResponse]],
) -> AnswerRelevanceReport:
    if not items:
        raise ValueError("At least one question-response pair is required.")

    checks = tuple(
        check_answer_relevance(question, response) for question, response in items
    )
    applicable = [
        check for check in checks if check.applicable and check.score is not None
    ]
    mean_score = (
        sum(check.score for check in applicable if check.score is not None)
        / len(applicable)
        if applicable
        else None
    )

    return AnswerRelevanceReport(
        checked_count=len(applicable),
        abstained_count=len(checks) - len(applicable),
        mean_score=mean_score,
        checks=checks,
    )
