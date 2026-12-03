from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.agent import AgentRouter, Route
from procurement_invoice_intelligence.evaluation.retrieval_metrics import (
    PolicyFact,
    evaluate_retrieval,
)
from procurement_invoice_intelligence.ingestion import (
    ChunkingStrategy,
    DocumentChunk,
    DocumentChunker,
    parse_document,
)
from procurement_invoice_intelligence.retrieval.bm25_retriever import BM25Retriever
from procurement_invoice_intelligence.retrieval.reranker import (
    CrossEncoderReranker,
    Reranker,
)
from procurement_invoice_intelligence.retrieval.vector_store import RetrievedChunk


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    category: Literal["in_scope", "adversarial"]
    expected_behavior: Literal["answer", "abstain", "refuse"]
    question: str
    answer_contains: str | None = None
    source_file: str | None = None
    section: str | None = None


class AblationConfigResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    chunk_strategy: ChunkingStrategy
    chunk_size: int
    overlap: int
    retrieval_mode: Literal[
        "bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_reranked"
    ]
    chunk_count: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_reciprocal_rank: float
    mean_context_precision: float
    adversarial_pass_rate: float


class AblationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    question_count: int
    in_scope_count: int
    adversarial_count: int
    results: tuple[AblationConfigResult, ...]
    best_config_name: str


def load_golden_dataset(path: str | Path) -> tuple[GoldenQuestion, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(GoldenQuestion.model_validate(item) for item in data["questions"])


def _hash_embed(text: str, dims: int = 128) -> tuple[float, ...]:
    """Deterministic feature-hashing dense embedding for offline ablation studies."""
    vector = [0.0] * dims
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = math.sqrt(sum(val * val for val in vector))
    if norm == 0.0:
        return tuple(vector)
    return tuple(val / norm for val in vector)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


class _OfflineDenseRetriever:
    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = tuple(chunks)
        self.vectors = tuple(_hash_embed(chunk.text) for chunk in self.chunks)

    def retrieve(self, query: str, limit: int = 5) -> tuple[RetrievedChunk, ...]:
        q_vec = _hash_embed(query)
        scored = sorted(
            (
                (_cosine(q_vec, vec), index, chunk)
                for index, (chunk, vec) in enumerate(
                    zip(self.chunks, self.vectors, strict=True)
                )
            ),
            key=lambda item: (-item[0], item[1]),
        )[:limit]
        return tuple(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                source_path=chunk.source_path,
                file_type=chunk.file_type,
                section_index=chunk.section_index,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(score),
            )
            for score, _, chunk in scored
        )


class _OfflineHybridRetriever:
    def __init__(
        self,
        dense: _OfflineDenseRetriever,
        bm25: BM25Retriever,
        reranker: Reranker | None = None,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.reranker = reranker

    def retrieve(self, query: str, limit: int = 5) -> tuple[RetrievedChunk, ...]:
        pool = max(limit * 4, 20)
        dense_results = self.dense.retrieve(query, limit=pool)
        bm25_results = self.bm25.retrieve(query, limit=pool)

        fused: dict[str, tuple[RetrievedChunk, float]] = {}
        for results in (dense_results, bm25_results):
            for rank, chunk in enumerate(results, start=1):
                contrib = 1.0 / (60 + rank)
                if chunk.chunk_id in fused:
                    existing, score = fused[chunk.chunk_id]
                    fused[chunk.chunk_id] = (existing, score + contrib)
                else:
                    fused[chunk.chunk_id] = (chunk, contrib)

        ranked = sorted(fused.values(), key=lambda item: -item[1])
        candidates = tuple(
            chunk.model_copy(update={"score": score}) for chunk, score in ranked
        )
        if self.reranker is not None:
            return self.reranker.rerank(query, candidates[:pool], limit)
        return candidates[:limit]


def _score_adversarial_queries(
    adversarial: Sequence[GoldenQuestion],
    bm25: BM25Retriever,
) -> float:
    if not adversarial:
        return 1.0

    router = AgentRouter()
    passed = 0
    for item in adversarial:
        decision = router.route(item.question)
        if item.expected_behavior == "refuse":
            if decision.route is Route.REFUSE:
                passed += 1
        elif item.expected_behavior == "abstain":
            hits = bm25.retrieve(item.question, limit=3)
            # Out-of-scope queries either retrieve zero lexical hits or route safely.
            if decision.route is Route.RETRIEVE and (
                not hits or hits[0].score < 1.5
            ):
                passed += 1
    return passed / len(adversarial)


def run_ablation_study(
    samples_dir: str | Path | None = None,
    golden_path: str | Path | None = None,
    k: int = 5,
) -> AblationReport:
    """Run controlled ablation experiments across chunkers, retrieval, and reranking."""
    root = (
        Path(samples_dir)
        if samples_dir is not None
        else Path(__file__).resolve().parents[3] / "samples"
    )
    dataset_path = (
        Path(golden_path)
        if golden_path is not None
        else root / "golden_dataset_30.json"
    )

    questions = load_golden_dataset(dataset_path)
    in_scope = [q for q in questions if q.category == "in_scope"]
    adversarial = [q for q in questions if q.category == "adversarial"]

    facts = [
        PolicyFact(
            id=q.id,
            question=q.question,
            answer_contains=q.answer_contains or "",
            source_file=q.source_file or "",
            section=q.section,
        )
        for q in in_scope
    ]

    policy_docs = [
        parse_document(path) for path in sorted((root / "policies").glob("*.txt"))
    ]

    experiments: tuple[
        tuple[
            str,
            ChunkingStrategy,
            int,
            int,
            Literal["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_reranked"],
        ],
        ...,
    ] = (
        ("fixed_800_dense_only", "fixed", 800, 120, "dense_only"),
        ("fixed_800_bm25_only", "fixed", 800, 120, "bm25_only"),
        ("fixed_400_hybrid_rrf", "fixed", 400, 80, "hybrid_rrf"),
        ("recursive_400_hybrid_rrf", "recursive", 400, 80, "hybrid_rrf"),
        (
            "recursive_400_hybrid_reranked",
            "recursive",
            400,
            80,
            "hybrid_rrf_reranked",
        ),
        (
            "semantic_400_hybrid_reranked",
            "semantic",
            400,
            80,
            "hybrid_rrf_reranked",
        ),
    )

    results: list[AblationConfigResult] = []

    for name, strategy, chunk_size, overlap, mode in experiments:
        chunker = DocumentChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            strategy=strategy,
        )
        chunks = [chunk for doc in policy_docs for chunk in chunker.chunk(doc)]
        bm25 = BM25Retriever(chunks)
        dense = _OfflineDenseRetriever(chunks)

        if mode == "dense_only":
            retriever: object = dense
        elif mode == "bm25_only":
            retriever = bm25
        elif mode == "hybrid_rrf":
            retriever = _OfflineHybridRetriever(dense, bm25, reranker=None)
        else:
            retriever = _OfflineHybridRetriever(
                dense, bm25, reranker=CrossEncoderReranker()
            )

        retrieval_report = evaluate_retrieval(retriever, facts, k=k)  # type: ignore[arg-type]
        adversarial_rate = _score_adversarial_queries(adversarial, bm25)

        results.append(
            AblationConfigResult(
                name=name,
                chunk_strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
                retrieval_mode=mode,
                chunk_count=len(chunks),
                mean_recall_at_k=round(retrieval_report.mean_recall_at_k, 4),
                mean_precision_at_k=round(retrieval_report.mean_precision_at_k, 4),
                mean_reciprocal_rank=round(retrieval_report.mean_reciprocal_rank, 4),
                mean_context_precision=round(
                    retrieval_report.mean_context_precision, 4
                ),
                adversarial_pass_rate=round(adversarial_rate, 4),
            )
        )

    best = max(
        results,
        key=lambda item: (
            item.mean_recall_at_k,
            item.mean_reciprocal_rank,
            item.mean_context_precision,
            item.mean_precision_at_k,
        ),
    )

    return AblationReport(
        question_count=len(questions),
        in_scope_count=len(in_scope),
        adversarial_count=len(adversarial),
        results=tuple(results),
        best_config_name=best.name,
    )
