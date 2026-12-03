from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from procurement_invoice_intelligence.llm_client import (
    AsyncLLMClient,
    LLMCompletionMetrics,
    LLMTargetConfig,
)


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    expected_contains: tuple[str, ...] = ()


class TargetBenchmarkSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_name: str
    model: str
    case_count: int
    mean_ttft_ms: float | None
    ttft_measured_count: int = 0
    usage_reported_count: int = 0
    mean_total_latency_ms: float
    mean_tokens_per_second: float
    total_cost_usd: float
    quality_pass_rate: float


class BenchmarkReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    summaries: tuple[TargetBenchmarkSummary, ...]
    results: tuple[LLMCompletionMetrics, ...]


def _passes_quality(content: str, expected_contains: Sequence[str]) -> bool:
    if not content.strip():
        return False
    lowered = content.casefold()
    return all(phrase.casefold() in lowered for phrase in expected_contains)


async def benchmark_llm_targets(
    targets: Sequence[LLMTargetConfig],
    cases: Sequence[BenchmarkCase],
    client_factory: Callable[[LLMTargetConfig], AsyncLLMClient] | None = None,
    stream: bool = True,
) -> BenchmarkReport:
    """Benchmark local and/or cloud LLM targets on TTFT, throughput, cost, quality."""
    if not targets:
        raise ValueError("At least one LLM target is required.")
    if not cases:
        raise ValueError("At least one benchmark case is required.")

    factory = client_factory or (lambda target: AsyncLLMClient(target))
    all_results: list[LLMCompletionMetrics] = []
    summaries: list[TargetBenchmarkSummary] = []

    for target in targets:
        client = factory(target)
        target_results: list[LLMCompletionMetrics] = []
        quality_passes = 0

        try:
            for case in cases:
                messages = [{"role": "user", "content": case.prompt}]
                metrics = (
                    await client.stream_complete(messages)
                    if stream
                    else await client.complete(messages)
                )
                target_results.append(metrics)
                all_results.append(metrics)
                if _passes_quality(metrics.content, case.expected_contains):
                    quality_passes += 1
        finally:
            await client.aclose()

        count = len(target_results)
        measured = [r.ttft_ms for r in target_results if r.ttft_measured]
        summaries.append(
            TargetBenchmarkSummary(
                target_name=target.name,
                model=target.model,
                case_count=count,
                mean_ttft_ms=(
                    round(sum(measured) / len(measured), 3) if measured else None
                ),
                ttft_measured_count=len(measured),
                usage_reported_count=sum(
                    1 for r in target_results if r.usage_reported
                ),
                mean_total_latency_ms=round(
                    sum(r.total_latency_ms for r in target_results) / count, 3
                ),
                mean_tokens_per_second=round(
                    sum(r.tokens_per_second for r in target_results) / count, 3
                ),
                total_cost_usd=round(
                    sum(r.estimated_cost_usd for r in target_results), 8
                ),
                quality_pass_rate=quality_passes / count,
            )
        )

    return BenchmarkReport(
        summaries=tuple(summaries),
        results=tuple(all_results),
    )
