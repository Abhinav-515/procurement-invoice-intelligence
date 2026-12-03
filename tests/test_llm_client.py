from types import SimpleNamespace

import pytest

from procurement_invoice_intelligence.evaluation.benchmark import (
    BenchmarkCase,
    benchmark_llm_targets,
)
from procurement_invoice_intelligence.llm_client import (
    AsyncLLMClient,
    LLMTargetConfig,
)

TARGET = LLMTargetConfig(
    name="local",
    base_url="http://localhost:11434/v1",
    model="llama3.2:3b",
    input_cost_per_1k=1.0,
    output_cost_per_1k=2.0,
)


def _chunk(text=None, usage=None):
    choices = (
        [SimpleNamespace(delta=SimpleNamespace(content=text))]
        if text is not None
        else []
    )
    return SimpleNamespace(choices=choices, usage=usage)


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for chunk in self._chunks:
            yield chunk


class _FakeCompletions:
    def __init__(self, stream_chunks=None, response=None):
        self.stream_chunks = stream_chunks
        self.response = response
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return _FakeStream(self.stream_chunks)
        return self.response


def _client(completions):
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return AsyncLLMClient(TARGET, client=fake)


async def test_stream_complete_uses_reported_usage_and_measures_ttft():
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=500)
    completions = _FakeCompletions(
        stream_chunks=[_chunk("Hello "), _chunk("world"), _chunk(usage=usage)]
    )

    metrics = await _client(completions).stream_complete(
        [{"role": "user", "content": "hi"}]
    )

    assert metrics.content == "Hello world"
    assert metrics.ttft_measured is True
    assert metrics.usage_reported is True
    assert metrics.prompt_tokens == 1000
    assert metrics.completion_tokens == 500
    assert metrics.estimated_cost_usd == pytest.approx(1.0 + 1.0)
    assert completions.calls[0]["stream_options"] == {"include_usage": True}
    assert metrics.ttft_ms <= metrics.total_latency_ms


async def test_stream_complete_estimates_tokens_when_usage_missing():
    completions = _FakeCompletions(stream_chunks=[_chunk("one two three")])

    metrics = await _client(completions).stream_complete(
        [{"role": "user", "content": "a b"}]
    )

    assert metrics.usage_reported is False
    assert metrics.completion_tokens == 3
    assert metrics.prompt_tokens == 2


async def test_complete_flags_ttft_as_not_measured():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=" answer "))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
    )
    completions = _FakeCompletions(response=response)

    metrics = await _client(completions).complete([{"role": "user", "content": "q"}])

    assert metrics.content == "answer"
    assert metrics.ttft_measured is False
    assert metrics.usage_reported is True
    assert metrics.ttft_ms == metrics.total_latency_ms


async def test_benchmark_reports_none_ttft_for_non_streaming_runs():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Paris"))],
        usage=None,
    )

    def factory(target):
        return _client(_FakeCompletions(response=response))

    report = await benchmark_llm_targets(
        [TARGET],
        [BenchmarkCase(id="c1", prompt="Capital?", expected_contains=("paris",))],
        client_factory=factory,
        stream=False,
    )

    summary = report.summaries[0]
    assert summary.mean_ttft_ms is None
    assert summary.ttft_measured_count == 0
    assert summary.quality_pass_rate == 1.0


async def test_benchmark_averages_ttft_for_streaming_runs():
    def factory(target):
        return _client(_FakeCompletions(stream_chunks=[_chunk("Paris")]))

    report = await benchmark_llm_targets(
        [TARGET],
        [BenchmarkCase(id="c1", prompt="Capital?", expected_contains=("paris",))],
        client_factory=factory,
        stream=True,
    )

    assert report.summaries[0].ttft_measured_count == 1
    assert report.summaries[0].mean_ttft_ms is not None


async def test_benchmark_requires_targets_and_cases():
    with pytest.raises(ValueError):
        await benchmark_llm_targets([], [BenchmarkCase(id="a", prompt="p")])
    with pytest.raises(ValueError):
        await benchmark_llm_targets([TARGET], [])
