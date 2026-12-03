from __future__ import annotations

import time
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field


class LLMTargetConfig(BaseModel):
    """Configuration for a local or cloud LLM target."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key: str | None = None
    input_cost_per_1k: float = Field(default=0.0, ge=0.0)
    output_cost_per_1k: float = Field(default=0.0, ge=0.0)


class LLMCompletionMetrics(BaseModel):
    """Latency, throughput, and cost metrics for one completion call."""

    model_config = ConfigDict(frozen=True)

    target_name: str
    model: str
    content: str
    ttft_ms: float = Field(ge=0.0)
    ttft_measured: bool = False
    usage_reported: bool = False
    total_latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    tokens_per_second: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)


def _estimate_tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped.split()))


class AsyncLLMClient:
    """Unified async LLM client wrapper measuring TTFT, throughput, and cost."""

    def __init__(
        self,
        target: LLMTargetConfig,
        client: Any | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.target = target
        self._http_client: httpx.AsyncClient | None = None
        if client is not None:
            self.client = client
        else:
            self._http_client = httpx.AsyncClient(timeout=timeout_seconds)
            self.client = AsyncOpenAI(
                base_url=target.base_url,
                api_key=target.api_key or "ollama",
                http_client=self._http_client,
            )

    async def aclose(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()

    async def __aenter__(self) -> AsyncLLMClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _compute_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        input_cost = (prompt_tokens / 1000.0) * self.target.input_cost_per_1k
        output_cost = (completion_tokens / 1000.0) * self.target.output_cost_per_1k
        return round(input_cost + output_cost, 8)

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        response_format: dict[str, str] | None = None,
    ) -> LLMCompletionMetrics:
        """Execute a non-streaming async chat completion with timing metrics."""
        start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.target.model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        content = (response.choices[0].message.content or "").strip()

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)

        usage_reported = prompt_tokens is not None and completion_tokens is not None
        if prompt_tokens is None:
            prompt_tokens = sum(_estimate_tokens(m["content"]) for m in messages)
        if completion_tokens is None:
            completion_tokens = _estimate_tokens(content)

        seconds = max(elapsed_ms / 1000.0, 1e-6)
        tps = completion_tokens / seconds

        return LLMCompletionMetrics(
            target_name=self.target.name,
            model=self.target.model,
            content=content,
            # Non-streaming calls cannot observe the first token; ttft_ms is the
            # full latency and ttft_measured=False flags it. Use stream_complete()
            # for a real Time-to-First-Token measurement.
            ttft_ms=round(elapsed_ms, 3),
            ttft_measured=False,
            usage_reported=usage_reported,
            total_latency_ms=round(elapsed_ms, 3),
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            tokens_per_second=round(tps, 3),
            estimated_cost_usd=self._compute_cost(
                int(prompt_tokens), int(completion_tokens)
            ),
        )

    async def stream_complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> LLMCompletionMetrics:
        """Execute a streaming async chat completion measuring Time-to-First-Token."""
        start = time.perf_counter()
        first_token_ms: float | None = None
        chunks: list[str] = []

        stream = await self.client.chat.completions.create(
            model=self.target.model,
            messages=messages,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
        )

        reported_prompt: int | None = None
        reported_completion: int | None = None

        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                reported_prompt = getattr(usage, "prompt_tokens", None)
                reported_completion = getattr(usage, "completion_tokens", None)
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            piece = getattr(delta, "content", None)
            if not isinstance(piece, str) or not piece:
                continue
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - start) * 1000.0
            chunks.append(piece)

        total_ms = (time.perf_counter() - start) * 1000.0
        if first_token_ms is None:
            first_token_ms = total_ms

        content = "".join(chunks).strip()
        usage_reported = reported_prompt is not None and reported_completion is not None
        prompt_tokens = (
            int(reported_prompt)
            if reported_prompt is not None
            else sum(_estimate_tokens(m["content"]) for m in messages)
        )
        completion_tokens = (
            int(reported_completion)
            if reported_completion is not None
            else _estimate_tokens(content)
        )
        # Decode throughput: tokens after the first one over the generation window.
        generation_seconds = max((total_ms - first_token_ms) / 1000.0, 1e-6)
        seconds = (
            generation_seconds
            if first_token_ms < total_ms and completion_tokens > 1
            else max(total_ms / 1000.0, 1e-6)
        )

        return LLMCompletionMetrics(
            target_name=self.target.name,
            model=self.target.model,
            content=content,
            ttft_ms=round(first_token_ms, 3),
            ttft_measured=any(chunks),
            usage_reported=usage_reported,
            total_latency_ms=round(total_ms, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_per_second=round(completion_tokens / seconds, 3),
            estimated_cost_usd=self._compute_cost(prompt_tokens, completion_tokens),
        )
