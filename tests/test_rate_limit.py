import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from procurement_invoice_intelligence.rate_limit import (
    RateLimitMiddleware,
    SlidingWindowRateLimiter,
)


def test_limiter_blocks_after_max_and_reports_retry_after():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.check("k") == (True, 1, 0)
    assert limiter.check("k")[0] is True
    allowed, remaining, retry_after = limiter.check("k")
    assert (allowed, remaining) == (False, 0)
    assert retry_after >= 1


def test_limiter_keys_are_independent():
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=60)
    assert limiter.check("a")[0] is True
    assert limiter.check("b")[0] is True


def test_limiter_rejects_invalid_config():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(0, 60)
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(1, 0)


def test_middleware_returns_429_and_exempts_health():
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, max_requests=1, window_seconds=60)

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    client = TestClient(app)
    assert client.get("/ping").status_code == 200
    blocked = client.get("/ping")
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
