import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from procurement_invoice_intelligence.logging_utils import (
    StructuredJsonFormatter,
    get_logger,
    log_event,
    log_stage,
    request_id_var,
)
from procurement_invoice_intelligence.observability import RequestTracingMiddleware


def _app():
    app = FastAPI()
    app.add_middleware(RequestTracingMiddleware)

    @app.get("/ping")
    async def ping():
        return {"request_id": request_id_var.get()}

    return app


def test_generates_request_id_and_exposes_it_in_context_and_header():
    response = TestClient(_app()).get("/ping")
    header = response.headers["X-Request-ID"]
    assert len(header) == 32
    assert response.json()["request_id"] == header


def test_reuses_safe_supplied_request_id():
    response = TestClient(_app()).get("/ping", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"


def test_rejects_unsafe_supplied_request_id():
    response = TestClient(_app()).get(
        "/ping", headers={"X-Request-ID": "bad id {}"}
    )
    assert response.headers["X-Request-ID"] != "bad id {}"
    assert len(response.headers["X-Request-ID"]) == 32


def test_request_id_is_attached_to_json_logs():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "msg", None, None)
    token = request_id_var.set("rid-1")
    try:
        payload = json.loads(StructuredJsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert payload["request_id"] == "rid-1"


def test_log_stage_emits_duration(caplog):
    logger = get_logger("procurement_invoice_intelligence.test_stage")
    # The package logger does not propagate, so attach caplog's handler directly.
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.INFO)
    try:
        with log_stage(logger, "retrieve", k=5):
            pass
        log_event(logger, logging.INFO, "other")
    finally:
        logger.removeHandler(caplog.handler)
    fields = [
        r.structured_fields for r in caplog.records if hasattr(r, "structured_fields")
    ]
    stage = next(f for f in fields if f["event"] == "stage_completed")
    assert stage["stage"] == "retrieve"
    assert stage["k"] == 5
    assert stage["duration_ms"] >= 0
