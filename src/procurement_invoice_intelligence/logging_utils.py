from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        request_id = request_id_var.get()
        if request_id is not None:
            payload["request_id"] = request_id

        structured_fields = getattr(record, "structured_fields", None)
        if isinstance(structured_fields, dict):
            payload.update(structured_fields)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: str | int = "INFO") -> None:
    """Configure root logging with structured JSON formatting if unconfigured."""
    root = logging.getLogger("procurement_invoice_intelligence")
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        root.addHandler(handler)
        root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a package-scoped logger."""
    return logging.getLogger(name)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> None:
    """Emit a structured log event with arbitrary JSON-serializable fields."""
    logger.log(level, event, extra={"structured_fields": {"event": event, **fields}})


@contextmanager
def log_stage(logger: logging.Logger, stage: str, **fields: Any) -> Iterator[None]:
    """Log the duration of a pipeline stage (retrieve, generate, ...) in ms."""
    start = time.perf_counter()
    try:
        yield
    finally:
        log_event(
            logger,
            logging.INFO,
            "stage_completed",
            stage=stage,
            duration_ms=round((time.perf_counter() - start) * 1000.0, 3),
            **fields,
        )
