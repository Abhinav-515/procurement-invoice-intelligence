import io
import json
import logging
from pathlib import Path

import pytest

from procurement_invoice_intelligence.logging_utils import (
    StructuredJsonFormatter,
    configure_logging,
    get_logger,
    log_event,
)
from procurement_invoice_intelligence.storage import (
    ConversationStore,
    ConversationTurn,
)


def test_structured_json_formatter_outputs_valid_json() -> None:
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="procurement_invoice_intelligence.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="invoice_processed",
        args=(),
        exc_info=None,
    )
    record.structured_fields = {"event": "invoice_processed", "invoice_number": "INV-1"}

    parsed = json.loads(formatter.format(record))

    assert parsed["level"] == "INFO"
    assert parsed["event"] == "invoice_processed"
    assert parsed["invoice_number"] == "INV-1"
    assert "timestamp" in parsed


def test_configure_logging_and_log_event() -> None:
    package_logger = logging.getLogger("procurement_invoice_intelligence")
    package_logger.handlers.clear()

    configure_logging("INFO")
    assert len(package_logger.handlers) == 1
    handler = package_logger.handlers[0]
    assert isinstance(handler.formatter, StructuredJsonFormatter)

    buffer = io.StringIO()
    handler.setStream(buffer)
    try:
        logger = get_logger("procurement_invoice_intelligence.test_event")
        log_event(logger, logging.INFO, "sample_event", count=3)

        lines = [line for line in buffer.getvalue().splitlines() if line.strip()]
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["event"] == "sample_event"
        assert parsed["count"] == 3
    finally:
        package_logger.handlers.clear()


def test_conversation_store_persists_turns_in_chronological_order(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "conversations.db"
    store = ConversationStore(db_path)

    store.append_turn("sess-1", ConversationTurn(role="user", content="First question"))
    store.append_turn(
        "sess-1",
        ConversationTurn(
            role="assistant",
            content="First answer",
            route="invoice_lookup",
            invoice_number="INV-5501",
        ),
    )
    store.append_turn("sess-2", ConversationTurn(role="user", content="Other session"))

    reopened = ConversationStore(db_path)
    history = reopened.get_history("sess-1")

    assert len(history) == 2
    assert history[0].content == "First question"
    assert history[1].invoice_number == "INV-5501"
    assert len(reopened.get_history("sess-1", limit=1)) == 1
    assert reopened.get_history("sess-1", limit=1)[0].content == "First answer"


def test_conversation_store_clear_deletes_only_target_session() -> None:
    store = ConversationStore(":memory:")
    store.append_turn("a", ConversationTurn(role="user", content="Hello"))
    store.append_turn("b", ConversationTurn(role="user", content="World"))

    deleted = store.clear("a")

    assert deleted == 1
    assert store.get_history("a") == ()
    assert len(store.get_history("b")) == 1


@pytest.mark.parametrize("bad_id", ["", "   "])
def test_conversation_store_rejects_empty_ids(bad_id: str) -> None:
    store = ConversationStore(":memory:")

    with pytest.raises(ValueError):
        store.append_turn(bad_id, ConversationTurn(role="user", content="Hi"))

    with pytest.raises(ValueError):
        store.get_history(bad_id)

    with pytest.raises(ValueError):
        store.clear(bad_id)
