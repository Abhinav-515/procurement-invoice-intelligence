import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from procurement_invoice_intelligence.extraction import (
    InvoiceExtractionError,
    InvoiceExtractor,
)
from procurement_invoice_intelligence.ingestion import ExtractedDocument


@pytest.fixture
def document() -> ExtractedDocument:
    return ExtractedDocument(
        source_path="/samples/invoices/invoice_001.txt",
        file_type="txt",
        text="Invoice INV-001 from Acme Supplies. Total: USD 330.00.",
        sections=("Invoice INV-001 from Acme Supplies. Total: USD 330.00.",),
    )


@pytest.fixture
def invoice_data() -> dict:
    return {
        "invoice_number": "INV-001",
        "vendor_name": "Acme Supplies",
        "vendor_id": "VEND-001",
        "invoice_date": "2026-11-15",
        "due_date": "2026-12-15",
        "currency": "USD",
        "line_items": [
            {
                "description": "Office chairs",
                "quantity": "2",
                "unit_price": "150.00",
                "line_total": "300.00",
            }
        ],
        "subtotal": "300.00",
        "tax_total": "30.00",
        "total": "330.00",
    }


class FakeCompletions:
    def __init__(self, content: str | None = None, error: Exception | None = None):
        self.content = content
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)

        if self.error is not None:
            raise self.error

        message = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class FakeClient:
    def __init__(self, content: str | None = None, error: Exception | None = None):
        self.completions = FakeCompletions(content, error)
        self.chat = SimpleNamespace(completions=self.completions)


def test_extracts_valid_invoice(
    document: ExtractedDocument,
    invoice_data: dict,
) -> None:
    client = FakeClient(json.dumps(invoice_data))
    extractor = InvoiceExtractor(client, model="test-model")

    invoice = extractor.extract(document)

    assert invoice.invoice_number == "INV-001"
    assert invoice.vendor_name == "Acme Supplies"
    assert invoice.total == Decimal("330.00")
    assert invoice.source_document == document.source_path


def test_extraction_uses_configured_model_and_json_mode(
    document: ExtractedDocument,
    invoice_data: dict,
) -> None:
    client = FakeClient(json.dumps(invoice_data))
    extractor = InvoiceExtractor(client, model="local-model")

    extractor.extract(document)

    call = client.completions.calls[0]
    assert call["model"] == "local-model"
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0


def test_source_path_cannot_be_overridden_by_model(
    document: ExtractedDocument,
    invoice_data: dict,
) -> None:
    invoice_data["source_document"] = "invented.pdf"
    client = FakeClient(json.dumps(invoice_data))
    extractor = InvoiceExtractor(client, model="test-model")

    invoice = extractor.extract(document)

    assert invoice.source_document == document.source_path


def test_rejects_invalid_json(document: ExtractedDocument) -> None:
    extractor = InvoiceExtractor(FakeClient("not json"), model="test-model")

    with pytest.raises(InvoiceExtractionError, match="valid JSON"):
        extractor.extract(document)


def test_rejects_non_object_json(document: ExtractedDocument) -> None:
    extractor = InvoiceExtractor(FakeClient('["invoice"]'), model="test-model")

    with pytest.raises(InvoiceExtractionError, match="JSON object"):
        extractor.extract(document)


def test_rejects_schema_invalid_response(
    document: ExtractedDocument,
    invoice_data: dict,
) -> None:
    del invoice_data["invoice_number"]
    extractor = InvoiceExtractor(
        FakeClient(json.dumps(invoice_data)),
        model="test-model",
    )

    with pytest.raises(InvoiceExtractionError, match="required schema"):
        extractor.extract(document)


def test_rejects_empty_response(document: ExtractedDocument) -> None:
    extractor = InvoiceExtractor(FakeClient("  "), model="test-model")

    with pytest.raises(InvoiceExtractionError, match="empty"):
        extractor.extract(document)


def test_wraps_client_errors(document: ExtractedDocument) -> None:
    client = FakeClient(error=RuntimeError("connection failed"))
    extractor = InvoiceExtractor(client, model="test-model")

    with pytest.raises(InvoiceExtractionError, match="request failed"):
        extractor.extract(document)


def test_rejects_empty_model_name() -> None:
    with pytest.raises(ValueError, match="Model name"):
        InvoiceExtractor(FakeClient("{}"), model=" ")
