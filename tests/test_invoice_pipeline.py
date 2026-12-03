import json
from pathlib import Path
from types import SimpleNamespace

from procurement_invoice_intelligence.pipeline import InvoicePipeline


class FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content

    def create(self, **kwargs: object) -> SimpleNamespace:
        message = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class FakeClient:
    def __init__(self, content: str) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(content))


def invoice_response() -> str:
    return json.dumps(
        {
            "invoice_number": "INV-100",
            "vendor_name": "Acme Supplies",
            "vendor_id": "VEND-100",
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
    )


def test_processes_invoice_end_to_end(tmp_path: Path) -> None:
    source = tmp_path / "invoice.txt"
    source.write_text(
        "Invoice INV-100\nVendor: Acme Supplies\nTotal: USD 330.00",
        encoding="utf-8",
    )

    pipeline = InvoicePipeline(
        client=FakeClient(invoice_response()),
        model="test-model",
    )

    result = pipeline.process(source)

    assert result.invoice.invoice_number == "INV-100"
    assert result.invoice.vendor_name == "Acme Supplies"
    assert result.invoice.source_document == str(source.resolve())
    assert result.validation.is_valid is True
    assert result.validation.issues == ()


def test_returns_validation_issues_for_inconsistent_invoice(
    tmp_path: Path,
) -> None:
    source = tmp_path / "invoice.txt"
    source.write_text("Invoice INV-100", encoding="utf-8")

    data = json.loads(invoice_response())
    data["total"] = "400.00"

    pipeline = InvoicePipeline(
        client=FakeClient(json.dumps(data)),
        model="test-model",
    )

    result = pipeline.process(source)

    assert result.invoice.invoice_number == "INV-100"
    assert result.validation.is_valid is False
    assert result.validation.issues[0].code == "INVOICE_TOTAL_MISMATCH"


def test_persists_invoice_when_repository_is_configured(
    tmp_path: Path,
) -> None:
    from procurement_invoice_intelligence.storage import InvoiceRepository

    source = tmp_path / "invoice.txt"
    source.write_text("Invoice INV-100", encoding="utf-8")
    repository = InvoiceRepository(tmp_path / "invoices.db")

    pipeline = InvoicePipeline(
        client=FakeClient(invoice_response()),
        model="test-model",
        repository=repository,
    )

    result = pipeline.process(source)

    assert result.record_id is not None

    retrieved = repository.get(result.record_id)

    assert retrieved is not None
    assert retrieved.invoice.invoice_number == "INV-100"
    assert retrieved.validation.is_valid is True
    assert retrieved.record_id == result.record_id
