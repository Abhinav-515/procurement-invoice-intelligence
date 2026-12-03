from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from procurement_invoice_intelligence.models import (
    InvoiceLineItem,
    InvoiceRecord,
)


@pytest.fixture
def valid_invoice_data() -> dict:
    return {
        "invoice_number": "INV-2026-001",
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
        "source_document": "invoice_001.pdf",
    }


def test_invoice_record_accepts_valid_data(valid_invoice_data: dict) -> None:
    invoice = InvoiceRecord.model_validate(valid_invoice_data)

    assert invoice.invoice_number == "INV-2026-001"
    assert invoice.vendor_name == "Acme Supplies"
    assert invoice.invoice_date == date(2026, 11, 15)
    assert invoice.total == Decimal("330.00")
    assert invoice.line_items[0].quantity == Decimal("2")


def test_currency_is_normalized(valid_invoice_data: dict) -> None:
    valid_invoice_data["currency"] = " usd "

    invoice = InvoiceRecord.model_validate(valid_invoice_data)

    assert invoice.currency == "USD"


def test_invoice_rejects_missing_invoice_number(
    valid_invoice_data: dict,
) -> None:
    del valid_invoice_data["invoice_number"]

    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(valid_invoice_data)


def test_invoice_rejects_empty_line_items(
    valid_invoice_data: dict,
) -> None:
    valid_invoice_data["line_items"] = []

    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(valid_invoice_data)


def test_invoice_rejects_invalid_currency(
    valid_invoice_data: dict,
) -> None:
    valid_invoice_data["currency"] = "US"

    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(valid_invoice_data)


def test_line_item_rejects_non_positive_quantity() -> None:
    with pytest.raises(ValidationError):
        InvoiceLineItem(
            description="Office chairs",
            quantity="0",
            unit_price="150.00",
            line_total="0.00",
        )


def test_invoice_preserves_arithmetic_discrepancies(
    valid_invoice_data: dict,
) -> None:
    valid_invoice_data["total"] = "500.00"

    invoice = InvoiceRecord.model_validate(valid_invoice_data)

    assert invoice.total == Decimal("500.00")
    assert invoice.subtotal + invoice.tax_total != invoice.total


def test_invoice_rejects_unexpected_fields(
    valid_invoice_data: dict,
) -> None:
    valid_invoice_data["payment_status"] = "paid"

    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(valid_invoice_data)
