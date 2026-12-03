from decimal import Decimal

import pytest

from procurement_invoice_intelligence.models import (
    InvoiceLineItem,
    InvoiceRecord,
)
from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.storage import InvoiceRepository
from procurement_invoice_intelligence.tools import InvoiceLookupTool
from procurement_invoice_intelligence.validation import InvoiceValidationResult


def make_result(
    invoice_number: str = "INV-300",
    vendor_name: str = "Northwind Supplies",
) -> InvoiceProcessingResult:
    invoice = InvoiceRecord(
        invoice_number=invoice_number,
        vendor_name=vendor_name,
        invoice_date="2026-11-15",
        currency="USD",
        line_items=[
            InvoiceLineItem(
                description="Paper",
                quantity=Decimal("2"),
                unit_price=Decimal("10"),
                line_total=Decimal("20"),
            )
        ],
        subtotal=Decimal("20"),
        tax_total=Decimal("2"),
        total=Decimal("22"),
    )

    return InvoiceProcessingResult(
        invoice=invoice,
        validation=InvoiceValidationResult(is_valid=True, issues=()),
    )


def test_lookup_tool_finds_invoice_by_number(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    repository.save(make_result())
    tool = InvoiceLookupTool(repository)

    result = tool.by_invoice_number("INV-300")

    assert result.found is True
    assert len(result.invoices) == 1
    assert result.invoices[0].invoice.invoice_number == "INV-300"


def test_lookup_tool_returns_not_found_for_unknown_invoice(tmp_path) -> None:
    tool = InvoiceLookupTool(InvoiceRepository(tmp_path / "invoices.db"))

    result = tool.by_invoice_number("INV-MISSING")

    assert result.found is False
    assert result.invoices == ()


def test_lookup_tool_finds_vendor_invoices(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    repository.save(make_result("INV-301"))
    repository.save(make_result("INV-302"))
    tool = InvoiceLookupTool(repository)

    result = tool.by_vendor("Northwind Supplies")

    assert result.found is True
    assert len(result.invoices) == 2


@pytest.mark.parametrize("value", ["", "   "])
def test_lookup_tool_rejects_empty_search_values(tmp_path, value: str) -> None:
    tool = InvoiceLookupTool(InvoiceRepository(tmp_path / "invoices.db"))

    with pytest.raises(ValueError):
        tool.by_invoice_number(value)

    with pytest.raises(ValueError):
        tool.by_vendor(value)
