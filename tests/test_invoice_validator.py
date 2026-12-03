from decimal import Decimal

from procurement_invoice_intelligence.models import InvoiceRecord
from procurement_invoice_intelligence.validation import validate_invoice


def make_invoice(**overrides: object) -> InvoiceRecord:
    data: dict = {
        "invoice_number": "INV-2026-001",
        "vendor_name": "Acme Supplies",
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
    data.update(overrides)
    return InvoiceRecord.model_validate(data)


def test_valid_invoice_has_no_issues() -> None:
    result = validate_invoice(make_invoice())

    assert result.is_valid
    assert result.issues == ()


def test_detects_line_total_mismatch() -> None:
    invoice = make_invoice(
        line_items=[
            {
                "description": "Office chairs",
                "quantity": "2",
                "unit_price": "150.00",
                "line_total": "250.00",
            }
        ],
        subtotal="250.00",
        total="280.00",
    )

    result = validate_invoice(invoice)

    assert not result.is_valid
    assert "LINE_TOTAL_MISMATCH" in [issue.code for issue in result.issues]


def test_detects_subtotal_mismatch() -> None:
    result = validate_invoice(make_invoice(subtotal="310.00", total="340.00"))

    assert "SUBTOTAL_MISMATCH" in [issue.code for issue in result.issues]


def test_detects_invoice_total_mismatch() -> None:
    result = validate_invoice(make_invoice(total="500.00"))

    assert "INVOICE_TOTAL_MISMATCH" in [issue.code for issue in result.issues]


def test_detects_due_date_before_invoice_date() -> None:
    result = validate_invoice(make_invoice(due_date="2026-11-01"))

    assert "DUE_DATE_BEFORE_INVOICE_DATE" in [issue.code for issue in result.issues]


def test_reports_multiple_discrepancies() -> None:
    invoice = make_invoice(
        due_date="2026-11-01",
        subtotal="310.00",
        total="500.00",
    )

    result = validate_invoice(invoice)

    codes = {issue.code for issue in result.issues}
    assert codes == {
        "SUBTOTAL_MISMATCH",
        "INVOICE_TOTAL_MISMATCH",
        "DUE_DATE_BEFORE_INVOICE_DATE",
    }


def test_validation_does_not_modify_invoice() -> None:
    invoice = make_invoice()
    original_total = invoice.total
    original_line_total = invoice.line_items[0].line_total

    validate_invoice(invoice)

    assert invoice.total == original_total
    assert invoice.line_items[0].line_total == original_line_total


def test_validation_uses_decimal_arithmetic() -> None:
    invoice = make_invoice(
        line_items=[
            {
                "description": "Item A",
                "quantity": "3",
                "unit_price": "0.10",
                "line_total": "0.30",
            }
        ],
        subtotal="0.30",
        tax_total="0.03",
        total="0.33",
    )

    result = validate_invoice(invoice)

    assert result.is_valid
    assert invoice.total == Decimal("0.33")


def test_issue_details_are_machine_readable() -> None:
    invoice = make_invoice(total="500.00")

    result = validate_invoice(invoice)
    issue = result.issues[0]

    assert issue.code == "INVOICE_TOTAL_MISMATCH"
    assert issue.field == "total"
    assert "Expected 330.00" in issue.message
