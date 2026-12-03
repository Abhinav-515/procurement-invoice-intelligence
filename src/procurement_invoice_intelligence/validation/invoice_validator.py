from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.models import InvoiceRecord


class InvoiceValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    field: str
    message: str


class InvoiceValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    is_valid: bool
    issues: tuple[InvoiceValidationIssue, ...]


def validate_invoice(invoice: InvoiceRecord) -> InvoiceValidationResult:
    issues: list[InvoiceValidationIssue] = []

    for index, item in enumerate(invoice.line_items):
        expected_total = item.quantity * item.unit_price

        if item.line_total != expected_total:
            issues.append(
                InvoiceValidationIssue(
                    code="LINE_TOTAL_MISMATCH",
                    field=f"line_items[{index}].line_total",
                    message=(
                        f"Expected {expected_total} from quantity "
                        f"and unit price, received {item.line_total}."
                    ),
                )
            )

    calculated_subtotal = sum(
        (item.line_total for item in invoice.line_items),
        start=invoice.subtotal * 0,
    )

    if invoice.subtotal != calculated_subtotal:
        issues.append(
            InvoiceValidationIssue(
                code="SUBTOTAL_MISMATCH",
                field="subtotal",
                message=(
                    f"Expected {calculated_subtotal} from line items, "
                    f"received {invoice.subtotal}."
                ),
            )
        )

    calculated_total = invoice.subtotal + invoice.tax_total

    if invoice.total != calculated_total:
        issues.append(
            InvoiceValidationIssue(
                code="INVOICE_TOTAL_MISMATCH",
                field="total",
                message=(
                    f"Expected {calculated_total} from subtotal and tax, "
                    f"received {invoice.total}."
                ),
            )
        )

    if invoice.due_date is not None and invoice.due_date < invoice.invoice_date:
        issues.append(
            InvoiceValidationIssue(
                code="DUE_DATE_BEFORE_INVOICE_DATE",
                field="due_date",
                message="Due date is earlier than the invoice date.",
            )
        )

    return InvoiceValidationResult(
        is_valid=not issues,
        issues=tuple(issues),
    )
