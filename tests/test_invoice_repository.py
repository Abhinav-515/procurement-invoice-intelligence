from decimal import Decimal

from procurement_invoice_intelligence.models import (
    InvoiceLineItem,
    InvoiceRecord,
)
from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.storage import InvoiceRepository
from procurement_invoice_intelligence.validation import (
    InvoiceValidationIssue,
    InvoiceValidationResult,
)


def make_result(valid: bool = True) -> InvoiceProcessingResult:
    invoice = InvoiceRecord(
        invoice_number="INV-200",
        vendor_name="Acme Supplies",
        vendor_id="VEND-200",
        invoice_date="2026-11-15",
        due_date="2026-12-15",
        currency="USD",
        line_items=[
            InvoiceLineItem(
                description="Office chairs",
                quantity=Decimal("2"),
                unit_price=Decimal("150.00"),
                line_total=Decimal("300.00"),
            )
        ],
        subtotal=Decimal("300.00"),
        tax_total=Decimal("30.00"),
        total=Decimal("330.00"),
        source_document="/samples/invoices/invoice_200.txt",
    )

    issues = (
        (
            InvoiceValidationIssue(
                code="INVOICE_TOTAL_MISMATCH",
                field="total",
                message="Expected 330.00, received 400.00.",
            ),
        )
        if not valid
        else ()
    )

    return InvoiceProcessingResult(
        invoice=invoice,
        validation=InvoiceValidationResult(
            is_valid=valid,
            issues=issues,
        ),
    )


def test_saves_and_retrieves_invoice(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    original = make_result()

    invoice_id = repository.save(original)
    retrieved = repository.get(invoice_id)

    assert retrieved is not None
    assert retrieved.invoice.invoice_number == "INV-200"
    assert retrieved.invoice.vendor_name == "Acme Supplies"
    assert retrieved.invoice.total == Decimal("330.00")
    assert retrieved.invoice.source_document == ("/samples/invoices/invoice_200.txt")
    assert retrieved.validation.is_valid is True
    assert retrieved.validation.issues == ()


def test_preserves_validation_issues(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")

    invoice_id = repository.save(make_result(valid=False))
    retrieved = repository.get(invoice_id)

    assert retrieved is not None
    assert retrieved.validation.is_valid is False
    assert retrieved.validation.issues[0].code == "INVOICE_TOTAL_MISMATCH"


def test_returns_none_for_unknown_invoice_id(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")

    assert repository.get(999) is None


def test_persists_invoice_across_repository_instances(tmp_path) -> None:
    database_path = tmp_path / "invoices.db"
    first_repository = InvoiceRepository(database_path)

    invoice_id = first_repository.save(make_result())

    second_repository = InvoiceRepository(database_path)
    retrieved = second_repository.get(invoice_id)

    assert retrieved is not None
    assert retrieved.invoice.invoice_number == "INV-200"


def test_finds_invoice_by_exact_number_case_insensitively(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    repository.save(make_result())

    retrieved = repository.find_by_invoice_number("inv-200")

    assert retrieved is not None
    assert retrieved.invoice.invoice_number == "INV-200"
    assert retrieved.invoice.vendor_name == "Acme Supplies"


def test_returns_none_for_unknown_invoice_number(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")

    assert repository.find_by_invoice_number("INV-MISSING") is None


def test_finds_all_invoices_for_vendor_case_insensitively(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    first = make_result()
    second = make_result()

    repository.save(first)
    repository.save(second)

    results = repository.find_by_vendor("ACME SUPPLIES")

    assert len(results) == 2
    assert all(item.invoice.vendor_name == "Acme Supplies" for item in results)
    assert all(item.record_id is not None for item in results)
    assert results[0].record_id > results[1].record_id


def test_returns_empty_list_for_unknown_vendor(tmp_path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")

    assert repository.find_by_vendor("Unknown Vendor") == []
