from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from procurement_invoice_intelligence.models import InvoiceLineItem, InvoiceRecord
from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.storage import InvoiceRepository
from procurement_invoice_intelligence.tools import InvoiceQuery, InvoiceQueryTool
from procurement_invoice_intelligence.validation import (
    InvoiceValidationIssue,
    InvoiceValidationResult,
)
from tests.test_sample_fixtures import SAMPLES, build_pipeline


def make_result(
    invoice_number: str = "INV-1",
    vendor_name: str = "Northwind Supplies",
    currency: str = "USD",
    total: str = "100.00",
    invoice_date: str = "2026-03-01",
    issue_codes: tuple[str, ...] = (),
) -> InvoiceProcessingResult:
    amount = Decimal(total)
    invoice = InvoiceRecord(
        invoice_number=invoice_number,
        vendor_name=vendor_name,
        invoice_date=invoice_date,
        currency=currency,
        line_items=[
            InvoiceLineItem(
                description="Item",
                quantity=Decimal("1"),
                unit_price=amount,
                line_total=amount,
            )
        ],
        subtotal=amount,
        tax_total=Decimal("0"),
        total=amount,
    )
    issues = tuple(
        InvoiceValidationIssue(code=code, field="total", message="Planted issue.")
        for code in issue_codes
    )

    return InvoiceProcessingResult(
        invoice=invoice,
        validation=InvoiceValidationResult(is_valid=not issues, issues=issues),
    )


def build_tool(tmp_path: Path, *results: InvoiceProcessingResult) -> InvoiceQueryTool:
    repository = InvoiceRepository(tmp_path / "invoices.db")

    for result in results:
        repository.save(result)

    return InvoiceQueryTool(repository)


def numbers(result: object) -> list[str]:
    return [item.invoice.invoice_number for item in result.invoices]


def test_empty_query_returns_all_invoices_newest_first(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path, make_result("INV-1"), make_result("INV-2"), make_result("INV-3")
    )

    result = tool.query(InvoiceQuery())

    assert result.matched_count == 3
    assert numbers(result) == ["INV-3", "INV-2", "INV-1"]


def test_returns_empty_result_when_nothing_matches(tmp_path: Path) -> None:
    tool = build_tool(tmp_path, make_result())

    result = tool.query(InvoiceQuery(vendor_name="Unknown Vendor"))

    assert result.matched_count == 0
    assert result.invoices == ()
    assert result.totals_by_currency == {}


def test_filters_by_vendor_case_insensitively(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", vendor_name="Northwind Supplies"),
        make_result("INV-2", vendor_name="Apex Services"),
    )

    result = tool.query(InvoiceQuery(vendor_name="  northwind supplies "))

    assert numbers(result) == ["INV-1"]


def test_filters_by_currency_and_normalises_case(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", currency="USD"),
        make_result("INV-2", currency="EUR"),
    )

    result = tool.query(InvoiceQuery(currency="eur"))

    assert numbers(result) == ["INV-2"]


def test_date_range_is_inclusive(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", invoice_date="2026-03-01"),
        make_result("INV-2", invoice_date="2026-03-15"),
        make_result("INV-3", invoice_date="2026-04-01"),
    )

    result = tool.query(
        InvoiceQuery(date_from=date(2026, 3, 1), date_to=date(2026, 3, 15))
    )

    assert sorted(numbers(result)) == ["INV-1", "INV-2"]


def test_amount_filters_compare_numbers_not_strings(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-SMALL", total="500.00"),
        make_result("INV-LARGE", total="1200.00"),
    )

    above = tool.query(InvoiceQuery(min_total=Decimal("600")))
    below = tool.query(InvoiceQuery(max_total=Decimal("600")))
    exact = tool.query(
        InvoiceQuery(min_total=Decimal("500.00"), max_total=Decimal("500.00"))
    )

    assert numbers(above) == ["INV-LARGE"]
    assert numbers(below) == ["INV-SMALL"]
    assert numbers(exact) == ["INV-SMALL"]


def test_filters_by_validation_status(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-OK"),
        make_result("INV-BAD", issue_codes=("SUBTOTAL_MISMATCH",)),
    )

    assert numbers(tool.query(InvoiceQuery(is_valid=True))) == ["INV-OK"]
    assert numbers(tool.query(InvoiceQuery(is_valid=False))) == ["INV-BAD"]


def test_filters_by_issue_code(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", issue_codes=("SUBTOTAL_MISMATCH",)),
        make_result("INV-2", issue_codes=("LINE_TOTAL_MISMATCH",)),
        make_result("INV-3"),
    )

    result = tool.query(InvoiceQuery(issue_code="subtotal_mismatch"))

    assert numbers(result) == ["INV-1"]


def test_combines_filters_with_and(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", vendor_name="Apex", currency="USD", total="900.00"),
        make_result("INV-2", vendor_name="Apex", currency="EUR", total="900.00"),
        make_result("INV-3", vendor_name="Apex", currency="USD", total="100.00"),
        make_result("INV-4", vendor_name="Other", currency="USD", total="900.00"),
    )

    result = tool.query(
        InvoiceQuery(vendor_name="Apex", currency="USD", min_total=Decimal("500"))
    )

    assert numbers(result) == ["INV-1"]


def test_limit_caps_invoices_but_not_count_or_totals(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", total="10.00"),
        make_result("INV-2", total="20.00"),
        make_result("INV-3", total="30.00"),
    )

    result = tool.query(InvoiceQuery(limit=2))

    assert result.matched_count == 3
    assert numbers(result) == ["INV-3", "INV-2"]
    assert result.totals_by_currency == {"USD": Decimal("60.00")}


def test_totals_are_kept_separate_per_currency(tmp_path: Path) -> None:
    tool = build_tool(
        tmp_path,
        make_result("INV-1", currency="USD", total="10.10"),
        make_result("INV-2", currency="USD", total="20.20"),
        make_result("INV-3", currency="EUR", total="5.00"),
    )

    result = tool.query(InvoiceQuery())

    assert result.totals_by_currency == {
        "EUR": Decimal("5.00"),
        "USD": Decimal("30.30"),
    }


@pytest.mark.parametrize(
    "arguments",
    [
        {"date_from": date(2026, 5, 1), "date_to": date(2026, 4, 1)},
        {"min_total": Decimal("10"), "max_total": Decimal("5")},
        {"min_total": Decimal("-1")},
        {"max_total": Decimal("-1")},
        {"limit": 0},
        {"limit": 201},
        {"currency": "US"},
        {"vendor_name": "   "},
        {"issue_code": ""},
        {"unknown_filter": "value"},
    ],
)
def test_rejects_invalid_queries(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        InvoiceQuery(**arguments)


def test_queries_processed_sample_invoices(tmp_path: Path) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    pipeline = build_pipeline(repository)

    for path in sorted((SAMPLES / "invoices").glob("*.txt")):
        pipeline.process(path)

    tool = InvoiceQueryTool(repository)

    invalid = tool.query(InvoiceQuery(is_valid=False))
    subtotal = tool.query(InvoiceQuery(issue_code="SUBTOTAL_MISMATCH"))
    duplicates = tool.query(InvoiceQuery(issue_code="POTENTIAL_DUPLICATE_INVOICE"))

    assert invalid.matched_count == 5
    assert sorted(numbers(invalid)) == [
        "INV-2026-0001",
        "INV-3090",
        "INV-4410",
        "INV-5501",
        "INV-7742",
    ]
    assert invalid.totals_by_currency == {
        "GBP": Decimal("840.00"),
        "USD": Decimal("2759.40"),
    }
    assert numbers(subtotal) == ["INV-7742"]
    assert numbers(duplicates) == ["INV-2026-0001"]
