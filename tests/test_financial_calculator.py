from decimal import Decimal

import pytest

from procurement_invoice_intelligence.tools import FinancialCalculatorTool


def test_calculates_consistent_invoice_amounts() -> None:
    result = FinancialCalculatorTool().calculate(
        quantities=[Decimal("2"), Decimal("3")],
        unit_prices=[Decimal("10.00"), Decimal("5.00")],
        tax_total=Decimal("3.00"),
        supplied_subtotal=Decimal("35.00"),
        supplied_total=Decimal("38.00"),
    )

    assert result.calculated_line_totals == (
        Decimal("20.00"),
        Decimal("15.00"),
    )
    assert result.calculated_subtotal == Decimal("35.00")
    assert result.calculated_total == Decimal("38.00")
    assert result.is_consistent is True


def test_detects_inconsistent_supplied_amounts() -> None:
    result = FinancialCalculatorTool().calculate(
        quantities=[Decimal("2")],
        unit_prices=[Decimal("10.00")],
        tax_total=Decimal("3.00"),
        supplied_subtotal=Decimal("25.00"),
        supplied_total=Decimal("28.00"),
    )

    assert result.calculated_subtotal == Decimal("20.00")
    assert result.calculated_total == Decimal("23.00")
    assert result.is_consistent is False


def test_rejects_empty_line_items() -> None:
    with pytest.raises(ValueError, match="At least one"):
        FinancialCalculatorTool().calculate(
            quantities=[],
            unit_prices=[],
            tax_total=Decimal("0"),
            supplied_subtotal=Decimal("0"),
            supplied_total=Decimal("0"),
        )


def test_rejects_mismatched_input_lengths() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        FinancialCalculatorTool().calculate(
            quantities=[Decimal("1")],
            unit_prices=[],
            tax_total=Decimal("0"),
            supplied_subtotal=Decimal("0"),
            supplied_total=Decimal("0"),
        )


@pytest.mark.parametrize(
    ("quantities", "prices"),
    [
        ([Decimal("0")], [Decimal("10")]),
        ([Decimal("1")], [Decimal("-1")]),
    ],
)
def test_rejects_invalid_quantity_or_price(
    quantities: list[Decimal],
    prices: list[Decimal],
) -> None:
    with pytest.raises(ValueError):
        FinancialCalculatorTool().calculate(
            quantities=quantities,
            unit_prices=prices,
            tax_total=Decimal("0"),
            supplied_subtotal=Decimal("0"),
            supplied_total=Decimal("0"),
        )
