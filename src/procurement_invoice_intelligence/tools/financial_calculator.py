from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class FinancialCalculationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    calculated_line_totals: tuple[Decimal, ...]
    calculated_subtotal: Decimal
    calculated_total: Decimal
    supplied_subtotal: Decimal
    supplied_total: Decimal
    is_consistent: bool


class FinancialCalculatorTool:
    def calculate(
        self,
        quantities: list[Decimal],
        unit_prices: list[Decimal],
        tax_total: Decimal,
        supplied_subtotal: Decimal,
        supplied_total: Decimal,
    ) -> FinancialCalculationResult:
        if not quantities:
            raise ValueError("At least one line item is required.")

        if len(quantities) != len(unit_prices):
            raise ValueError("Quantities and unit prices must have equal lengths.")

        if any(quantity <= 0 for quantity in quantities):
            raise ValueError("All quantities must be greater than zero.")

        if any(price < 0 for price in unit_prices):
            raise ValueError("Unit prices must not be negative.")

        if tax_total < 0 or supplied_subtotal < 0 or supplied_total < 0:
            raise ValueError("Financial amounts must not be negative.")

        line_totals = tuple(
            quantity * unit_price
            for quantity, unit_price in zip(quantities, unit_prices, strict=True)
        )

        subtotal = sum(line_totals, start=Decimal("0"))
        total = subtotal + tax_total

        return FinancialCalculationResult(
            calculated_line_totals=line_totals,
            calculated_subtotal=subtotal,
            calculated_total=total,
            supplied_subtotal=supplied_subtotal,
            supplied_total=supplied_total,
            is_consistent=(subtotal == supplied_subtotal and total == supplied_total),
        )
