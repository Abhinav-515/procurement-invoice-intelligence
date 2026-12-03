from datetime import date
from decimal import Decimal
from typing import Any, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.storage import InvoiceRepository


class InvoiceQuery(BaseModel):
    """Validated, parameterised filters. All filters are combined with AND."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    vendor_name: str | None = Field(default=None, min_length=1)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    date_from: date | None = None
    date_to: date | None = None
    min_total: Decimal | None = Field(default=None, ge=0)
    max_total: Decimal | None = Field(default=None, ge=0)
    is_valid: bool | None = None
    issue_code: str | None = Field(default=None, min_length=1)
    limit: int = Field(default=50, ge=1, le=200)

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @model_validator(mode="after")
    def check_ranges(self) -> Self:
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            raise ValueError("date_from must not be later than date_to.")

        if (
            self.min_total is not None
            and self.max_total is not None
            and self.min_total > self.max_total
        ):
            raise ValueError("min_total must not be greater than max_total.")

        return self


class InvoiceQueryResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    matched_count: int
    invoices: tuple[InvoiceProcessingResult, ...] = ()
    totals_by_currency: dict[str, Decimal] = Field(default_factory=dict)


def _matches(query: InvoiceQuery, result: InvoiceProcessingResult) -> bool:
    invoice = result.invoice

    if (
        query.vendor_name is not None
        and invoice.vendor_name.casefold() != query.vendor_name.casefold()
    ):
        return False

    if query.currency is not None and invoice.currency != query.currency:
        return False

    if query.date_from is not None and invoice.invoice_date < query.date_from:
        return False

    if query.date_to is not None and invoice.invoice_date > query.date_to:
        return False

    if query.min_total is not None and invoice.total < query.min_total:
        return False

    if query.max_total is not None and invoice.total > query.max_total:
        return False

    if query.is_valid is not None and result.validation.is_valid is not query.is_valid:
        return False

    if query.issue_code is not None:
        wanted = query.issue_code.casefold()

        if not any(
            issue.code.casefold() == wanted for issue in result.validation.issues
        ):
            return False

    return True


class InvoiceQueryTool:
    def __init__(self, repository: InvoiceRepository) -> None:
        self.repository = repository

    def query(self, query: InvoiceQuery) -> InvoiceQueryResult:
        matches = [
            result for result in self.repository.list_all() if _matches(query, result)
        ]

        totals: dict[str, Decimal] = {}

        for result in matches:
            currency = result.invoice.currency
            totals[currency] = totals.get(currency, Decimal("0")) + result.invoice.total

        return InvoiceQueryResult(
            matched_count=len(matches),
            invoices=tuple(matches[: query.limit]),
            totals_by_currency=dict(sorted(totals.items())),
        )

    def to_dataframe(self, query: InvoiceQuery | None = None) -> pd.DataFrame:
        """Return matching invoices as a tabular Pandas DataFrame."""
        effective_query = query or InvoiceQuery()
        rows = [
            {
                "record_id": result.record_id,
                "invoice_number": result.invoice.invoice_number,
                "vendor_name": result.invoice.vendor_name,
                "vendor_id": result.invoice.vendor_id,
                "invoice_date": result.invoice.invoice_date.isoformat(),
                "due_date": (
                    result.invoice.due_date.isoformat()
                    if result.invoice.due_date
                    else None
                ),
                "currency": result.invoice.currency,
                "subtotal": float(result.invoice.subtotal),
                "tax_total": float(result.invoice.tax_total),
                "total": float(result.invoice.total),
                "is_valid": result.validation.is_valid,
                "issue_codes": [issue.code for issue in result.validation.issues],
            }
            for result in self.query(effective_query).invoices
        ]

        columns = [
            "record_id",
            "invoice_number",
            "vendor_name",
            "vendor_id",
            "invoice_date",
            "due_date",
            "currency",
            "subtotal",
            "tax_total",
            "total",
            "is_valid",
            "issue_codes",
        ]
        return pd.DataFrame(rows, columns=columns)

    def summarize_by_currency_and_vendor(
        self,
        query: InvoiceQuery | None = None,
    ) -> list[dict[str, Any]]:
        """Group matching invoices by currency and vendor using Pandas."""
        frame = self.to_dataframe(query)
        if frame.empty:
            return []

        grouped = (
            frame.groupby(["currency", "vendor_name"], as_index=False)
            .agg(
                invoice_count=("invoice_number", "count"),
                invalid_count=("is_valid", lambda values: int((~values).sum())),
                total_amount=("total", "sum"),
            )
            .sort_values(["currency", "vendor_name"])
        )
        return [
            {
                "currency": str(row["currency"]),
                "vendor_name": str(row["vendor_name"]),
                "invoice_count": int(row["invoice_count"]),
                "invalid_count": int(row["invalid_count"]),
                "total_amount": round(float(row["total_amount"]), 2),
            }
            for row in grouped.to_dict(orient="records")
        ]
