from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from procurement_invoice_intelligence.models import InvoiceRecord
from procurement_invoice_intelligence.validation import InvoiceValidationResult

if TYPE_CHECKING:
    from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult


class InvoiceRepository:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)

        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS invoices (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        invoice_number TEXT NOT NULL,
                        vendor_name TEXT NOT NULL,
                        currency TEXT NOT NULL,
                        total TEXT NOT NULL,
                        source_document TEXT,
                        invoice_json TEXT NOT NULL,
                        validation_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_invoices_invoice_number
                    ON invoices(invoice_number)
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_invoices_vendor_name
                    ON invoices(vendor_name)
                    """
                )

    def save(self, result: InvoiceProcessingResult) -> int:
        invoice = result.invoice
        created_at = datetime.now(UTC).isoformat()

        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO invoices (
                        invoice_number,
                        vendor_name,
                        currency,
                        total,
                        source_document,
                        invoice_json,
                        validation_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        invoice.invoice_number,
                        invoice.vendor_name,
                        invoice.currency,
                        str(invoice.total),
                        invoice.source_document,
                        invoice.model_dump_json(),
                        result.validation.model_dump_json(),
                        created_at,
                    ),
                )

                return int(cursor.lastrowid)

    def get(self, invoice_id: int) -> InvoiceProcessingResult | None:
        from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult

        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT id, invoice_json, validation_json FROM invoices WHERE id = ?",
                (invoice_id,),
            ).fetchone()

        if row is None:
            return None

        return InvoiceProcessingResult(
            record_id=row["id"],
            invoice=InvoiceRecord.model_validate_json(row["invoice_json"]),
            validation=InvoiceValidationResult.model_validate_json(
                row["validation_json"]
            ),
        )

    def find_by_invoice_number(
        self,
        invoice_number: str,
    ) -> InvoiceProcessingResult | None:
        from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult

        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT id, invoice_json, validation_json
                FROM invoices
                WHERE invoice_number = ? COLLATE NOCASE
                ORDER BY id DESC
                LIMIT 1
                """,
                (invoice_number.strip(),),
            ).fetchone()

        if row is None:
            return None

        return InvoiceProcessingResult(
            record_id=row["id"],
            invoice=InvoiceRecord.model_validate_json(row["invoice_json"]),
            validation=InvoiceValidationResult.model_validate_json(
                row["validation_json"]
            ),
        )

    def find_duplicate(
        self,
        invoice_number: str,
        vendor_name: str,
    ) -> InvoiceProcessingResult | None:
        from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult

        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT id, invoice_json, validation_json
                FROM invoices
                WHERE invoice_number = ? COLLATE NOCASE
                  AND vendor_name = ? COLLATE NOCASE
                ORDER BY id DESC
                LIMIT 1
                """,
                (invoice_number.strip(), vendor_name.strip()),
            ).fetchone()

        if row is None:
            return None

        return InvoiceProcessingResult(
            record_id=row["id"],
            invoice=InvoiceRecord.model_validate_json(row["invoice_json"]),
            validation=InvoiceValidationResult.model_validate_json(
                row["validation_json"]
            ),
        )

    def find_by_vendor(
        self,
        vendor_name: str,
    ) -> list[InvoiceProcessingResult]:
        from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult

        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, invoice_json, validation_json
                FROM invoices
                WHERE vendor_name = ? COLLATE NOCASE
                ORDER BY id DESC
                """,
                (vendor_name.strip(),),
            ).fetchall()

        return [
            InvoiceProcessingResult(
                record_id=row["id"],
                invoice=InvoiceRecord.model_validate_json(row["invoice_json"]),
                validation=InvoiceValidationResult.model_validate_json(
                    row["validation_json"]
                ),
            )
            for row in rows
        ]

    def list_all(self) -> list[InvoiceProcessingResult]:
        from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult

        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, invoice_json, validation_json
                FROM invoices
                ORDER BY id DESC
                """
            ).fetchall()

        return [
            InvoiceProcessingResult(
                record_id=row["id"],
                invoice=InvoiceRecord.model_validate_json(row["invoice_json"]),
                validation=InvoiceValidationResult.model_validate_json(
                    row["validation_json"]
                ),
            )
            for row in rows
        ]
