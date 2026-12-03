import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.extraction import InvoiceExtractor
from procurement_invoice_intelligence.ingestion import parse_document
from procurement_invoice_intelligence.logging_utils import get_logger, log_event
from procurement_invoice_intelligence.models import InvoiceRecord
from procurement_invoice_intelligence.storage import InvoiceRepository
from procurement_invoice_intelligence.validation import (
    InvoiceValidationIssue,
    InvoiceValidationResult,
    validate_invoice,
)

_LOGGER = get_logger(__name__)


class InvoiceProcessingResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    invoice: InvoiceRecord
    validation: InvoiceValidationResult
    record_id: int | None = None


class InvoicePipeline:
    def __init__(
        self,
        client: Any,
        model: str,
        repository: InvoiceRepository | None = None,
        fallback_model: str | None = None,
        max_retries: int = 1,
        retry_base_delay: float = 0.0,
    ) -> None:
        self.extractor = InvoiceExtractor(
            client=client,
            model=model,
            fallback_model=fallback_model,
            max_retries=max_retries,
            base_delay=retry_base_delay,
        )
        self.repository = repository

    def process(self, source: str | Path) -> InvoiceProcessingResult:
        document = parse_document(source)
        invoice = self.extractor.extract(document)
        validation = validate_invoice(invoice)

        if self.repository is not None:
            duplicate = self.repository.find_duplicate(
                invoice.invoice_number,
                invoice.vendor_name,
            )

            if duplicate is not None:
                duplicate_issue = InvoiceValidationIssue(
                    code="POTENTIAL_DUPLICATE_INVOICE",
                    field="invoice_number",
                    message=(
                        "An existing invoice with the same invoice number "
                        "and vendor was found. Existing record ID: "
                        f"{duplicate.record_id}."
                    ),
                )

                validation = validation.model_copy(
                    update={
                        "is_valid": False,
                        "issues": (*validation.issues, duplicate_issue),
                    }
                )

        result = InvoiceProcessingResult(
            invoice=invoice,
            validation=validation,
        )

        if self.repository is not None:
            record_id = self.repository.save(result)
            result = result.model_copy(update={"record_id": record_id})

        log_event(
            _LOGGER,
            logging.INFO,
            "invoice_processed",
            invoice_number=result.invoice.invoice_number,
            vendor_name=result.invoice.vendor_name,
            is_valid=result.validation.is_valid,
            issue_codes=[issue.code for issue in result.validation.issues],
            record_id=result.record_id,
        )

        return result
