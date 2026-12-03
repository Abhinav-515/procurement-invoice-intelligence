from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from procurement_invoice_intelligence.ingestion import ExtractedDocument
from procurement_invoice_intelligence.logging_utils import get_logger, log_event
from procurement_invoice_intelligence.models import InvoiceRecord

_LOGGER = get_logger(__name__)


class InvoiceExtractionError(Exception):
    """Raised when an invoice cannot be extracted into a valid record."""


SYSTEM_PROMPT = """
You are an invoice data extraction system.

Extract invoice information from the supplied document text.
Return exactly one JSON object and no Markdown or explanatory text.

The JSON object must contain these fields:
- invoice_number: string
- vendor_name: string
- vendor_id: string or null
- invoice_date: date in YYYY-MM-DD format
- due_date: date in YYYY-MM-DD format or null
- currency: three-letter ISO currency code
- line_items: array of objects containing description, quantity,
  unit_price, and line_total
- subtotal: decimal number
- tax_total: decimal number
- total: decimal number

Rules:
- Extract only information supported by the document.
- Do not invent invoice numbers, dates, vendors, amounts, or line items.
- Use null for optional fields that are absent.
- Do not calculate or silently correct financial amounts.
- Preserve the amounts stated in the source document.
- If a required field is missing or ambiguous, do not guess.
"""


class InvoiceExtractor:
    def __init__(
        self,
        client: Any,
        model: str,
        fallback_model: str | None = None,
        max_retries: int = 1,
        base_delay: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model.strip():
            raise ValueError("Model name must not be empty.")
        if fallback_model is not None and not fallback_model.strip():
            raise ValueError("Fallback model name must not be empty.")
        if max_retries <= 0:
            raise ValueError("max_retries must be positive.")
        if base_delay < 0:
            raise ValueError("base_delay must not be negative.")

        self.client = client
        self.model = model
        self.fallback_model = fallback_model
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.sleep_fn = sleep_fn

    def _extract_once(
        self,
        document: ExtractedDocument,
        model_name: str,
    ) -> InvoiceRecord:
        try:
            response = self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Extract the invoice fields from this document:\n\n"
                            f"{document.text}"
                        ),
                    },
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
        except Exception as exc:
            raise InvoiceExtractionError("The language model request failed.") from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise InvoiceExtractionError(
                "The language model returned an invalid response structure."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise InvoiceExtractionError(
                "The language model returned empty extraction content."
            )

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise InvoiceExtractionError(
                "The language model response was not valid JSON."
            ) from exc

        if not isinstance(data, dict):
            raise InvoiceExtractionError(
                "The extraction response must be a JSON object."
            )

        data["source_document"] = document.source_path

        try:
            return InvoiceRecord.model_validate(data)
        except ValidationError as exc:
            raise InvoiceExtractionError(
                "The extracted invoice did not match the required schema."
            ) from exc

    def extract(self, document: ExtractedDocument) -> InvoiceRecord:
        candidate_models = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            candidate_models.append(self.fallback_model)

        last_error: InvoiceExtractionError | None = None

        for model_index, model_name in enumerate(candidate_models):
            for attempt in range(self.max_retries):
                try:
                    return self._extract_once(document, model_name)
                except InvoiceExtractionError as exc:
                    last_error = exc
                    log_event(
                        _LOGGER,
                        logging.WARNING,
                        "invoice_extraction_attempt_failed",
                        model=model_name,
                        attempt=attempt + 1,
                        max_retries=self.max_retries,
                        error=str(exc),
                    )
                    if attempt + 1 < self.max_retries and self.base_delay > 0:
                        self.sleep_fn(self.base_delay * (2**attempt))

            if model_index + 1 < len(candidate_models):
                log_event(
                    _LOGGER,
                    logging.WARNING,
                    "invoice_extraction_fallback",
                    from_model=model_name,
                    fallback_model=candidate_models[model_index + 1],
                )

        assert last_error is not None
        raise last_error
