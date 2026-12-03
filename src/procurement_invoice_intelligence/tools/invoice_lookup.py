from pydantic import BaseModel, ConfigDict

from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.storage import InvoiceRepository


class InvoiceLookupResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    found: bool
    invoices: tuple[InvoiceProcessingResult, ...] = ()


class InvoiceLookupTool:
    def __init__(self, repository: InvoiceRepository) -> None:
        self.repository = repository

    def by_invoice_number(self, invoice_number: str) -> InvoiceLookupResult:
        if not invoice_number.strip():
            raise ValueError("Invoice number must not be empty.")

        invoice = self.repository.find_by_invoice_number(invoice_number)

        return InvoiceLookupResult(
            found=invoice is not None,
            invoices=(invoice,) if invoice is not None else (),
        )

    def by_vendor(self, vendor_name: str) -> InvoiceLookupResult:
        if not vendor_name.strip():
            raise ValueError("Vendor name must not be empty.")

        invoices = self.repository.find_by_vendor(vendor_name)

        return InvoiceLookupResult(
            found=bool(invoices),
            invoices=tuple(invoices),
        )
