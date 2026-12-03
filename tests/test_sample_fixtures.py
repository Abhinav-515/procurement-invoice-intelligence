import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from procurement_invoice_intelligence.ingestion import parse_document
from procurement_invoice_intelligence.pipeline import InvoicePipeline
from procurement_invoice_intelligence.storage import InvoiceRepository

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
GROUND_TRUTH = json.loads((SAMPLES / "expected_results.json").read_text("utf-8"))

STANDALONE_INVOICES = [
    entry
    for entry in GROUND_TRUTH["invoices"]
    if "requires_processed_first" not in entry
]

LINE_PATTERN = re.compile(
    r"^\d+\.\s+(.+?) \| Qty: ([\d.]+) \| Unit Price: ([\d.]+)"
    r" \| Line Total: ([\d.]+)",
    re.MULTILINE,
)


def field(text: str, pattern: str) -> str:
    match = re.search(pattern, text, re.MULTILINE)
    assert match is not None, f"Pattern not found in fixture: {pattern}"
    return match.group(1).strip()


def extract_from_text(text: str) -> dict[str, object]:
    return {
        "invoice_number": field(text, r"^Invoice Number: (.+)$"),
        "vendor_name": field(text, r"^Vendor: (.+)$"),
        "vendor_id": field(text, r"^Vendor ID: (.+)$"),
        "invoice_date": field(text, r"^Invoice Date: (.+)$"),
        "due_date": field(text, r"^Due Date: (.+)$"),
        "currency": field(text, r"^Currency: (.+)$"),
        "line_items": [
            {
                "description": description,
                "quantity": quantity,
                "unit_price": unit_price,
                "line_total": line_total,
            }
            for description, quantity, unit_price, line_total in LINE_PATTERN.findall(
                text
            )
        ],
        "subtotal": field(text, r"^Subtotal: ([\d.]+)$"),
        "tax_total": field(text, r"^Tax \([^)]*\): ([\d.]+)$"),
        "total": field(text, r"^Total: ([\d.]+)$"),
    }


class TextReadingCompletions:
    """Fake LLM that extracts fields from the document text it receives."""

    def create(self, **kwargs: object) -> SimpleNamespace:
        messages = kwargs["messages"]
        document_text = messages[1]["content"]
        content = json.dumps(extract_from_text(document_text))
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class TextReadingClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=TextReadingCompletions())


def build_pipeline(repository: InvoiceRepository | None = None) -> InvoicePipeline:
    return InvoicePipeline(
        client=TextReadingClient(),
        model="test-model",
        repository=repository,
    )


@pytest.mark.parametrize(
    "entry",
    STANDALONE_INVOICES,
    ids=[entry["file"] for entry in STANDALONE_INVOICES],
)
def test_sample_invoice_matches_ground_truth(entry: dict[str, object]) -> None:
    result = build_pipeline().process(SAMPLES / "invoices" / entry["file"])
    invoice = result.invoice

    assert invoice.invoice_number == entry["invoice_number"]
    assert invoice.vendor_name == entry["vendor_name"]
    assert invoice.vendor_id == entry["vendor_id"]
    assert invoice.invoice_date.isoformat() == entry["invoice_date"]
    assert invoice.due_date.isoformat() == entry["due_date"]
    assert invoice.currency == entry["currency"]
    assert len(invoice.line_items) == entry["line_item_count"]
    assert str(invoice.subtotal) == entry["subtotal"]
    assert str(invoice.tax_total) == entry["tax_total"]
    assert str(invoice.total) == entry["total"]

    codes = sorted(issue.code for issue in result.validation.issues)

    assert codes == sorted(entry["expected_issue_codes"])
    assert result.validation.is_valid is (not entry["expected_issue_codes"])


def test_duplicate_invoice_is_flagged_after_original_is_saved(
    tmp_path: Path,
) -> None:
    repository = InvoiceRepository(tmp_path / "invoices.db")
    pipeline = build_pipeline(repository)

    original = pipeline.process(SAMPLES / "invoices" / "invoice_001_clean.txt")
    duplicate = pipeline.process(
        SAMPLES / "invoices" / "invoice_007_duplicate_of_001.txt"
    )

    assert original.validation.is_valid is True
    assert original.validation.issues == ()
    assert duplicate.validation.is_valid is False
    assert [issue.code for issue in duplicate.validation.issues] == [
        "POTENTIAL_DUPLICATE_INVOICE"
    ]
    assert str(original.record_id) in duplicate.validation.issues[0].message


@pytest.mark.parametrize(
    "fact",
    GROUND_TRUTH["policy_facts"],
    ids=[fact["id"] for fact in GROUND_TRUTH["policy_facts"]],
)
def test_policy_fact_is_present_in_parsed_policy(fact: dict[str, str]) -> None:
    document = parse_document(SAMPLES / "policies" / fact["source_file"])

    assert fact["answer_contains"] in document.text
