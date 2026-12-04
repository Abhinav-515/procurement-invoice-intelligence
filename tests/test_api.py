from decimal import Decimal
from types import SimpleNamespace

from fastapi.testclient import TestClient

import procurement_invoice_intelligence.api as api_module
from procurement_invoice_intelligence.api import create_app
from procurement_invoice_intelligence.models import InvoiceLineItem, InvoiceRecord
from procurement_invoice_intelligence.pipeline import InvoiceProcessingResult
from procurement_invoice_intelligence.settings import Settings
from procurement_invoice_intelligence.validation import InvoiceValidationResult


def create_test_app(services, settings=None):
    if not hasattr(services, "repository"):
        services.repository = SimpleNamespace(
            find_by_invoice_number=lambda invoice_number: None,
            find_by_vendor=lambda vendor_name: [],
        )
    return create_app(settings=settings or Settings(), services=services)


def test_health_endpoint_returns_application_status():
    services = SimpleNamespace()
    settings = Settings()

    app = create_test_app(services, settings)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "application": settings.app_name,
        "version": settings.api_version,
    }


def test_invoice_upload_returns_pipeline_result_and_cleans_temp_file():
    captured = {}

    def fake_process(path):
        captured["path"] = path
        captured["exists_during_processing"] = path.exists()
        captured["content"] = path.read_bytes()

        return SimpleNamespace(
            model_dump=lambda mode: {
                "invoice": {"invoice_number": "INV-001"},
                "validation": {"is_valid": True},
                "record_id": None,
            }
        )

    services = SimpleNamespace(invoice_pipeline=SimpleNamespace(process=fake_process))
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/invoices/extract",
            files={
                "file": (
                    "invoice.txt",
                    b"Invoice Number: INV-001",
                    "text/plain",
                )
            },
        )

    assert response.status_code == 200
    assert response.json()["invoice"]["invoice_number"] == "INV-001"
    assert captured["exists_during_processing"] is True
    assert captured["content"] == b"Invoice Number: INV-001"
    assert captured["path"].exists() is False


def test_invoice_upload_rejects_unsupported_file_type():
    services = SimpleNamespace(
        invoice_pipeline=SimpleNamespace(
            process=lambda path: (_ for _ in ()).throw(
                AssertionError("Pipeline must not run")
            )
        )
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/invoices/extract",
            files={
                "file": (
                    "invoice.xlsx",
                    b"unsupported content",
                    "application/octet-stream",
                )
            },
        )

    assert response.status_code == 415
    assert "Unsupported file type" in response.json()["detail"]


def test_invoice_upload_maps_document_parse_error_to_422():
    from procurement_invoice_intelligence.ingestion import DocumentParseError

    def fake_process(path):
        raise DocumentParseError("Unable to parse invoice document.")

    services = SimpleNamespace(invoice_pipeline=SimpleNamespace(process=fake_process))
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/invoices/extract",
            files={
                "file": (
                    "invoice.pdf",
                    b"invalid pdf content",
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unable to parse invoice document."


def test_invoice_upload_maps_extraction_error_to_502():
    from procurement_invoice_intelligence.extraction import InvoiceExtractionError

    def fake_process(path):
        raise InvoiceExtractionError("Invoice extraction service failed.")

    services = SimpleNamespace(invoice_pipeline=SimpleNamespace(process=fake_process))
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/invoices/extract",
            files={
                "file": (
                    "invoice.txt",
                    b"Invoice Number: INV-001",
                    "text/plain",
                )
            },
        )

    assert response.status_code == 502
    assert response.json()["detail"] == "Invoice extraction service failed."


def test_document_ingestion_upload_refreshes_index_and_cleans_temp_file():
    captured = {"refresh_count": 0}

    def fake_ingest(path):
        captured["path"] = path
        captured["exists_during_processing"] = path.exists()
        captured["content"] = path.read_bytes()

        return SimpleNamespace(
            model_dump=lambda mode: {
                "source_path": "procurement_policy.txt",
                "file_type": "txt",
                "chunk_count": 3,
                "stored_count": 3,
                "chunk_ids": ["chunk-1", "chunk-2", "chunk-3"],
            }
        )

    def fake_refresh():
        captured["refresh_count"] += 1

    services = SimpleNamespace(
        document_ingestion=SimpleNamespace(ingest=fake_ingest),
        retrieval_service=SimpleNamespace(refresh=fake_refresh),
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/documents/ingest",
            files={
                "file": (
                    "procurement_policy.txt",
                    b"Procurement policy document content.",
                    "text/plain",
                )
            },
        )

    assert response.status_code == 200
    assert response.json()["chunk_count"] == 3
    assert captured["exists_during_processing"] is True
    assert captured["content"] == b"Procurement policy document content."
    assert captured["refresh_count"] == 1
    assert captured["path"].exists() is False


def test_document_ingestion_rejects_unsupported_file_type():
    def unexpected_call(path):
        raise AssertionError("Ingestion must not run")

    def unexpected_refresh():
        raise AssertionError("Retrieval must not refresh")

    services = SimpleNamespace(
        document_ingestion=SimpleNamespace(ingest=unexpected_call),
        retrieval_service=SimpleNamespace(refresh=unexpected_refresh),
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/documents/ingest",
            files={
                "file": (
                    "policy.xlsx",
                    b"unsupported content",
                    "application/octet-stream",
                )
            },
        )

    assert response.status_code == 415
    assert "Unsupported file type" in response.json()["detail"]


def test_document_ingestion_maps_parse_error_to_422():
    from procurement_invoice_intelligence.ingestion import DocumentParseError

    captured = {"path": None, "refresh_count": 0}

    def fake_ingest(path):
        captured["path"] = path
        raise DocumentParseError("Unable to parse procurement document.")

    def fake_refresh():
        captured["refresh_count"] += 1

    services = SimpleNamespace(
        document_ingestion=SimpleNamespace(ingest=fake_ingest),
        retrieval_service=SimpleNamespace(refresh=fake_refresh),
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/documents/ingest",
            files={
                "file": (
                    "policy.pdf",
                    b"invalid pdf content",
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unable to parse procurement document."
    assert captured["refresh_count"] == 0
    assert captured["path"].exists() is False


def test_document_ingestion_maps_unexpected_error_to_502():
    captured = {"path": None, "refresh_count": 0}

    def fake_ingest(path):
        captured["path"] = path
        raise RuntimeError("Vector database unavailable.")

    def fake_refresh():
        captured["refresh_count"] += 1

    services = SimpleNamespace(
        document_ingestion=SimpleNamespace(ingest=fake_ingest),
        retrieval_service=SimpleNamespace(refresh=fake_refresh),
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/documents/ingest",
            files={
                "file": (
                    "policy.txt",
                    b"Procurement policy content.",
                    "text/plain",
                )
            },
        )

    assert response.status_code == 502
    assert response.json()["detail"] == "Document ingestion failed."
    assert captured["refresh_count"] == 0
    assert captured["path"].exists() is False


def test_question_endpoint_returns_grounded_rag_response():
    captured = {}

    def fake_ask(question, top_k):
        captured["question"] = question
        captured["top_k"] = top_k

        return SimpleNamespace(
            model_dump=lambda mode: {
                "answer": "Invoices require manager approval. [S1]",
                "abstained": False,
                "citations": [
                    {
                        "evidence_id": "S1",
                        "chunk_id": "chunk-1",
                        "source_path": "procurement_policy.txt",
                    }
                ],
                "retrieved_count": 1,
            }
        )

    services = SimpleNamespace(rag=SimpleNamespace(ask=fake_ask))
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/questions",
            json={
                "question": "What approval is required for invoices?",
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "Invoices require manager approval. [S1]"
    assert response.json()["abstained"] is False
    assert response.json()["retrieved_count"] == 1
    assert response.json()["citations"][0]["evidence_id"] == "S1"
    assert captured["question"] == "What approval is required for invoices?"
    assert captured["top_k"] == 3


def test_question_endpoint_maps_rag_error_to_502():
    from procurement_invoice_intelligence.rag import RAGError

    def fake_ask(question, top_k):
        raise RAGError("Document retrieval failed.")

    services = SimpleNamespace(rag=SimpleNamespace(ask=fake_ask))
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.post(
            "/questions",
            json={"question": "What is the procurement approval policy?"},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == "Document retrieval failed."


def test_question_endpoint_rejects_invalid_request():
    def unexpected_call(question, top_k):
        raise AssertionError("RAG must not run for invalid requests")

    services = SimpleNamespace(rag=SimpleNamespace(ask=unexpected_call))
    app = create_test_app(services)

    with TestClient(app) as client:
        empty_question = client.post(
            "/questions",
            json={"question": ""},
        )
        invalid_top_k = client.post(
            "/questions",
            json={"question": "What is the approval policy?", "top_k": 0},
        )

    assert empty_question.status_code == 422
    assert invalid_top_k.status_code == 422


def make_api_invoice_result():
    invoice = InvoiceRecord(
        invoice_number="INV-API-001",
        vendor_name="Northwind Supplies",
        invoice_date="2026-11-15",
        currency="USD",
        line_items=[
            InvoiceLineItem(
                description="Paper",
                quantity=Decimal("2"),
                unit_price=Decimal("10"),
                line_total=Decimal("20"),
            )
        ],
        subtotal=Decimal("20"),
        tax_total=Decimal("2"),
        total=Decimal("22"),
    )
    return InvoiceProcessingResult(
        invoice=invoice,
        validation=InvoiceValidationResult(is_valid=True, issues=()),
    )


def test_invoice_lookup_endpoint_returns_matching_invoice():
    result = make_api_invoice_result()
    services = SimpleNamespace(
        repository=SimpleNamespace(
            find_by_invoice_number=lambda value: result,
            find_by_vendor=lambda value: [],
        )
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.get(
            "/invoices/lookup",
            params={"invoice_number": "INV-API-001"},
        )

    assert response.status_code == 200
    assert response.json()["found"] is True
    assert response.json()["invoices"][0]["invoice"]["invoice_number"] == "INV-API-001"


def test_invoice_lookup_endpoint_returns_not_found():
    services = SimpleNamespace(
        repository=SimpleNamespace(
            find_by_invoice_number=lambda value: None,
            find_by_vendor=lambda value: [],
        )
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.get(
            "/invoices/lookup",
            params={"invoice_number": "INV-MISSING"},
        )

    assert response.status_code == 200
    assert response.json() == {"found": False, "invoices": []}


def test_invoice_lookup_endpoint_rejects_empty_invoice_number():
    app = create_test_app(
        SimpleNamespace(
            repository=SimpleNamespace(
                find_by_invoice_number=lambda value: None,
                find_by_vendor=lambda value: [],
            )
        )
    )

    with TestClient(app) as client:
        response = client.get(
            "/invoices/lookup",
            params={"invoice_number": "   "},
        )

    assert response.status_code == 422


def test_vendor_lookup_endpoint_returns_matching_invoices():
    result = make_api_invoice_result()
    services = SimpleNamespace(
        repository=SimpleNamespace(
            find_by_invoice_number=lambda value: None,
            find_by_vendor=lambda value: [result],
        )
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.get(
            "/vendors/lookup",
            params={"vendor_name": "Northwind Supplies"},
        )

    assert response.status_code == 200
    assert response.json()["found"] is True
    assert len(response.json()["invoices"]) == 1
    assert (
        response.json()["invoices"][0]["invoice"]["vendor_name"] == "Northwind Supplies"
    )


def test_vendor_lookup_endpoint_returns_not_found():
    services = SimpleNamespace(
        repository=SimpleNamespace(
            find_by_invoice_number=lambda value: None,
            find_by_vendor=lambda value: [],
        )
    )
    app = create_test_app(services)

    with TestClient(app) as client:
        response = client.get(
            "/vendors/lookup",
            params={"vendor_name": "Unknown Vendor"},
        )

    assert response.status_code == 200
    assert response.json() == {"found": False, "invoices": []}


def test_vendor_lookup_endpoint_rejects_empty_vendor_name():
    app = create_test_app(
        SimpleNamespace(
            repository=SimpleNamespace(
                find_by_invoice_number=lambda value: None,
                find_by_vendor=lambda value: [],
            )
        )
    )

    with TestClient(app) as client:
        response = client.get(
            "/vendors/lookup",
            params={"vendor_name": "   "},
        )

    assert response.status_code == 422


def test_readiness_reports_ok_when_dependencies_available():
    services = SimpleNamespace(
        repository=SimpleNamespace(find_by_invoice_number=lambda number: None),
        vector_store=SimpleNamespace(
            client=SimpleNamespace(collection_exists=lambda name: True)
        ),
    )
    app = create_test_app(services, Settings())

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"database": "ok", "vector_store": "ok"},
    }


def test_readiness_returns_503_when_dependency_fails():
    def broken(number):
        raise RuntimeError("db down")

    services = SimpleNamespace(
        repository=SimpleNamespace(find_by_invoice_number=broken),
        vector_store=SimpleNamespace(
            client=SimpleNamespace(collection_exists=lambda name: True)
        ),
    )
    app = create_test_app(services, Settings())

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["checks"]["database"].startswith("unavailable")
    assert response.json()["checks"]["vector_store"] == "ok"


def test_application_owned_resources_close_on_shutdown(monkeypatch):
    closed = {"vector_store": False, "client": False}

    services = SimpleNamespace(
        repository=SimpleNamespace(
            find_by_invoice_number=lambda number: None,
            find_by_vendor=lambda name: [],
        ),
        invoice_pipeline=SimpleNamespace(),
        document_ingestion=SimpleNamespace(),
        retrieval_service=SimpleNamespace(),
        rag=SimpleNamespace(ask=lambda **kwargs: None),
        vector_store=SimpleNamespace(close=lambda: closed.update(vector_store=True)),
        client=SimpleNamespace(close=lambda: closed.update(client=True)),
        conversation_store=None,
    )

    monkeypatch.setattr(
        api_module,
        "create_application_services",
        lambda configuration: services,
    )

    app = api_module.create_app(settings=Settings())

    with TestClient(app):
        assert closed == {"vector_store": False, "client": False}

    assert closed == {"vector_store": True, "client": True}


def test_injected_resources_are_not_closed_on_shutdown():
    closed = {"vector_store": False, "client": False}

    services = SimpleNamespace(
        repository=SimpleNamespace(
            find_by_invoice_number=lambda number: None,
            find_by_vendor=lambda name: [],
        ),
        invoice_pipeline=SimpleNamespace(),
        document_ingestion=SimpleNamespace(),
        retrieval_service=SimpleNamespace(),
        rag=SimpleNamespace(ask=lambda **kwargs: None),
        vector_store=SimpleNamespace(close=lambda: closed.update(vector_store=True)),
        client=SimpleNamespace(close=lambda: closed.update(client=True)),
        conversation_store=None,
    )

    app = api_module.create_app(settings=Settings(), services=services)

    with TestClient(app):
        assert closed == {"vector_store": False, "client": False}

    assert closed == {"vector_store": False, "client": False}


def test_dashboard_endpoint_returns_html():
    app = create_test_app(SimpleNamespace())

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ProcureIQ" in response.text


def test_dashboard_stylesheet_is_served():
    app = create_test_app(SimpleNamespace())

    with TestClient(app) as client:
        response = client.get("/static/styles.css")

    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]
    assert ".sidebar" in response.text


def test_dashboard_javascript_is_served():
    app = create_test_app(SimpleNamespace())

    with TestClient(app) as client:
        response = client.get("/static/app.js")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert "loadDashboard" in response.text
