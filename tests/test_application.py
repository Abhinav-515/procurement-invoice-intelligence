from pathlib import Path
from unittest.mock import Mock

from procurement_invoice_intelligence.application import create_invoice_pipeline
from procurement_invoice_intelligence.settings import Settings


def test_factory_builds_pipeline_with_configured_dependencies(
    monkeypatch,
    tmp_path: Path,
) -> None:
    client = Mock()
    repository = Mock()
    captured = {}

    def fake_openai(**kwargs):
        captured["client_kwargs"] = kwargs
        return client

    def fake_repository(database_path):
        captured["database_path"] = database_path
        return repository

    monkeypatch.setattr(
        "procurement_invoice_intelligence.application.OpenAI",
        fake_openai,
    )
    monkeypatch.setattr(
        "procurement_invoice_intelligence.application.InvoiceRepository",
        fake_repository,
    )

    settings = Settings(
        _env_file=None,
        llm_base_url="http://localhost:11434/v1",
        llm_api_key=None,
        llm_model="test-model",
        database_path=tmp_path / "test.db",
    )

    pipeline = create_invoice_pipeline(settings)

    assert pipeline.extractor.client is client
    assert pipeline.extractor.model == "test-model"
    assert pipeline.repository is repository
    assert captured["client_kwargs"] == {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
    }
    assert captured["database_path"] == tmp_path / "test.db"


def test_factory_uses_configured_api_key(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr(
        "procurement_invoice_intelligence.application.OpenAI",
        fake_openai,
    )
    monkeypatch.setattr(
        "procurement_invoice_intelligence.application.InvoiceRepository",
        lambda database_path: Mock(),
    )

    settings = Settings(
        _env_file=None,
        llm_api_key="test-secret",
        database_path=tmp_path / "test.db",
    )

    create_invoice_pipeline(settings)

    assert captured["api_key"] == "test-secret"


def test_application_services_connect_all_dependencies(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from procurement_invoice_intelligence import application

    client = Mock()
    repository = Mock()
    invoice_pipeline = Mock()
    vector_store = Mock()
    vector_store.list_chunks.return_value = ()

    monkeypatch.setattr(application, "OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(application, "InvoiceRepository", lambda path: repository)
    monkeypatch.setattr(
        application,
        "InvoicePipeline",
        lambda **kwargs: invoice_pipeline,
    )
    monkeypatch.setattr(
        application,
        "QdrantVectorStore",
        lambda **kwargs: vector_store,
    )

    settings = Settings(
        _env_file=None,
        llm_model="test-model",
        embedding_model="test-embedding",
        embedding_dimensions=768,
        database_path=tmp_path / "invoices.db",
        qdrant_path=tmp_path / "qdrant",
        qdrant_collection="test-documents",
    )

    services = application.create_application_services(settings)

    assert services.client is client
    assert services.repository is repository
    assert services.invoice_pipeline is invoice_pipeline
    assert services.vector_store is vector_store
    assert services.document_ingestion.embedding_client.model == "test-embedding"
    assert services.document_ingestion.vector_store is vector_store
    assert services.retrieval_service.vector_store is vector_store
    assert services.rag.client is client
    assert services.rag.model == "test-model"
    assert services.rag.retrieval_service is services.retrieval_service
