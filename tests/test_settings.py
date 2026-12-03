from pathlib import Path

import pytest
from pydantic import ValidationError

from procurement_invoice_intelligence.settings import Settings, get_settings


def test_settings_use_local_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.llm_model == "llama3.2:3b"
    assert settings.embedding_model == "nomic-embed-text:latest"
    assert settings.embedding_dimensions == 768
    assert settings.database_path == Path("data/invoices.db")
    assert settings.qdrant_path == Path("data/qdrant")


def test_settings_read_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_LLM_MODEL", "test-model")
    monkeypatch.setenv("PII_DATABASE_PATH", "tmp/test.db")
    monkeypatch.setenv("PII_EMBEDDING_DIMENSIONS", "384")

    settings = Settings(_env_file=None)

    assert settings.llm_model == "test-model"
    assert settings.database_path == Path("tmp/test.db")
    assert settings.embedding_dimensions == 384


def test_settings_allow_openai_compatible_provider() -> None:
    settings = Settings(_env_file=None, llm_provider="openai_compatible")

    assert settings.llm_provider == "openai_compatible"


def test_settings_reject_invalid_provider() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="unsupported")


def test_settings_reject_non_positive_embedding_dimensions() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dimensions=0)


def test_get_settings_returns_cached_instance() -> None:
    get_settings.cache_clear()

    first = get_settings()
    second = get_settings()

    assert first is second

    get_settings.cache_clear()
