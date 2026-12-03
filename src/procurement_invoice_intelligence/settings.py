from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PII_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Procurement Invoice Intelligence"
    api_version: str = "0.1.0"

    llm_provider: Literal["ollama", "openai_compatible"] = "ollama"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2:3b"
    llm_fallback_model: str | None = None
    llm_api_key: str | None = None

    extraction_max_retries: int = Field(default=3, ge=1)
    extraction_retry_base_delay: float = Field(default=0.5, ge=0.0)

    embedding_model: str = "nomic-embed-text:latest"
    embedding_dimensions: int = Field(default=768, gt=0)

    reranker_model: str | None = None  # e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_base_weight: float = Field(default=0.25, ge=0.0, le=1.0)

    database_path: Path = Path("data/invoices.db")
    qdrant_path: Path = Path("data/qdrant")
    qdrant_collection: str = "procurement_documents"

    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=120, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
