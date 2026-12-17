from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración centralizada con validación Fail-Fast al iniciar."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Aplicación
    app_env: Literal["dev", "prod"] = "dev"
    app_name: str = "arXiv CRAG Auditor"
    log_level: str = "INFO"

    # Qdrant
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection_name: str = Field(default="arxiv_papers")

    # Modelos e Inferencia
    gemini_api_key: str = Field(..., min_length=10)
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # Hiperparámetros RAG
    top_k_retrieval: int = Field(default=25, ge=5, le=100)
    top_n_rerank: int = Field(default=5, ge=1, le=20)
    rerank_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_graph_retries: int = Field(default=2, ge=0, le=5)

    # Observabilidad
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


@lru_cache
def get_settings() -> Settings:
    """Retorna una instancia cacheada de la configuración."""
    return Settings()
