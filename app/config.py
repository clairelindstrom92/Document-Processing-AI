from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ────────────────────────────────────────────────────────────────────
    app_name: str = "doc-intel"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"

    # ── Storage ────────────────────────────────────────────────────────────────
    data_dir: Path = Path("data")
    database_url: str = "sqlite+aiosqlite:///data/doc_intel.db"
    faiss_index_path: Path = Path("data/faiss.index")
    faiss_map_path: Path = Path("data/faiss_id_map.json")

    # ── Chunking ───────────────────────────────────────────────────────────────
    chunk_size: int = 512     # characters
    chunk_overlap: int = 64   # characters

    # ── Provider ───────────────────────────────────────────────────────────────
    llm_provider: str = "openai"

    # OpenAI (or any OpenAI-compatible remote endpoint)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Ollama (local, no API key required)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.2"

    # ── RAG ────────────────────────────────────────────────────────────────────
    top_k: int = 5
    max_context_chunks: int = 10

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()


@lru_cache
def get_settings() -> Settings:
    return Settings()
