from __future__ import annotations

from typing import AsyncGenerator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import AsyncSessionLocal
from app.providers.base import LLMProvider
from app.services.vector_store import VectorStore


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


def get_provider(settings: Settings = Depends(get_settings)) -> LLMProvider:
    """Return the configured LLM/embedding provider."""
    if settings.llm_provider == "openai":
        from app.providers.openai_provider import OpenAIProvider
        return OpenAIProvider(settings)
    if settings.llm_provider == "ollama":
        from app.providers.ollama_provider import OllamaProvider
        return OllamaProvider(settings)
    raise ValueError(f"Unknown provider: {settings.llm_provider!r}")


def get_vector_store(request: Request) -> VectorStore:
    """Return the FAISS vector store from app state."""
    return request.app.state.vector_store
