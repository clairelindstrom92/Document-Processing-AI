from __future__ import annotations

import structlog
from openai import AsyncOpenAI

from app.config import Settings
from app.providers.base import LLMProvider

logger = structlog.get_logger(__name__)


class OpenAIProvider(LLMProvider):
    """Provider backed by the OpenAI (or OpenAI-compatible) API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        logger.debug(
            "embed_request",
            count=len(texts),
            model=self._settings.openai_embedding_model,
        )
        response = await self._client.embeddings.create(
            model=self._settings.openai_embedding_model,
            input=texts,
        )
        # API guarantees index order but we sort defensively
        return [
            item.embedding
            for item in sorted(response.data, key=lambda x: x.index)
        ]

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        logger.debug("complete_request", model=self._settings.openai_chat_model)
        response = await self._client.chat.completions.create(
            model=self._settings.openai_chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""
