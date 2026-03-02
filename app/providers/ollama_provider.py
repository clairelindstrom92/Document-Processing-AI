from __future__ import annotations

import structlog
from openai import AsyncOpenAI

from app.config import Settings
from app.providers.base import LLMProvider

logger = structlog.get_logger(__name__)


class OllamaProvider(LLMProvider):
    """Provider backed by a local Ollama server.

    Ollama exposes an OpenAI-compatible REST API at
    ``http://localhost:11434/v1``, so we reuse the AsyncOpenAI client and
    just point it at the local server.  No API key is required.

    Setup
    -----
    1. Install Ollama: https://ollama.com/download
    2. Pull the models you want to use::

           ollama pull nomic-embed-text   # embeddings
           ollama pull llama3.2           # chat

    3. Set in .env::

           LLM_PROVIDER=ollama
           OLLAMA_EMBEDDING_MODEL=nomic-embed-text
           OLLAMA_CHAT_MODEL=llama3.2
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Ollama accepts any non-empty string as the API key
        self._client = AsyncOpenAI(
            api_key="ollama",
            base_url=settings.ollama_base_url,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        logger.debug(
            "ollama_embed",
            count=len(texts),
            model=self._settings.ollama_embedding_model,
        )
        response = await self._client.embeddings.create(
            model=self._settings.ollama_embedding_model,
            input=texts,
        )
        return [
            item.embedding
            for item in sorted(response.data, key=lambda x: x.index)
        ]

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        logger.debug("ollama_complete", model=self._settings.ollama_chat_model)
        response = await self._client.chat.completions.create(
            model=self._settings.ollama_chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""
