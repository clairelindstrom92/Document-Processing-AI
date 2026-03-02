from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Swappable adapter for embedding and chat-completion services.

    To add a new provider (e.g. Azure OpenAI, Cohere, local Ollama):
    1. Subclass ``LLMProvider``.
    2. Implement ``embed`` and ``complete``.
    3. Register it in ``app/dependencies.py::get_provider``.
    """

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text (in the same order)."""
        ...

    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return a chat-completion string for the given prompts."""
        ...
