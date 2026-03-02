from __future__ import annotations

from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base
from app.dependencies import get_db, get_provider, get_vector_store
from app.main import app
from app.services.vector_store import SearchResult, VectorStore

# ── In-memory test database ────────────────────────────────────────────────────

_test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
_TestSession = async_sessionmaker(_test_engine, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True, scope="session")
async def _create_tables():
    """Create tables once per test session."""
    async with _test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with _test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


# ── Mock provider ──────────────────────────────────────────────────────────────

@pytest.fixture
def mock_provider() -> MagicMock:
    provider = MagicMock()
    # Returns one 4-dim unit vector per input text
    provider.embed = AsyncMock(
        side_effect=lambda texts: [[0.5, 0.5, 0.5, 0.5]] * len(texts)
    )
    provider.complete = AsyncMock(return_value="This is a synthesised test answer.")
    return provider


# ── Mock vector store ──────────────────────────────────────────────────────────

@pytest.fixture
def mock_vector_store() -> MagicMock:
    vs = MagicMock(spec=VectorStore)
    vs.add_batch = AsyncMock(side_effect=lambda items: list(range(len(items))))
    vs.search = AsyncMock(return_value=[])
    vs.get_chunk_id = MagicMock(return_value=None)
    vs.size = 0
    return vs


# ── Async test client with all heavy dependencies overridden ───────────────────

@pytest_asyncio.fixture
async def client(mock_provider: MagicMock, mock_vector_store: MagicMock) -> AsyncGenerator[AsyncClient, None]:
    """Return an httpx AsyncClient wired to the FastAPI app.

    - DB  : in-memory SQLite (separate from production DB)
    - LLM : mock (no OpenAI calls)
    - FAISS: mock (no disk I/O)
    - Lifespan: ``init_db`` and ``VectorStore`` are patched so no files are created.
    """

    async def _override_db() -> AsyncGenerator[AsyncSession, None]:
        async with _TestSession() as session:
            yield session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_provider] = lambda: mock_provider
    app.dependency_overrides[get_vector_store] = lambda: mock_vector_store

    # Patch lifespan-level side-effects so the test suite is hermetic
    with (
        patch("app.main.init_db", new=AsyncMock()),
        patch("app.main.VectorStore", return_value=mock_vector_store),
    ):
        mock_vector_store.load = AsyncMock()
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            yield ac

    app.dependency_overrides.clear()
