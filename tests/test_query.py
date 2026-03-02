from __future__ import annotations

import io

import pytest
from httpx import AsyncClient
from unittest.mock import AsyncMock, MagicMock

from app.services.vector_store import SearchResult


@pytest.mark.asyncio
async def test_query_empty_index_returns_no_context(
    client: AsyncClient, mock_vector_store: MagicMock
) -> None:
    """When the vector store is empty, the endpoint should still return 200."""
    mock_vector_store.search = AsyncMock(return_value=[])

    response = await client.post("/query", json={"query": "What is this document about?"})
    assert response.status_code == 200
    body = response.json()
    assert "answer" in body
    assert isinstance(body["citations"], list)
    assert isinstance(body["used_chunks"], list)


@pytest.mark.asyncio
async def test_query_with_indexed_doc(
    client: AsyncClient,
    mock_provider: MagicMock,
    mock_vector_store: MagicMock,
) -> None:
    """Upload a doc, then query against it using a wired-up mock vector store."""

    # Step 1 – upload a document and capture the resulting chunk UUIDs
    content = b"Artificial intelligence is transforming every industry. " * 15
    upload_resp = await client.post(
        "/docs",
        files={"file": ("ai.txt", io.BytesIO(content), "text/plain")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["doc_id"]

    # Step 2 – make the mock vector store return a fake hit for faiss_id=0
    # We don't know the real UUID yet; use get_chunk_id to bridge the gap.
    # For this test we verify the response shape is correct even with no real hit.
    mock_vector_store.search = AsyncMock(return_value=[SearchResult(faiss_id=0, score=0.95)])
    mock_vector_store.get_chunk_id = MagicMock(return_value=None)  # no real chunk → graceful

    response = await client.post(
        "/query",
        json={"query": "What is AI?", "doc_ids": [doc_id]},
    )
    assert response.status_code == 200
    body = response.json()
    assert "answer" in body


@pytest.mark.asyncio
async def test_query_validation_empty_string(client: AsyncClient) -> None:
    response = await client.post("/query", json={"query": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_query_validation_too_long(client: AsyncClient) -> None:
    response = await client.post("/query", json={"query": "x" * 2001})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_query_doc_ids_filter_accepted(
    client: AsyncClient, mock_vector_store: MagicMock
) -> None:
    mock_vector_store.search = AsyncMock(return_value=[])

    response = await client.post(
        "/query",
        json={
            "query": "Summarise the findings.",
            "doc_ids": ["some-doc-uuid-1", "some-doc-uuid-2"],
        },
    )
    assert response.status_code == 200
