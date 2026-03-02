from __future__ import annotations

import io

import pytest
from httpx import AsyncClient
from unittest.mock import AsyncMock, MagicMock


@pytest.mark.asyncio
async def test_health(client: AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert "provider" in body


@pytest.mark.asyncio
async def test_upload_text_file(client: AsyncClient, mock_provider: MagicMock) -> None:
    # Enough text to produce at least one chunk (chunk_size defaults to 512)
    content = b"The quick brown fox jumps over the lazy dog. " * 20
    response = await client.post(
        "/docs",
        files={"file": ("sample.txt", io.BytesIO(content), "text/plain")},
    )
    assert response.status_code == 201
    body = response.json()
    assert "doc_id" in body
    assert body["filename"] == "sample.txt"
    assert body["chunk_count"] >= 1
    assert body["page_count"] is None


@pytest.mark.asyncio
async def test_upload_returns_retrievable_doc(
    client: AsyncClient, mock_provider: MagicMock
) -> None:
    content = b"Document content for GET test. " * 30
    upload_resp = await client.post(
        "/docs",
        files={"file": ("report.txt", io.BytesIO(content), "text/plain")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["doc_id"]

    get_resp = await client.get(f"/docs/{doc_id}")
    assert get_resp.status_code == 200
    body = get_resp.json()
    assert body["doc_id"] == doc_id
    assert body["filename"] == "report.txt"
    assert body["chunk_count"] >= 1


@pytest.mark.asyncio
async def test_get_document_not_found(client: AsyncClient) -> None:
    response = await client.get("/docs/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_upload_empty_file_rejected(client: AsyncClient) -> None:
    response = await client.post(
        "/docs",
        files={"file": ("empty.txt", io.BytesIO(b"   \n  "), "text/plain")},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_upload_large_file_rejected(client: AsyncClient) -> None:
    # Simulate a file > 50 MB by monkeypatching read to return big bytes
    big = b"x" * (51 * 1024 * 1024)
    response = await client.post(
        "/docs",
        files={"file": ("big.txt", io.BytesIO(big), "text/plain")},
    )
    assert response.status_code == 413
