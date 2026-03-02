from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ── Document ───────────────────────────────────────────────────────────────────

class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    page_count: int | None = None


class DocumentDetail(BaseModel):
    doc_id: str
    filename: str
    content_type: str
    chunk_count: int
    page_count: int | None = None
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


# ── Query ──────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    doc_ids: list[str] | None = None


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    page: int | None = None


class UsedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    content: str
    page: int | None = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    used_chunks: list[UsedChunk]


# ── Health ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    provider: str
