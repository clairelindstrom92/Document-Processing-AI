from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.dependencies import get_db, get_provider, get_vector_store
from app.providers.base import LLMProvider
from app.schemas import QueryRequest, QueryResponse
from app.services.rag import run_rag
from app.services.vector_store import VectorStore

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_documents(
    body: QueryRequest,
    db: AsyncSession = Depends(get_db),
    provider: LLMProvider = Depends(get_provider),
    settings: Settings = Depends(get_settings),
    vector_store: VectorStore = Depends(get_vector_store),
) -> QueryResponse:
    """Answer a question using the RAG pipeline.

    Optionally restrict retrieval to a subset of documents with ``doc_ids``.
    """
    logger.info("query_received", query=body.query[:80], doc_ids=body.doc_ids)

    return await run_rag(
        query=body.query,
        doc_ids=body.doc_ids,
        db=db,
        provider=provider,
        vector_store=vector_store,
        top_k=settings.top_k,
        max_context_chunks=settings.max_context_chunks,
    )
