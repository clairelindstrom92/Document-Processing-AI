from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.dependencies import get_db, get_provider, get_vector_store
from app.models import Chunk, Document
from app.providers.base import LLMProvider
from app.schemas import DocumentDetail, DocumentUploadResponse
from app.services.document_processor import parse_document
from app.services.vector_store import VectorStore

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/docs", tags=["documents"])

_MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB


@router.post("", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile,
    db: AsyncSession = Depends(get_db),
    provider: LLMProvider = Depends(get_provider),
    settings: Settings = Depends(get_settings),
    vector_store: VectorStore = Depends(get_vector_store),
) -> DocumentUploadResponse:
    """Upload a PDF or plain-text file and index it for retrieval."""

    data = await file.read()
    if len(data) > _MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 50 MB)")

    content_type = file.content_type or "application/octet-stream"
    filename = file.filename or "upload"

    parsed = await parse_document(
        data=data,
        filename=filename,
        content_type=content_type,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )

    if not parsed.chunks:
        raise HTTPException(
            status_code=422,
            detail="No text could be extracted from the document.",
        )

    # ── Persist Document record ───────────────────────────────────────────────
    doc = Document(
        filename=parsed.filename,
        content_type=parsed.content_type,
        page_count=parsed.page_count,
        chunk_count=len(parsed.chunks),
    )
    db.add(doc)
    await db.flush()  # populate doc.id

    # ── Embed all chunks in one API call ──────────────────────────────────────
    texts = [c.text for c in parsed.chunks]
    embeddings = await provider.embed(texts)

    if len(embeddings) != len(texts):
        raise HTTPException(
            status_code=502,
            detail="Embedding provider returned unexpected number of vectors.",
        )

    # ── Persist Chunk records ─────────────────────────────────────────────────
    chunk_records: list[Chunk] = []
    for c in parsed.chunks:
        chunk_obj = Chunk(
            doc_id=doc.id,
            chunk_index=c.chunk_index,
            content=c.text,
            page=c.page,
        )
        chunk_records.append(chunk_obj)
        db.add(chunk_obj)

    await db.flush()  # populate chunk UUIDs

    # ── Index in FAISS ────────────────────────────────────────────────────────
    embed_pairs = [(chunk.id, emb) for chunk, emb in zip(chunk_records, embeddings)]
    faiss_ids = await vector_store.add_batch(embed_pairs)

    for chunk_obj, fid in zip(chunk_records, faiss_ids):
        chunk_obj.faiss_id = fid

    await db.commit()

    logger.info(
        "document_indexed",
        doc_id=doc.id,
        filename=filename,
        chunks=len(chunk_records),
    )

    return DocumentUploadResponse(
        doc_id=doc.id,
        filename=doc.filename,
        chunk_count=doc.chunk_count,
        page_count=doc.page_count,
    )


@router.get("/{doc_id}", response_model=DocumentDetail)
async def get_document(
    doc_id: str,
    db: AsyncSession = Depends(get_db),
) -> DocumentDetail:
    """Fetch metadata for a previously uploaded document."""

    result = await db.execute(select(Document).where(Document.id == doc_id))
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found.")

    return DocumentDetail(
        doc_id=doc.id,
        filename=doc.filename,
        content_type=doc.content_type,
        chunk_count=doc.chunk_count,
        page_count=doc.page_count,
        created_at=doc.created_at,
        metadata=doc.doc_metadata or {},
    )
