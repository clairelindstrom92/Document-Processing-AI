from __future__ import annotations

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Chunk
from app.providers.base import LLMProvider
from app.schemas import Citation, QueryResponse, UsedChunk
from app.services.vector_store import VectorStore

logger = structlog.get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise document assistant. "
    "Answer questions using ONLY the provided context passages. "
    "If the context does not contain sufficient information to answer, "
    "say so clearly and honestly. "
    "Be concise, factual, and cite passage numbers when helpful."
)


async def run_rag(
    query: str,
    doc_ids: list[str] | None,
    db: AsyncSession,
    provider: LLMProvider,
    vector_store: VectorStore,
    top_k: int = 5,
    max_context_chunks: int = 10,
) -> QueryResponse:
    """Full RAG pipeline: embed → search → filter → generate."""

    logger.info("rag_start", query=query[:80], doc_ids=doc_ids, top_k=top_k)

    # 1. Embed the query
    [query_embedding] = await provider.embed([query])

    # 2. Over-fetch from FAISS to allow doc_id filtering downstream
    fetch_k = top_k * 4 if doc_ids else top_k
    raw_results = await vector_store.search(query_embedding, top_k=fetch_k)

    if not raw_results:
        return QueryResponse(
            answer="No relevant context found.", citations=[], used_chunks=[]
        )

    # 3. Resolve FAISS integer IDs → chunk UUIDs
    faiss_score: dict[str, float] = {}
    candidate_uuids: list[str] = []
    for r in raw_results:
        cid = vector_store.get_chunk_id(r.faiss_id)
        if cid and cid not in faiss_score:
            faiss_score[cid] = r.score
            candidate_uuids.append(cid)

    # 4. Fetch chunks from SQLite (apply optional doc_id filter)
    stmt = select(Chunk).where(Chunk.id.in_(candidate_uuids))
    if doc_ids:
        stmt = stmt.where(Chunk.doc_id.in_(doc_ids))
    rows = await db.execute(stmt)
    db_chunks = list(rows.scalars().all())

    if not db_chunks:
        msg = (
            "No relevant context found for the specified documents."
            if doc_ids
            else "No relevant context found."
        )
        return QueryResponse(answer=msg, citations=[], used_chunks=[])

    # 5. Re-rank by FAISS score and cap at max_context_chunks
    db_chunks.sort(key=lambda c: faiss_score.get(c.id, 0.0), reverse=True)
    db_chunks = db_chunks[:max_context_chunks]

    # 6. Build numbered context passages for the LLM
    context_parts: list[str] = []
    for i, chunk in enumerate(db_chunks, start=1):
        page_tag = f" (page {chunk.page})" if chunk.page else ""
        context_parts.append(f"[{i}]{page_tag}\n{chunk.content}")
    context = "\n\n---\n\n".join(context_parts)
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    # 7. Generate answer
    answer = await provider.complete(_SYSTEM_PROMPT, user_prompt)
    logger.info("rag_done", answer_chars=len(answer), chunks_used=len(db_chunks))

    # 8. Build response objects
    used_chunks = [
        UsedChunk(
            chunk_id=c.id,
            doc_id=c.doc_id,
            content=c.content,
            page=c.page,
            score=round(faiss_score.get(c.id, 0.0), 6),
        )
        for c in db_chunks
    ]
    citations = [
        Citation(doc_id=c.doc_id, chunk_id=c.id, page=c.page) for c in db_chunks
    ]

    return QueryResponse(answer=answer, citations=citations, used_chunks=used_chunks)
