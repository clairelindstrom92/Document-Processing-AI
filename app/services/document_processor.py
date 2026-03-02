from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class ParsedChunk:
    text: str
    chunk_index: int
    page: int | None = None


@dataclass
class ParsedDocument:
    filename: str
    content_type: str
    page_count: int | None = None
    chunks: list[ParsedChunk] = field(default_factory=list)


# ── Sync parsers (run in thread pool) ─────────────────────────────────────────

def _parse_pdf_sync(
    data: bytes,
    filename: str,
    chunk_size: int,
    overlap: int,
) -> ParsedDocument:
    from pypdf import PdfReader

    from app.services.chunker import chunk_text

    reader = PdfReader(io.BytesIO(data))
    page_count = len(reader.pages)
    all_chunks: list[ParsedChunk] = []
    global_idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        for c in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
            all_chunks.append(
                ParsedChunk(text=c.text, chunk_index=global_idx, page=page_num)
            )
            global_idx += 1

    logger.info(
        "pdf_parsed",
        filename=filename,
        pages=page_count,
        chunks=len(all_chunks),
    )
    return ParsedDocument(
        filename=filename,
        content_type="application/pdf",
        page_count=page_count,
        chunks=all_chunks,
    )


def _parse_text_sync(
    data: bytes,
    filename: str,
    chunk_size: int,
    overlap: int,
) -> ParsedDocument:
    from app.services.chunker import chunk_text

    text = data.decode("utf-8", errors="replace")
    chunks = [
        ParsedChunk(text=c.text, chunk_index=c.chunk_index, page=None)
        for c in chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    ]
    logger.info("text_parsed", filename=filename, chunks=len(chunks))
    return ParsedDocument(
        filename=filename,
        content_type="text/plain",
        page_count=None,
        chunks=chunks,
    )


# ── Public async interface ─────────────────────────────────────────────────────

async def parse_document(
    data: bytes,
    filename: str,
    content_type: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> ParsedDocument:
    """Parse an uploaded file into text chunks.

    PDF pages are extracted individually and chunked per-page so that page
    numbers are preserved on each chunk.  All other file types are decoded as
    UTF-8 text and chunked over the full content.
    """
    is_pdf = content_type == "application/pdf" or filename.lower().endswith(".pdf")
    if is_pdf:
        return await asyncio.to_thread(
            _parse_pdf_sync, data, filename, chunk_size, overlap
        )
    return await asyncio.to_thread(
        _parse_text_sync, data, filename, chunk_size, overlap
    )
