from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TextChunk:
    text: str
    chunk_index: int
    char_start: int
    char_end: int


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[TextChunk]:
    """Split *text* into overlapping character-based chunks.

    The splitter attempts to break at word boundaries so that no word is split
    mid-token. ``overlap`` characters from the end of the previous chunk are
    prepended to the next chunk to preserve local context.

    Args:
        text: Raw text to split.
        chunk_size: Maximum number of characters per chunk (before overlap).
        overlap: Number of characters to repeat at the start of the next chunk.

    Returns:
        Ordered list of :class:`TextChunk` objects.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[TextChunk] = []
    text_len = len(text)
    start = 0
    idx = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Snap to the nearest preceding whitespace to avoid splitting words,
        # but only when we are not already at the end of the string.
        if end < text_len:
            snap = text.rfind(" ", start + overlap, end)
            if snap != -1:
                end = snap + 1  # include trailing space in current chunk

        raw = text[start:end].strip()
        if raw:
            chunks.append(
                TextChunk(text=raw, chunk_index=idx, char_start=start, char_end=end)
            )
            idx += 1

        # Move start forward, keeping `overlap` chars from the previous chunk.
        advance = max(end - start - overlap, 1)
        start += advance

    return chunks
