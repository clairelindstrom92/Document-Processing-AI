from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class SearchResult(NamedTuple):
    faiss_id: int
    score: float


class VectorStore:
    """Thread-safe FAISS wrapper with a persistent index and a UUID ID map.

    FAISS assigns sequential integer IDs (0, 1, 2, …).  We maintain a
    ``faiss_id -> chunk_uuid`` JSON file alongside the index file so that
    search results can be resolved back to chunk records in SQLite.

    All public methods are async and delegate blocking FAISS/numpy work to a
    thread-pool via ``asyncio.to_thread``.
    """

    def __init__(self, index_path: Path, map_path: Path) -> None:
        self._index_path = index_path
        self._map_path = map_path
        self._lock = threading.Lock()
        self._index = None          # faiss.Index, created on first add
        self._id_map: dict[int, str] = {}   # faiss_id -> chunk UUID

    # ── Public async API ──────────────────────────────────────────────────────

    async def load(self) -> None:
        """Load an existing index + map from disk (no-op if files absent)."""
        await asyncio.to_thread(self._load_sync)

    async def add_batch(self, items: list[tuple[str, list[float]]]) -> list[int]:
        """Add a batch of ``(chunk_uuid, embedding)`` pairs.

        Returns the list of FAISS integer IDs assigned to each item.
        """
        return await asyncio.to_thread(self._add_batch_sync, items)

    async def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[SearchResult]:
        """Return the top-k nearest neighbours for ``query_embedding``."""
        return await asyncio.to_thread(self._search_sync, query_embedding, top_k)

    def get_chunk_id(self, faiss_id: int) -> str | None:
        """Resolve a FAISS integer ID to a chunk UUID (thread-safe)."""
        return self._id_map.get(faiss_id)

    @property
    def size(self) -> int:
        with self._lock:
            return self._index.ntotal if self._index is not None else 0

    # ── Sync helpers ──────────────────────────────────────────────────────────

    def _load_sync(self) -> None:
        import faiss  # noqa: PLC0415

        with self._lock:
            if self._index_path.exists():
                self._index = faiss.read_index(str(self._index_path))
                logger.info("faiss_index_loaded", ntotal=self._index.ntotal)
            if self._map_path.exists():
                raw = json.loads(self._map_path.read_text(encoding="utf-8"))
                self._id_map = {int(k): v for k, v in raw.items()}
                logger.info("faiss_map_loaded", entries=len(self._id_map))

    def _ensure_index(self, dim: int) -> None:
        """Create an IndexFlatIP index if none exists (call while holding lock)."""
        if self._index is None:
            import faiss  # noqa: PLC0415

            # Inner-product on L2-normalised vectors == cosine similarity
            self._index = faiss.IndexFlatIP(dim)
            logger.info("faiss_index_created", dim=dim)

    def _add_batch_sync(self, items: list[tuple[str, list[float]]]) -> list[int]:
        if not items:
            return []

        import faiss as faiss_module  # noqa: PLC0415

        vecs = np.array([emb for _, emb in items], dtype=np.float32)
        faiss_module.normalize_L2(vecs)

        with self._lock:
            self._ensure_index(vecs.shape[1])
            start_id = int(self._index.ntotal)
            self._index.add(vecs)
            new_ids = list(range(start_id, start_id + len(items)))
            for fid, (chunk_uuid, _) in zip(new_ids, items):
                self._id_map[fid] = chunk_uuid
            self._persist_sync()

        return new_ids

    def _search_sync(
        self, query_embedding: list[float], top_k: int
    ) -> list[SearchResult]:
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            import faiss as faiss_module  # noqa: PLC0415

            vec = np.array([query_embedding], dtype=np.float32)
            faiss_module.normalize_L2(vec)
            k = min(top_k, self._index.ntotal)
            distances, indices = self._index.search(vec, k)

        results: list[SearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0:
                results.append(SearchResult(faiss_id=int(idx), score=float(dist)))
        return results

    def _persist_sync(self) -> None:
        """Write index and map to disk.  Must be called while holding ``_lock``."""
        import faiss  # noqa: PLC0415

        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))
        self._map_path.write_text(
            json.dumps(self._id_map), encoding="utf-8"
        )
        logger.debug("faiss_persisted", ntotal=self._index.ntotal)
