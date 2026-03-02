from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.database import init_db
from app.logging_config import configure_logging
from app.routers import docs, query
from app.schemas import HealthResponse
from app.services.vector_store import VectorStore

settings = get_settings()

# Configure logging before anything else so all modules inherit the setup.
configure_logging(log_level=settings.log_level, debug=settings.debug)

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # ── Startup ───────────────────────────────────────────────────────────────
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    await init_db()

    vs = VectorStore(
        index_path=settings.faiss_index_path,
        map_path=settings.faiss_map_path,
    )
    await vs.load()
    app.state.vector_store = vs

    logger.info(
        "app_started",
        name=settings.app_name,
        version=settings.app_version,
        provider=settings.llm_provider,
        index_size=vs.size,
    )

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("app_shutdown")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Retrieval-Augmented Generation over uploaded PDFs and text files.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_error", path=str(request.url), error=str(exc))
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


app.include_router(docs.router)
app.include_router(query.router)


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        provider=settings.llm_provider,
    )
