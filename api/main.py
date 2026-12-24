"""
FastAPI service for the RAG Document Intelligence platform.

Endpoints
---------
GET  /                     service info + quickstart
GET  /health               status, vector count, active LLM provider
POST /ask                  {question, session_id} -> cited answer
POST /ingest               upload file(s), reindex, return chunk count
GET  /documents            indexed documents and chunk counts
GET  /history/{session_id} conversation history for a session
DELETE /history/{session_id} clear a session

The vector index and the LLM chain are built **once at startup** and reused for
every request (model load is the expensive part).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Allow `python api/main.py ...` in addition to `python -m src.ingest ...`.
# When the file is executed as a script there is no package context, so we add
# the repository root to sys.path and restore the package name for the relative
# imports below.
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    __package__ = "api"

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    AskRequest,
    AskResponse,
    ClearHistoryResponse,
    DocumentsResponse,
    HealthResponse,
    HistoryResponse,
    IngestResponse,
    ServiceInfo,
)
from src import __version__
from src.config import SUPPORTED_EXTENSIONS, get_settings
from src.logging_utils import configure_logging, get_logger
from src.rag_chain import RagChain

configure_logging()
logger = get_logger("api")

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB, matches the documented product limit


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the RAG chain once, before the first request."""
    settings = get_settings()
    logger.info("Starting API — vector store: %s", settings.vector_store_dir)
    try:
        app.state.chain = RagChain(settings=settings)
        health = app.state.chain.health()
        logger.info(
            "Ready: %d vectors, llm=%s, history=%s, embedder=%s",
            health["vector_count"],
            health["llm_provider"],
            health["history_backend"],
            health["embedding_backend"],
        )
    except Exception as exc:  # noqa: BLE001 - keep the process up so /health can explain
        logger.exception("Failed to initialise the RAG chain: %s", exc)
        app.state.chain = None
        app.state.startup_error = str(exc)
    yield
    chain: RagChain | None = getattr(app.state, "chain", None)
    if chain is not None:
        chain.close()


app = FastAPI(
    title="RAG Document Intelligence API",
    version=__version__,
    description=(
        "Retrieval-augmented question answering over private documents with "
        "citation-grounded answers, refusal on insufficient context, multi-turn "
        "history and pluggable LLM providers (Gemini / Ollama / extractive)."
    ),
    lifespan=lifespan,
)

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _chain(request: Request) -> RagChain:
    chain: RagChain | None = getattr(request.app.state, "chain", None)
    if chain is None:
        detail = getattr(request.app.state, "startup_error", "RAG chain is not initialised")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"RAG chain unavailable: {detail}. Ingest documents first: "
            "python src/ingest.py --docs data/sample_docs",
        )
    return chain


@app.exception_handler(ValueError)
async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Info & health
# ---------------------------------------------------------------------------
@app.get("/", response_model=ServiceInfo, tags=["meta"], summary="Service information")
def root(request: Request) -> ServiceInfo:
    chain: RagChain | None = getattr(request.app.state, "chain", None)
    return ServiceInfo(
        service="rag-document-intelligence",
        version=__version__,
        description=(
            "Citation-grounded question answering over PDF/DOCX/TXT/MD documents using "
            "FAISS + sentence-transformers embeddings and a Gemini/Ollama/extractive LLM layer."
        ),
        docs=len(chain.documents()) if chain else 0,
        chunks=chain.index.count if chain else 0,
        llm_provider=chain.provider if chain else "unavailable",
        endpoints={
            "GET /": "service information",
            "GET /health": "status, vector count, active LLM provider",
            "POST /ask": "ask a question, get a cited answer",
            "POST /ingest": "upload documents (multipart form field: files)",
            "GET /documents": "list indexed documents",
            "GET /history/{session_id}": "conversation history",
            "DELETE /history/{session_id}": "clear a conversation",
            "GET /docs": "interactive OpenAPI documentation",
        },
        quickstart=(
            "curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' "
            '-d \'{"question": "What is the employee referral bonus?", "session_id": "demo"}\''
        ),
    )


@app.get("/health", response_model=HealthResponse, tags=["meta"], summary="Health check")
def health(request: Request) -> HealthResponse:
    chain = _chain(request)
    payload: dict[str, Any] = chain.health()
    return HealthResponse(**payload)


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------
@app.post("/ask", response_model=AskResponse, tags=["rag"], summary="Ask a question")
def ask(payload: AskRequest, request: Request) -> AskResponse:
    chain = _chain(request)
    try:
        result = chain.ask(
            payload.question,
            session_id=payload.session_id,
            top_k=payload.top_k,
            use_history=payload.use_history,
            threshold=payload.threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {exc}") from exc
    return AskResponse(**result)


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
@app.post("/ingest", response_model=IngestResponse, tags=["rag"], summary="Upload and index documents")
async def ingest_documents(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF, DOCX, TXT or MD files"),
) -> IngestResponse:
    chain = _chain(request)
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded")

    settings = get_settings()
    upload_dir = settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    rejected: list[str] = []
    for upload in files:
        name = Path(upload.filename or "unnamed").name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            rejected.append(f"{name} (unsupported type '{suffix or 'unknown'}')")
            continue

        destination = upload_dir / name
        size = 0
        with destination.open("wb") as handle:
            while chunk := await upload.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    handle.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"{name} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
                    )
                handle.write(chunk)
        if size == 0:
            destination.unlink(missing_ok=True)
            rejected.append(f"{name} (empty file)")
            continue
        saved.append(destination)
        await upload.close()

    if rejected and not saved:
        raise HTTPException(
            status_code=400,
            detail="No usable files uploaded: " + "; ".join(rejected),
        )
    if not saved:
        raise HTTPException(status_code=400, detail="No usable files uploaded")

    started = time.perf_counter()
    try:
        stats = chain.add_documents(saved)
    except Exception as exc:  # noqa: BLE001
        logger.exception("ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    message = f"Indexed {len(saved)} file(s) in {time.perf_counter() - started:.2f}s"
    if rejected:
        message += f"; skipped {len(rejected)}: {', '.join(rejected)}"

    return IngestResponse(
        message=message,
        files_ingested=[path.name for path in saved],
        documents=stats.documents,
        pages=stats.pages,
        chunks=stats.chunks,
        chars=stats.chars,
        embed_seconds=round(stats.embed_seconds, 3),
        total_seconds=round(stats.total_seconds, 3),
        embedder=stats.embedder,
        vector_backend=stats.backend,
        chunk_size=stats.chunk_size,
        chunk_overlap=stats.chunk_overlap,
        vector_count=chain.index.count,
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["rag"], summary="List indexed documents")
def documents(request: Request) -> DocumentsResponse:
    chain = _chain(request)
    docs = chain.documents()
    return DocumentsResponse(count=len(docs), chunk_count=chain.index.count, documents=docs)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@app.get(
    "/history/{session_id}",
    response_model=HistoryResponse,
    tags=["history"],
    summary="Conversation history",
)
def get_history(
    session_id: str,
    request: Request,
    limit: int = Query(default=20, ge=1, le=200),
) -> HistoryResponse:
    chain = _chain(request)
    if not session_id.strip():
        raise HTTPException(status_code=400, detail="session_id must not be empty")
    turns = chain.get_history(session_id, limit=limit)
    return HistoryResponse(session_id=session_id, turns=turns, count=len(turns))


@app.delete(
    "/history/{session_id}",
    response_model=ClearHistoryResponse,
    tags=["history"],
    summary="Clear a conversation",
)
def clear_history(session_id: str, request: Request) -> ClearHistoryResponse:
    chain = _chain(request)
    deleted = chain.clear_history(session_id)
    return ClearHistoryResponse(
        message=f"Cleared {deleted} turn(s) for session '{session_id}'",
        session_id=session_id,
        deleted=deleted,
    )


# ---------------------------------------------------------------------------
# Local dev entrypoint: python api/main.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )
