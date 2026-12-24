"""Pydantic request/response models for the FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_SESSION = "default"


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    """A single question to the RAG pipeline."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What is the employee referral bonus?",
                "session_id": "demo-session",
                "top_k": 5,
                "use_history": True,
                "threshold": 0.3,
            }
        }
    )

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Natural-language question about the indexed documents.",
    )
    session_id: str = Field(
        default=DEFAULT_SESSION,
        min_length=1,
        max_length=128,
        description="Conversation id; pass the same value to keep multi-turn context.",
    )
    top_k: int | None = Field(
        default=None, ge=1, le=20, description="Override the retrieval depth (default 5)."
    )
    use_history: bool = Field(
        default=True, description="Include the last 3 exchanges as conversation context."
    )
    threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Override the similarity cut-off (default 0.30).",
    )

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def _clean_session(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or DEFAULT_SESSION


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------
class SourceChunk(BaseModel):
    chunk_id: str
    source: str
    page: int | None = None
    score: float
    citation: str
    text: str | None = Field(default=None, description="Truncated excerpt of the chunk.")


class CitedSource(BaseModel):
    source: str
    page: int | None = None
    citation: str


class RetrievalInfo(BaseModel):
    k: int
    threshold: float
    candidates: int
    kept: int
    top_score: float
    scores: list[float] = Field(default_factory=list)
    lexical_coverage: float = 0.0
    weighted_coverage: float = Field(
        default=0.0, description="IDF-weighted share of question terms found in the context."
    )
    oov_terms: list[str] = Field(
        default_factory=list, description="Question terms absent from the whole corpus."
    )
    missing_terms: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class LLMInfo(BaseModel):
    provider: str
    model: str
    latency_ms: float
    attempts: list[str] = Field(default_factory=list)
    degraded: bool = False


class Timings(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class TokenInfo(BaseModel):
    context_tokens: int
    history_turns: int


class AskResponse(BaseModel):
    answer: str = Field(..., description="Grounded answer with inline [file, page N] citations.")
    sources: list[SourceChunk] = Field(default_factory=list)
    cited_sources: list[CitedSource] = Field(default_factory=list)
    refused: bool = Field(..., description="True when the pipeline refused to answer.")
    grounded: bool = Field(..., description="True when retrieval cleared the grounding guardrail.")
    session_id: str
    latency_ms: float
    timings: Timings
    retrieval: RetrievalInfo
    llm: LLMInfo
    mode: str = Field(..., description="Provider that produced the answer.")
    tokens: TokenInfo


class HistoryTurn(BaseModel):
    turn_id: str
    session_id: str
    created_at: str
    question: str
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float | None = None
    provider: str | None = None
    refused: bool = False


class HistoryResponse(BaseModel):
    session_id: str
    turns: list[HistoryTurn]
    count: int


class DocumentInfo(BaseModel):
    source: str
    doc_id: str | None = None
    file_type: str | None = None
    pages: int | None = None
    chars: int | None = None
    chunks: int | None = None
    path: str | None = None


class DocumentsResponse(BaseModel):
    count: int
    chunk_count: int
    documents: list[DocumentInfo]


class IngestResponse(BaseModel):
    message: str
    files_ingested: list[str]
    documents: int
    pages: int
    chunks: int
    chars: int
    embed_seconds: float
    total_seconds: float
    embedder: str
    vector_backend: str
    chunk_size: int
    chunk_overlap: int
    vector_count: int


class ClearHistoryResponse(BaseModel):
    message: str
    session_id: str
    deleted: int


class LLMHealth(BaseModel):
    provider: str
    model: str
    mode: str
    chain: list[str] = Field(default_factory=list)
    extractive_fallback: bool = True
    gemini_configured: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    vector_count: int
    document_count: int
    llm_provider: str
    llm_model: str
    embedding_backend: str
    vector_backend: str
    history_backend: str
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    score_threshold: float
    top_k: int
    index_built_at: str | None = None
    llm: LLMHealth | None = None
    history: dict[str, Any] | None = None


class ServiceInfo(BaseModel):
    service: str
    version: str
    description: str
    docs: int
    chunks: int
    llm_provider: str
    endpoints: dict[str, str]
    quickstart: str
