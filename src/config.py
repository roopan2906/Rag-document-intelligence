"""
Central configuration for the RAG platform.

Every tunable lives here and is overridable through environment variables
(see `.env.example`). Values are read once into a cached `Settings` instance so
that the API, the Streamlit app, the evaluation harness and the tests all agree
on the same retrieval configuration.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------
# Chunking constants (Step 2). Tuned via the evaluation harness:
# see reports/evaluation_report.md for the 1000 -> 700 comparison.
# ------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Retrieval constants (Step 5)
DEFAULT_TOP_K = 5
DEFAULT_SCORE_THRESHOLD = 0.30

# Prompt / context budget
MAX_CONTEXT_TOKENS = 3000
MAX_HISTORY_EXCHANGES = 3

# Text extraction / cleaning
MIN_PAGE_CHARS = 25
HEADER_FOOTER_REPEAT_RATIO = 0.6

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


class Settings(BaseSettings):
    """Runtime settings, loaded from environment / .env with sane defaults."""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- LLM ----
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_api_base: str = "https://generativelanguage.googleapis.com/v1beta"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    llm_timeout_s: float = 60.0
    llm_provider: Literal["auto", "gemini", "ollama", "extractive"] = "auto"

    # ---- History store ----
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "rag_intelligence"
    mongo_timeout_ms: int = 1500
    history_backend: Literal["auto", "mongo", "sqlite", "memory"] = "auto"

    # ---- Embeddings ----
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # auto -> try sentence-transformers, fall back to the offline TF-IDF+SVD
    # embedder when the model cannot be loaded (no network / no HF cache).
    embedding_backend: Literal["auto", "sentence-transformers", "offline"] = "auto"

    # ---- Retrieval ----
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    max_context_tokens: int = MAX_CONTEXT_TOKENS
    max_history_exchanges: int = MAX_HISTORY_EXCHANGES
    # Grounding guardrail (used when no LLM is available to judge relevance):
    # minimum IDF-weighted share of the question's content words that must appear
    # in the retrieved context. Calibrated in evaluation/results/metrics_report.md.
    min_weighted_coverage: float = 0.40

    # ---- Vector store ----
    vector_backend: Literal["faiss", "chroma"] = "faiss"
    vector_store_dir: Path = Field(default=PROJECT_ROOT / "data" / "vector_store")
    sample_docs_dir: Path = Field(default=PROJECT_ROOT / "data" / "sample_docs")
    upload_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")

    # ---- Services ----
    api_url: str = "http://localhost:8000"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "*"

    # ---- Misc ----
    log_level: str = "INFO"
    trace_file: Path = Field(default=PROJECT_ROOT / "data" / "rag_trace.jsonl")

    @field_validator("vector_store_dir", "sample_docs_dir", "upload_dir", mode="after")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        """Resolve relative paths against the project root, not the CWD."""
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", DEFAULT_CHUNK_SIZE)
        if value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor shared by every entrypoint."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the cache (used by tests after mutating the environment)."""
    get_settings.cache_clear()
    return get_settings()


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
