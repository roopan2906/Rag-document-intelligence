"""
RAG orchestration: retrieve -> build prompt -> generate -> parse citations.

This is the only module the API, the Streamlit app, the evaluation harness and
the notebook need to touch.

    chain = RagChain()
    chain.ask("How much is the referral bonus?", session_id="demo")
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import MAX_CONTEXT_TOKENS, MAX_HISTORY_EXCHANGES, Settings, get_settings
from .history import BaseHistoryStore, build_history_store
from .ingest import IngestStats, chunk_documents, document_registry, ingest, load_documents
from .llm import LLMChain, LLMResult, build_llm_chain, llm_health
from .logging_utils import TraceLogger, get_logger
from .prompts import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    build_user_prompt,
    format_context,
    format_history,
)
from .retriever import RetrievalResult, Retriever
from .vector_store import Hit, RagIndex

logger = get_logger(__name__)

_CITATION_WITH_PAGE = re.compile(r"\[([^\[\]\n,]+?),\s*page\s*(\d+)\]", re.IGNORECASE)
_CITATION_BARE = re.compile(r"\[([^\[\]\n,]+?\.(?:pdf|docx|txt|md|markdown))\]", re.IGNORECASE)


def count_tokens(text: str) -> int:
    """
    Dependency-free token estimate (~4 characters per token for English).

    Deliberately not tiktoken: the budget only needs to be conservative, and
    requiring a network download to size a prompt would break air-gapped runs.
    """
    return max(1, len(text) // 4)


@dataclass
class AskTimings:
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "retrieval_ms": round(self.retrieval_ms, 1),
            "generation_ms": round(self.generation_ms, 1),
            "total_ms": round(self.total_ms, 1),
        }


class RagChain:
    """End-to-end retrieval-augmented generation service."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        index: RagIndex | None = None,
        history: BaseHistoryStore | None = None,
        llm: LLMChain | None = None,
        auto_build_index: bool = True,
        trace: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.index = index or self._load_index(auto_build_index)
        self.retriever = Retriever(self.index, self.settings)
        self.history = history or build_history_store(self.settings)
        self.llm = llm or build_llm_chain(self.settings)
        self.trace = TraceLogger(self.settings.trace_file if trace else None)
        logger.info(
            "RAG chain ready — %d vectors, embedder=%s, llm=%s, history=%s",
            self.index.count,
            self.index.embedder.backend if self.index.embedder else "unknown",
            self.llm.provider_name,
            self.history.backend,
        )

    # -- construction ---------------------------------------------
    def _load_index(self, auto_build: bool) -> RagIndex:
        index = RagIndex(settings=self.settings)
        if index.load():
            return index
        if not auto_build:
            raise RuntimeError(
                f"no vector index at {index.directory}; run `python src/ingest.py --docs "
                f"data/sample_docs` first"
            )
        logger.warning("No vector index found — building one from the sample documents")
        index, stats = ingest(settings=self.settings, rebuild=True)
        logger.info("Auto-built index: %s", stats.as_dict())
        return index

    # -- introspection --------------------------------------------
    @property
    def provider(self) -> str:
        return self.llm.provider_name

    def documents(self) -> list[dict[str, Any]]:
        return self.index.documents

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "vector_count": self.index.count,
            "document_count": len(self.index.documents),
            "llm_provider": self.llm.provider_name,
            "llm_model": self.llm.model_name,
            "embedding_backend": (
                self.index.embedder.backend if self.index.embedder else "none"
            ),
            "vector_backend": self.index.backend_name,
            "history_backend": self.history.backend,
            "chunk_size": self.index.meta.get("chunk_size"),
            "chunk_overlap": self.index.meta.get("chunk_overlap"),
            "score_threshold": self.settings.score_threshold,
            "top_k": self.settings.top_k,
            "llm": llm_health(self.llm),
            "history": self.history.health(),
            "index_built_at": self.index.meta.get("built_at"),
        }

    # -- ingestion ------------------------------------------------
    def reindex(
        self,
        docs_dir: Path | str | None = None,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestStats:
        """Rebuild the whole index from a documents folder."""
        index, stats = ingest(
            docs_dir or self.settings.sample_docs_dir,
            self.settings.vector_store_dir,
            chunk_size=chunk_size or self.settings.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap,
            settings=self.settings,
            rebuild=True,
        )
        self.index = index
        self.retriever = Retriever(self.index, self.settings)
        self.trace.log("reindex", {"stats": stats.as_dict()})
        return stats

    def add_documents(self, paths: Sequence[Path | str]) -> IngestStats:
        """
        Copy new files into the corpus folder and rebuild the index.

        A full rebuild keeps chunk ids deterministic and avoids the classic
        "stale embeddings" bug of incremental appends. On a corpus this size the
        rebuild takes well under a second.
        """
        target_dir = self.settings.sample_docs_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        added: list[str] = []
        for raw in paths:
            source_path = Path(raw)
            destination = target_dir / source_path.name
            if source_path.resolve() != destination.resolve():
                destination.write_bytes(source_path.read_bytes())
            added.append(destination.name)
        logger.info("Added %d document(s): %s", len(added), ", ".join(added))
        stats = self.reindex()
        return stats

    def documents_from_paths(self, paths: Iterable[Path | str]) -> tuple[list[dict], list[dict]]:
        """Load + chunk arbitrary paths without touching the live index (dry run)."""
        documents = load_documents([Path(p) for p in paths])
        chunks = chunk_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return chunks, document_registry(documents, chunks)

    # -- query ----------------------------------------------------
    def ask(
        self,
        question: str,
        session_id: str = "default",
        *,
        top_k: int | None = None,
        use_history: bool = True,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Answer one question with citations, latency and retrieval diagnostics."""
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        timings = AskTimings()
        started = time.perf_counter()

        # 1. retrieve
        retrieval_started = time.perf_counter()
        result = self.retriever.retrieve(question, k=top_k, threshold=threshold)
        timings.retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        # 2. grounding guardrail (strict when there is no LLM to judge relevance)
        strict = self.llm.provider_name == "extractive"
        grounded = self.retriever.is_grounded(result, strict=strict)

        # 3. generate
        context_chunks = self._trim_to_budget(result.hits)
        history_turns = (
            self.history.get_history(session_id, limit=self.settings.max_history_exchanges)
            if use_history
            else []
        )

        if not grounded:
            answer = REFUSAL_MESSAGE
            llm_result = LLMResult(
                text=answer,
                provider="guardrail",
                model="retrieval-threshold",
                latency_ms=0.0,
                attempts=[f"guardrail:refused(top_score={result.top_score:.3f}, "
                          f"coverage={result.lexical_coverage:.2f})"],
                degraded=False,
            )
            refused = True
        else:
            history_text = format_history(history_turns, self.settings.max_history_exchanges)
            user_prompt = build_user_prompt(question, format_context(context_chunks), history_text)
            generation_started = time.perf_counter()
            llm_result = self.llm.generate(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                chunks=context_chunks,
                question=question,
            )
            timings.generation_ms = (time.perf_counter() - generation_started) * 1000
            answer = llm_result.text.strip()
            # Provider-aware refusal detection: the extractive provider returns
            # retrieved excerpts, which may *quote* the refusal sentence (our own
            # FAQ does). Only ask "did the model refuse?" when a model answered.
            refused = False if llm_result.provider == "extractive" else _is_refusal(answer)

        timings.total_ms = (time.perf_counter() - started) * 1000

        sources = [hit.to_dict() for hit in context_chunks]
        cited = _parse_citations(answer, context_chunks)

        payload: dict[str, Any] = {
            "answer": answer,
            "sources": sources,
            "cited_sources": cited,
            "refused": refused,
            "session_id": session_id,
            "latency_ms": round(timings.total_ms, 1),
            "timings": timings.as_dict(),
            "retrieval": result.diagnostics(),
            "llm": llm_result.as_dict(),
            "mode": llm_result.provider,
            "grounded": grounded,
            "tokens": {
                "context_tokens": sum(count_tokens(hit.text) for hit in context_chunks),
                "history_turns": len(history_turns),
            },
        }

        # 4. persist the turn (best effort: never fail an answer on history errors)
        try:
            self.history.add_turn(
                session_id,
                question,
                answer,
                sources=sources,
                latency_ms=timings.total_ms,
                provider=llm_result.provider,
                refused=refused,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to persist conversation turn: %s", exc)

        self.trace.log(
            "ask",
            {
                "session_id": session_id,
                "question": question,
                "answer_chars": len(answer),
                "refused": refused,
                "provider": llm_result.provider,
                "top_score": round(result.top_score, 4),
                "scores": result.scores,
                "sources": [f"{h.source}#{h.page}" for h in context_chunks],
                "latency_ms": round(timings.total_ms, 1),
            },
        )
        return payload

    # -- helpers --------------------------------------------------
    def _trim_to_budget(self, hits: Sequence[Hit], budget: int | None = None) -> list[Hit]:
        """Keep the highest-scoring chunks that fit in the context token budget."""
        budget = int(budget or self.settings.max_context_tokens or MAX_CONTEXT_TOKENS)
        kept: list[Hit] = []
        used = 0
        for hit in hits:
            tokens = count_tokens(hit.text)
            if kept and used + tokens > budget:
                continue
            if not kept and tokens > budget:
                truncated = hit.text[: budget * 4]
                kept.append(Hit(text=truncated, metadata=hit.metadata, score=hit.score))
                used = count_tokens(truncated)
                break
            kept.append(hit)
            used += tokens
        return kept

    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return self.history.get_history(session_id, limit=limit)

    def clear_history(self, session_id: str) -> int:
        return self.history.clear(session_id)

    def warmup_history_exchanges(self, session_id: str) -> int:
        return len(self.history.get_history(session_id, limit=MAX_HISTORY_EXCHANGES))

    def close(self) -> None:
        self.history.close()


def _is_refusal(answer: str) -> bool:
    """
    Detect a refusal generated by a language model.

    A refusal is the *whole* answer (the prompt demands exactly that sentence), so
    the phrase must appear at the start, or in a short answer. This avoids false
    positives when a retrieved document itself discusses refusals.
    """
    lowered = " ".join((answer or "").lower().split())
    if not lowered:
        return False
    if lowered.startswith(REFUSAL_MESSAGE.lower()):
        return True
    patterns = (
        "don't have enough information",
        "do not have enough information",
        "not enough information in the provided documents",
        "no information in the provided documents",
    )
    if len(lowered) <= 400 and any(pattern in lowered for pattern in patterns):
        return True
    # Long answers may end with an explicit refusal after a partial answer.
    return lowered.rstrip().endswith(REFUSAL_MESSAGE.lower())


def _parse_citations(answer: str, hits: Sequence[Hit]) -> list[dict[str, Any]]:
    """
    Map citations found in the generated text back onto retrieved sources.

    Returns only citations that correspond to a chunk that was actually in the
    context — a hallucinated filename is dropped and logged.
    """
    available = {hit.source.lower(): hit for hit in hits}
    cited: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()

    for match in _CITATION_WITH_PAGE.finditer(answer):
        name = match.group(1).strip().lower()
        page = int(match.group(2))
        for source_key, hit in available.items():
            if name == source_key or name.endswith("/" + source_key) or source_key in name:
                key = (hit.source, page)
                if key not in seen:
                    seen.add(key)
                    cited.append(
                        {"source": hit.source, "page": page, "citation": f"[{hit.source}, page {page}]"}
                    )
                break

    for match in _CITATION_BARE.finditer(answer):
        name = match.group(1).strip().lower()
        hit = available.get(name)
        if hit and (hit.source, hit.page) not in seen:
            seen.add((hit.source, hit.page))
            cited.append({"source": hit.source, "page": hit.page, "citation": hit.citation()})

    return cited
