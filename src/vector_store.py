"""
Vector store layer: FAISS (primary) with a Chroma fallback.

Layout persisted under ``data/vector_store/``::

    index.faiss        # FAISS IndexFlatIP (cosine via L2-normalised vectors)
    chunks.jsonl       # one JSON record per chunk: text + metadata
    meta.json          # embedder/chunk config, counts, per-document registry
    embedder.joblib    # only present for the offline TF-IDF+SVD embedder

``RagIndex`` is the single object the retriever/API/Streamlit app talk to. It
owns the embedder that produced the vectors, so query embeddings can never drift
from the index build.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .config import Settings, get_settings
from .embeddings import (
    BaseEmbedder,
    EmbedderUnavailable,
    SentenceTransformerEmbedder,
    TfidfSvdEmbedder,
    get_embedder,
)
from .logging_utils import get_logger

logger = get_logger(__name__)

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
META_FILE = "meta.json"
EMBEDDER_FILE = "embedder.joblib"


@dataclass
class Hit:
    """One retrieved chunk."""

    text: str
    metadata: dict[str, Any]
    score: float

    @property
    def chunk_id(self) -> str:
        return str(self.metadata.get("chunk_id", ""))

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "unknown"))

    @property
    def page(self) -> int | None:
        page = self.metadata.get("page")
        return int(page) if page is not None else None

    def citation(self) -> str:
        """Human/LLM-facing citation, e.g. ``[nexalingo_hr_policy.md, page 2]``."""
        if self.page:
            return f"[{self.source}, page {self.page}]"
        return f"[{self.source}]"

    def to_dict(self, *, include_text: bool = True, text_chars: int = 600) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "score": round(float(self.score), 4),
            "citation": self.citation(),
        }
        if include_text:
            snippet = self.text.strip()
            payload["text"] = snippet[:text_chars] + ("…" if len(snippet) > text_chars else "")
        return payload


class BaseVectorStore:
    """Minimal store contract shared by FAISS and Chroma."""

    name = "base"

    def __init__(self) -> None:
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def build(self, vectors: np.ndarray, chunks: Sequence[dict[str, Any]]) -> None:
        raise NotImplementedError

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, int]]:
        """Return ``(score, row_index)`` pairs, best first."""
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        raise NotImplementedError

    def load(self, directory: Path) -> None:
        raise NotImplementedError


class FaissVectorStore(BaseVectorStore):
    """Exact cosine search with FAISS ``IndexFlatIP`` (unit vectors => IP == cosine)."""

    name = "faiss"

    def __init__(self) -> None:
        super().__init__()
        self._index = None
        self._dim: int | None = None

    @property
    def dim(self) -> int | None:
        return self._dim

    def build(self, vectors: np.ndarray, chunks: Sequence[dict[str, Any]]) -> None:
        import faiss

        vectors = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("cannot build a FAISS index from an empty embedding matrix")
        if vectors.shape[0] != len(chunks):
            raise ValueError("embedding count does not match chunk count")

        self._dim = int(vectors.shape[1])
        self._index = faiss.IndexFlatIP(self._dim)
        self._index.add(vectors)
        self._count = int(self._index.ntotal)
        logger.info("Built FAISS IndexFlatIP: %d vectors, dim=%d", self._count, self._dim)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, int]]:
        if self._index is None:
            raise RuntimeError("FAISS index is not loaded")
        query = np.ascontiguousarray(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        k = max(1, min(int(k), self._count))
        scores, indices = self._index.search(query, k)
        return [
            (float(score), int(idx))
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        ]

    def save(self, directory: Path) -> None:
        import faiss

        directory.mkdir(parents=True, exist_ok=True)
        if self._index is None:
            raise RuntimeError("nothing to save: FAISS index is empty")
        faiss.write_index(self._index, str(directory / INDEX_FILE))

    def load(self, directory: Path) -> None:
        import faiss

        path = directory / INDEX_FILE
        if not path.exists():
            raise FileNotFoundError(path)
        self._index = faiss.read_index(str(path))
        self._dim = int(self._index.d)
        self._count = int(self._index.ntotal)
        logger.info("Loaded FAISS index: %d vectors, dim=%d", self._count, self._dim)


class ChromaVectorStore(BaseVectorStore):
    """
    Chroma fallback store (used automatically when FAISS cannot be imported).

    Embeddings are passed in explicitly, so Chroma never downloads its own
    default model — the pipeline keeps using the same embedder as the index.
    """

    name = "chroma"

    COLLECTION = "rag_chunks"

    def __init__(self) -> None:
        super().__init__()
        self._client = None
        self._collection = None
        self._dir: Path | None = None
        self._chunks: list[dict[str, Any]] = []

    def bind(self, directory: Path) -> None:
        """Attach a persistence directory and open a client (fresh build path)."""
        import chromadb

        self._dir = directory
        (directory / "chroma").mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(directory / "chroma"))

    def build(self, vectors: np.ndarray, chunks: Sequence[dict[str, Any]]) -> None:
        if self._dir is None:
            raise RuntimeError("ChromaVectorStore requires a directory (set during load)")
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[0] == 0:
            raise ValueError("cannot build a Chroma collection from an empty embedding matrix")

        self._chunks = [dict(c) for c in chunks]
        self._collection = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        existing = self._collection.count()
        if existing:
            self._client.delete_collection(self.COLLECTION)
            self._collection = self._client.get_or_create_collection(
                self.COLLECTION, metadata={"hnsw:space": "cosine"}
            )

        batch = 256
        for start in range(0, vectors.shape[0], batch):
            stop = min(start + batch, vectors.shape[0])
            self._collection.add(
                ids=[c["metadata"]["chunk_id"] for c in self._chunks[start:stop]],
                embeddings=vectors[start:stop].tolist(),
                documents=[c["text"] for c in self._chunks[start:stop]],
                metadatas=[_chroma_safe_metadata(c["metadata"]) for c in self._chunks[start:stop]],
            )
        self._count = int(self._collection.count())
        logger.info("Built Chroma collection: %d vectors", self._count)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[float, int]]:
        if self._collection is None:
            raise RuntimeError("Chroma collection is not loaded")
        k = max(1, min(int(k), self._count))
        result = self._collection.query(
            query_embeddings=[np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results=k,
            include=["distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        id_to_row = {str(c["metadata"]["chunk_id"]): i for i, c in enumerate(self._chunks)}
        hits: list[tuple[float, int]] = []
        for chunk_id, distance in zip(ids, distances):
            row = id_to_row.get(str(chunk_id))
            if row is not None:
                # cosine distance -> cosine similarity
                hits.append((float(1.0 - float(distance)), row))
        return hits

    def save(self, directory: Path) -> None:
        # Chroma persists itself; chunks snapshot is written by RagIndex.
        return None

    def load(self, directory: Path) -> None:
        import chromadb

        self._dir = directory
        (directory / "chroma").mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(directory / "chroma"))
        try:
            self._collection = self._client.get_collection(self.COLLECTION)
        except Exception as exc:  # noqa: BLE001 - collection may not exist yet
            logger.warning("Chroma collection not found (%s); rebuild required", exc)
            self._collection = None
            self._count = 0
            return
        self._count = int(self._collection.count())

    def set_chunks(self, chunks: Sequence[dict[str, Any]]) -> None:
        self._chunks = [dict(c) for c in chunks]

    def reset(self) -> None:
        if self._client is not None and self._collection is not None:
            try:
                self._client.delete_collection(self.COLLECTION)
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                pass
        self._collection = None
        self._count = 0


def _chroma_safe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chroma only accepts str/int/float/bool metadata values."""
    safe: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class RagIndex:
    """
    High-level index facade: build / load / search over chunks + vectors.

    The embedder that produced the vectors is loaded together with the index so
    that query-time embeddings are always compatible.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        directory: Path | str | None = None,
        *,
        backend: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.directory = Path(directory or self.settings.vector_store_dir)
        self._backend_choice = backend or self.settings.vector_backend
        self.store: BaseVectorStore | None = None
        self.chunks: list[dict[str, Any]] = []
        self.meta: dict[str, Any] = {}
        self.embedder: BaseEmbedder | None = None

    # -- properties -------------------------------------------------
    @property
    def exists(self) -> bool:
        return (self.directory / META_FILE).exists() and (self.directory / CHUNKS_FILE).exists()

    @property
    def count(self) -> int:
        return self.store.count if self.store else len(self.chunks)

    @property
    def loaded(self) -> bool:
        return self.store is not None and bool(self.chunks)

    @property
    def backend_name(self) -> str:
        return self.store.name if self.store else self._backend_choice

    @property
    def documents(self) -> list[dict[str, Any]]:
        return list(self.meta.get("documents", []))

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "directory": str(self.directory),
            "vector_count": self.count,
            "chunk_count": len(self.chunks),
            "document_count": len(self.documents),
            "embedder": (self.embedder.describe() if self.embedder else None),
            "chunk_size": self.meta.get("chunk_size"),
            "chunk_overlap": self.meta.get("chunk_overlap"),
            "built_at": self.meta.get("built_at"),
        }

    # -- construction ----------------------------------------------
    def _new_store(self) -> BaseVectorStore:
        if self._backend_choice == "chroma":
            store = ChromaVectorStore()
            store.bind(self.directory)
            return store
        try:
            import faiss  # noqa: F401

            return FaissVectorStore()
        except Exception as exc:  # noqa: BLE001 - documented fallback path
            logger.warning("FAISS unavailable (%s); falling back to Chroma", exc)
            store = ChromaVectorStore()
            store.bind(self.directory)
            return store

    def build(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        embedder: BaseEmbedder | None = None,
        documents: Sequence[dict[str, Any]] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Embed ``chunks`` (fitting the embedder if required) and persist the index."""
        if not chunks:
            raise ValueError("cannot build an index with zero chunks")

        embedder = embedder or self.embedder or get_embedder(self.settings)
        if not embedder.is_fitted:
            embedder.fit([c["text"] for c in chunks])
        self.embedder = embedder

        texts = [c["text"] for c in chunks]
        vectors = embedder.embed_documents(texts)

        self.chunks = [dict(c) for c in chunks]
        store = self._new_store()
        store.build(vectors, self.chunks)
        self.store = store

        self.meta = {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "backend": store.name,
            "embedder": embedder.describe(),
            "chunk_size": chunk_size if chunk_size is not None else self.settings.chunk_size,
            "chunk_overlap": (
                chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
            ),
            "chunk_count": len(self.chunks),
            "vector_count": int(vectors.shape[0]),
            "dim": int(vectors.shape[1]),
            "documents": list(documents or []),
        }

        if persist:
            self.save()
        logger.info(
            "Index ready: %d chunks from %d documents (backend=%s, embedder=%s)",
            len(self.chunks),
            len(self.meta["documents"]),
            store.name,
            embedder.backend,
        )
        return self.meta

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.store is None:
            raise RuntimeError("no store to persist")
        if isinstance(self.store, ChromaVectorStore):
            self.store.set_chunks(self.chunks)
        self.store.save(self.directory)
        _write_jsonl(self.directory / CHUNKS_FILE, self.chunks)
        if self.embedder is not None and isinstance(self.embedder, TfidfSvdEmbedder):
            self.embedder.save(self.directory)
        elif (self.directory / EMBEDDER_FILE).exists():
            (self.directory / EMBEDDER_FILE).unlink()
        (self.directory / META_FILE).write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Persisted index -> %s", self.directory)

    def load(self) -> bool:
        """Load an existing index. Returns ``False`` when nothing usable is on disk."""
        if not self.exists:
            return False
        try:
            self.meta = json.loads((self.directory / META_FILE).read_text(encoding="utf-8"))
            self.chunks = _read_jsonl(self.directory / CHUNKS_FILE)
            embedder_meta = self.meta.get("embedder", {})
            backend = str(embedder_meta.get("backend", ""))

            if backend.startswith("offline") or (self.directory / EMBEDDER_FILE).exists():
                embedder: BaseEmbedder = TfidfSvdEmbedder()
                embedder.load(self.directory)
            else:
                embedder = SentenceTransformerEmbedder(
                    str(embedder_meta.get("model", self.settings.embedding_model))
                )
                _ = embedder.dim  # validate it still loads
            self.embedder = embedder

            store = self._new_store()
            if isinstance(store, ChromaVectorStore):
                store.set_chunks(self.chunks)
            store.load(self.directory)
            self.store = store

            if store.count != len(self.chunks):
                logger.warning(
                    "Index/chunk mismatch (%d vectors vs %d chunks); rebuild recommended",
                    store.count,
                    len(self.chunks),
                )
            logger.info(
                "Loaded index: %d vectors, backend=%s, embedder=%s",
                store.count,
                store.name,
                embedder.backend,
            )
            return True
        except Exception as exc:  # noqa: BLE001 - corrupt index => rebuild path
            logger.warning("Failed to load index from %s: %s", self.directory, exc)
            self.store = None
            self.chunks = []
            return False

    def load_or_build(
        self,
        chunks_provider=None,
        *,
        rebuild: bool = False,
    ) -> "RagIndex":
        """
        Load the persisted index, or (re)build it.

        ``chunks_provider`` is an optional callable returning
        ``(chunks, documents, chunk_size, chunk_overlap)``; it is only invoked
        when a build is required.
        """
        if not rebuild and self.load():
            return self
        if chunks_provider is None:
            if self.exists:
                raise RuntimeError("index exists but could not be loaded, and no rebuild source given")
            raise RuntimeError(
                "no index found; run `python src/ingest.py --docs data/sample_docs` first"
            )
        chunks, documents, chunk_size, chunk_overlap = chunks_provider()
        self.build(
            chunks,
            documents=documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return self

    # -- query -----------------------------------------------------
    def search(
        self,
        query: str,
        k: int | None = None,
        *,
        threshold: float | None = None,
    ) -> list[Hit]:
        """Semantic top-k search with an optional similarity cut-off."""
        if not self.loaded:
            raise RuntimeError("index is not loaded")
        assert self.embedder is not None
        k = int(k or self.settings.top_k)
        threshold = self.settings.score_threshold if threshold is None else float(threshold)

        query_vector = self.embedder.embed_query(query)
        raw = self.store.search(query_vector, k=max(k, 1))  # type: ignore[union-attr]

        hits: list[Hit] = []
        for score, row in raw:
            if row < 0 or row >= len(self.chunks):
                continue
            chunk = self.chunks[row]
            hits.append(Hit(text=chunk["text"], metadata=chunk.get("metadata", {}), score=score))

        kept = [h for h in hits if h.score >= threshold]
        dropped = len(hits) - len(kept)
        if dropped:
            logger.info("Threshold %.2f dropped %d/%d chunks", threshold, dropped, len(hits))
        return kept

    def search_unfiltered(self, query: str, k: int | None = None) -> list[Hit]:
        """Top-k without the similarity cut-off (used by evaluation diagnostics)."""
        return self.search(query, k=k, threshold=-1.0)

    def clear(self) -> None:
        """Delete the persisted index and the in-memory state."""
        if self.directory.exists():
            shutil.rmtree(self.directory, ignore_errors=True)
        self.store = None
        self.chunks = []
        self.meta = {}
        self.embedder = None
        logger.info("Cleared vector store at %s", self.directory)


def embedder_from_state(state: dict[str, Any]) -> BaseEmbedder:
    """Rebuild an embedder described by ``meta.json`` (used by tooling/tests)."""
    backend = str(state.get("backend", ""))
    if backend.startswith("offline"):
        embedder = TfidfSvdEmbedder()
        return embedder
    try:
        return SentenceTransformerEmbedder(str(state.get("model", "")))
    except EmbedderUnavailable as exc:  # pragma: no cover - defensive
        logger.warning("Cannot rebuild embedder %s: %s", state, exc)
        raise
