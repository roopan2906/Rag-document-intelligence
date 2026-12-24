"""
Embedding layer.

Primary backend
---------------
``sentence-transformers/all-MiniLM-L6-v2`` — 384-dim, free, runs locally on CPU,
~80 MB. Vectors are L2-normalised so FAISS ``IndexFlatIP`` is exact cosine
similarity.

Offline fallback backend
------------------------
If the MiniLM weights cannot be loaded (no Hugging Face cache and no network,
e.g. an air-gapped CI box), we transparently switch to a deterministic
``TF-IDF -> TruncatedSVD`` embedder ("LSA"). It is fitted on the ingested
corpus, persisted next to the index, and produces the same
``embed_documents`` / ``embed_query`` interface, so **the rest of the stack is
unchanged**. The active backend is always reported by ``/health`` and stored in
the index metadata, so no result is ever mis-attributed.
"""

from __future__ import annotations

import socket
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import Settings, get_settings
from .logging_utils import get_logger

logger = get_logger(__name__)

EMBEDDER_STATE_FILE = "embedder.joblib"


class EmbedderUnavailable(RuntimeError):
    """Raised when an embedding backend cannot be initialised."""


class BaseEmbedder(ABC):
    """Common interface for every embedding backend."""

    backend: str = "base"
    model_name: str = "base"

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimensionality."""

    @property
    def is_fitted(self) -> bool:
        return True

    def fit(self, texts: Sequence[str]) -> None:  # noqa: B027 - optional hook
        """Fit on the corpus (only the offline backend needs this)."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 matrix of unit-length vectors."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    # -- persistence (offline backend overrides) --
    def save(self, directory: Path) -> None:  # noqa: B027 - optional hook
        return None

    def load(self, directory: Path) -> None:  # noqa: B027 - optional hook
        return None

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "model": self.model_name,
            "dim": self.dim,
            "fitted": self.is_fitted,
        }


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


_HUB_REACHABLE: bool | None = None


def _hub_reachable(host: str = "huggingface.co", timeout: float = 3.0) -> bool:
    """
    Cheap HTTPS probe (cached per process) so we fail over in ~3s instead of
    waiting for the Hugging Face client's 5-attempt retry ladder (~70s).
    A plain TCP connect is not enough: some sandboxes accept the connection and
    then reset the TLS handshake.
    """
    global _HUB_REACHABLE
    if _HUB_REACHABLE is not None:
        return _HUB_REACHABLE
    try:
        import httpx

        response = httpx.head(f"https://{host}/", timeout=timeout, follow_redirects=True)
        _HUB_REACHABLE = response.status_code < 500
    except Exception:  # noqa: BLE001 - any failure means "treat as offline"
        try:
            with socket.create_connection((host, 443), timeout=timeout):
                _HUB_REACHABLE = False  # TCP-only success is not enough for TLS/torch loads
        except OSError:
            _HUB_REACHABLE = False
    if not _HUB_REACHABLE:
        logger.warning(
            "%s is not reachable over HTTPS: using the offline embedding backend "
            "(set EMBEDDING_BACKEND=sentence-transformers to make this fatal)",
            host,
        )
    return _HUB_REACHABLE


# ---------------------------------------------------------------------------
# Primary backend: Hugging Face sentence-transformers
# ---------------------------------------------------------------------------
class SentenceTransformerEmbedder(BaseEmbedder):
    backend = "sentence-transformers"

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._dim: int | None = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        local_path = Path(self.model_name)
        from_hub = not local_path.exists()
        if from_hub and not _hub_reachable():
            raise EmbedderUnavailable(
                "huggingface.co is unreachable and no local model path was configured"
            )
        try:
            from sentence_transformers import SentenceTransformer  # local import: heavy

            self._model = SentenceTransformer(
                str(local_path) if not from_hub else self.model_name,
                device=self.device,
            )
            self._dim = int(self._model.get_sentence_embedding_dimension())
            logger.info(
                "Loaded sentence-transformers model %s (dim=%d, device=%s)",
                self.model_name,
                self._dim,
                self.device,
            )
        except Exception as exc:  # noqa: BLE001 - any failure means "fall back"
            raise EmbedderUnavailable(f"could not load {self.model_name}: {exc}") from exc
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._ensure_model()
        return int(self._dim or 384)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_model()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = model.encode(
            list(texts),
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


# ---------------------------------------------------------------------------
# Fallback backend: TF-IDF -> SVD (air-gapped / no-model mode)
# ---------------------------------------------------------------------------
class TfidfSvdEmbedder(BaseEmbedder):
    """
    Deterministic LSA embedder: word+bigram TF-IDF projected to a dense,
    unit-normalised space with TruncatedSVD.

    Not as semantically strong as MiniLM, but fully offline, dependency-light
    (scikit-learn only) and good enough for keyword-rich enterprise documents.
    """

    backend = "offline-tfidf-svd"

    def __init__(self, components: int = 256) -> None:
        self.model_name = f"tfidf-svd-{components}"
        self.components = components
        self._vectorizer = None
        self._svd = None
        self._dim: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self._vectorizer is not None and self._svd is not None

    @property
    def dim(self) -> int:
        return int(self._dim or self.components)

    def fit(self, texts: Sequence[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [t if t and t.strip() else "empty" for t in texts]
        if not corpus:
            raise EmbedderUnavailable("cannot fit offline embedder on an empty corpus")

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
            max_features=60_000,
        )
        matrix = self._vectorizer.fit_transform(corpus)

        max_components = min(matrix.shape[0], matrix.shape[1]) - 1
        n_components = int(max(2, min(self.components, max_components)))
        self._svd = TruncatedSVD(
            n_components=n_components, random_state=42, algorithm="randomized", n_iter=7
        )
        self._svd.fit(matrix)
        self._dim = n_components
        logger.info(
            "Fitted offline embedder on %d chunks (vocab=%d, dim=%d)",
            matrix.shape[0],
            matrix.shape[1],
            n_components,
        )

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise EmbedderUnavailable(
                "offline embedder is not fitted; build the index with src/ingest.py first"
            )

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self._require_fitted()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        sparse = self._vectorizer.transform([t if t else "empty" for t in texts])
        dense = self._svd.transform(sparse)
        return _l2_normalize(dense)

    def save(self, directory: Path) -> None:
        self._require_fitted()
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self._vectorizer,
                "svd": self._svd,
                "dim": self._dim,
                "components": self.components,
                "model_name": self.model_name,
            },
            directory / EMBEDDER_STATE_FILE,
        )
        logger.info("Saved offline embedder state -> %s", directory / EMBEDDER_STATE_FILE)

    def load(self, directory: Path) -> None:
        import joblib

        path = directory / EMBEDDER_STATE_FILE
        if not path.exists():
            raise EmbedderUnavailable(f"no persisted embedder state at {path}")
        state = joblib.load(path)
        self._vectorizer = state["vectorizer"]
        self._svd = state["svd"]
        self._dim = int(state["dim"])
        self.components = int(state.get("components", self._dim))
        self.model_name = state.get("model_name", self.model_name)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------
def build_embedder(settings: Settings | None = None, *, force: str | None = None) -> BaseEmbedder:
    """
    Resolve the embedding backend, honouring ``EMBEDDING_BACKEND``.

    ``auto`` (default) prefers sentence-transformers and silently degrades to the
    offline embedder when the model is unavailable.
    """
    settings = settings or get_settings()
    choice = force or settings.embedding_backend

    if choice in ("auto", "sentence-transformers"):
        try:
            embedder = SentenceTransformerEmbedder(settings.embedding_model)
            _ = embedder.dim  # force a real load attempt
            return embedder
        except EmbedderUnavailable as exc:
            if choice == "sentence-transformers":
                raise
            logger.warning(
                "sentence-transformers unavailable (%s); falling back to offline TF-IDF+SVD embedder. "
                "Set EMBEDDING_BACKEND=sentence-transformers to make this fatal.",
                exc,
            )
        except Exception as exc:  # noqa: BLE001 - never block ingestion
            if choice == "sentence-transformers":
                raise
            logger.warning("Embedding model load failed (%s); using offline embedder", exc)

    return TfidfSvdEmbedder()


_EMBEDDER_CACHE: dict[str, BaseEmbedder] = {}


def get_embedder(settings: Settings | None = None, *, force: str | None = None) -> BaseEmbedder:
    """Process-wide cached embedder (avoids reloading model weights per request)."""
    settings = settings or get_settings()
    key = f"{force or settings.embedding_backend}:{settings.embedding_model}"
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = build_embedder(settings, force=force)
    return _EMBEDDER_CACHE[key]


def reset_embedder_cache() -> None:
    _EMBEDDER_CACHE.clear()
