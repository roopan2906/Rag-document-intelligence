"""
Shared pytest fixtures.

The whole suite runs against an isolated temporary corpus and vector store, with
the offline embedder and the extractive LLM forced, so it is:

* **fast** — no model download, no network, no Mongo;
* **deterministic** — the same input documents produce the same chunks and ranks;
* **hermetic** — nothing is written into the repository.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = PROJECT_ROOT / "data" / "sample_docs"

EXTRA_DOC = """# Support Runbook (test fixture)

## Escalation

The on-call engineer must acknowledge a page within **5 minutes**. If the alert is
not acknowledged in 15 minutes the secondary on-call is paged automatically.

## Severity levels

- SEV-1: complete outage of the answer API.
- SEV-2: degraded retrieval quality or elevated latency above 3 seconds.
- SEV-3: cosmetic or documentation issues.

## Postmortems

A blameless postmortem is due within **48 hours** for every SEV-1 and SEV-2
incident, and it is reviewed in the weekly reliability meeting.
"""


@pytest.fixture(scope="session")
def test_docs_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small corpus: one markdown policy, one real PDF, one extra runbook."""
    root = tmp_path_factory.mktemp("corpus")
    shutil.copy(SAMPLE_DOCS / "nexalingo_hr_policy.md", root / "nexalingo_hr_policy.md")
    shutil.copy(SAMPLE_DOCS / "nexalingo_employee_handbook.pdf", root / "nexalingo_employee_handbook.pdf")
    (root / "support_runbook.md").write_text(EXTRA_DOC, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory, test_docs_dir: Path):
    """Isolated settings: temp store, offline embedder, extractive LLM, memory history."""
    from src.config import Settings

    root = tmp_path_factory.mktemp("store")
    return Settings(
        sample_docs_dir=test_docs_dir,
        vector_store_dir=root / "vector_store",
        upload_dir=root / "uploads",
        trace_file=root / "trace.jsonl",
        embedding_backend="offline",
        llm_provider="extractive",
        history_backend="memory",
        chunk_size=500,
        chunk_overlap=100,
        top_k=5,
        score_threshold=0.2,
        gemini_api_key="",
    )


@pytest.fixture(scope="session")
def chain(settings):
    """One RAG chain for the whole session (auto-builds the index)."""
    from src.rag_chain import RagChain

    rag = RagChain(settings=settings, trace=False)
    yield rag


@pytest.fixture()
def client(chain, monkeypatch):
    """FastAPI TestClient wired to the session chain (no second index build)."""
    from fastapi.testclient import TestClient

    import api.main as api_main

    monkeypatch.setattr(api_main, "RagChain", lambda settings=None: chain)
    with TestClient(api_main.app) as test_client:
        yield test_client
