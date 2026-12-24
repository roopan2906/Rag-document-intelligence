"""
Smoke and behaviour tests for the RAG platform.

Coverage:
    1. text cleaning (page numbers, hyphenation, whitespace)
    2. ingestion + chunk metadata (source, page, chunk id)
    3. FAISS persistence round-trip
    4. retrieval: k results, descending scores, threshold filtering
    5. answer generation with citations
    6. refusal on unanswerable questions
    7. multi-turn history (chain + API)
    8. API endpoints: /, /health, /ask, /ingest, /documents, /history, validation
    9. context token budgeting

Run:  pytest -v
"""

from __future__ import annotations

import math

import pytest

from src.config import Settings
from src.ingest import chunk_documents, clean_text, discover_documents, ingest, load_documents
from src.rag_chain import RagChain, count_tokens
from src.vector_store import RagIndex

KNOWN_QUESTION = "What is the employee referral bonus?"
KNOWN_ANSWER_FRAGMENT = "50,000"
UNANSWERABLE_QUESTION = "Who won the 2018 FIFA World Cup final?"


# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------
def test_clean_text_removes_page_numbers_and_repairs_hyphenation():
    raw = "This is an exam-\nple of a broken word.\n\n\n\nPage 3 of 14\nNext line   here.\n42"
    cleaned = clean_text(raw)
    assert "example" in cleaned
    assert "Page 3 of 14" not in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned.endswith("Next line here.") or "Next line here." in cleaned


# ---------------------------------------------------------------------------
# 2. Ingestion
# ---------------------------------------------------------------------------
def test_discover_documents_finds_supported_files(settings):
    paths = discover_documents(settings.sample_docs_dir)
    suffixes = {path.suffix.lower() for path in paths}
    assert paths, "expected at least one document in the fixture corpus"
    assert suffixes <= {".pdf", ".docx", ".txt", ".md", ".markdown"}
    assert ".pdf" in suffixes and ".md" in suffixes


def test_load_documents_extracts_text(settings):
    documents = load_documents(discover_documents(settings.sample_docs_dir))
    assert len(documents) >= 3
    for document in documents:
        assert document.char_count > 200
        assert document.doc_id
    pdf = next(doc for doc in documents if doc.file_type == "pdf")
    assert pdf.page_count >= 2, "PDF pages must be tracked for citations"
    assert all(page.page for page in pdf.pages), "every PDF page needs a page number"


def test_chunking_preserves_provenance(settings):
    documents = load_documents(discover_documents(settings.sample_docs_dir))
    chunks = chunk_documents(documents, chunk_size=500, chunk_overlap=100)
    assert len(chunks) > 10
    for chunk in chunks:
        metadata = chunk["metadata"]
        assert chunk["text"].strip()
        assert metadata["source"]
        assert metadata["chunk_id"]
        assert isinstance(metadata["chunk_index"], int)
        assert metadata["page"] is None or metadata["page"] >= 1
    assert len({chunk["metadata"]["chunk_id"] for chunk in chunks}) == len(chunks)


def test_ingest_builds_persisted_index(settings, tmp_path):
    index, stats = ingest(
        settings.sample_docs_dir,
        tmp_path / "store",
        chunk_size=400,
        chunk_overlap=80,
        settings=settings,
        rebuild=True,
    )
    assert stats.chunks > 0
    assert stats.documents >= 3
    assert index.count == stats.chunks
    assert (tmp_path / "store" / "meta.json").exists()
    assert (tmp_path / "store" / "chunks.jsonl").exists()
    # the demo index was produced by the offline embedder -> state persisted
    assert (tmp_path / "store" / "embedder.joblib").exists()


# ---------------------------------------------------------------------------
# 3. Vector store
# ---------------------------------------------------------------------------
def test_index_persists_and_reloads(chain, tmp_path):
    original = chain.index
    assert original.count > 0

    copy = RagIndex(settings=chain.settings, directory=tmp_path / "copy")
    copy.build(
        original.chunks[:20],
        embedder=original.embedder,
        documents=original.documents,
        chunk_size=chain.settings.chunk_size,
        chunk_overlap=chain.settings.chunk_overlap,
    )
    reloaded = RagIndex(settings=chain.settings, directory=tmp_path / "copy")
    assert reloaded.load() is True
    assert reloaded.count == 20
    hits = reloaded.search("referral bonus", k=3, threshold=-1.0)
    assert len(hits) == 3
    assert all(0.0 <= hit.score <= 1.0 + 1e-6 for hit in hits)


# ---------------------------------------------------------------------------
# 4. Retrieval
# ---------------------------------------------------------------------------
def test_search_returns_k_results_with_scores(chain):
    hits = chain.index.search_unfiltered(KNOWN_QUESTION, k=5)
    assert len(hits) == 5
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(math.isfinite(score) for score in scores)
    assert all(hit.text and hit.source for hit in hits)
    for hit in hits:
        assert hit.citation().startswith("[")


def test_retrieval_threshold_filters_low_scores(chain):
    loose = chain.retriever.retrieve(KNOWN_QUESTION, k=5, threshold=0.0)
    strict = chain.retriever.retrieve(KNOWN_QUESTION, k=5, threshold=0.99)
    assert len(loose.hits) >= len(strict.hits)
    assert strict.hits == []
    assert loose.top_score >= strict.top_score


def test_retrieval_finds_the_policy_document(chain):
    result = chain.retriever.retrieve(KNOWN_QUESTION, k=5)
    assert result.hits, "expected at least one hit above the threshold"
    assert any(hit.source.endswith(".md") for hit in result.hits)


# ---------------------------------------------------------------------------
# 5 & 6. Answers and refusals
# ---------------------------------------------------------------------------
def test_ask_returns_grounded_answer_with_sources(chain):
    payload = chain.ask(KNOWN_QUESTION, session_id="test-answer")
    assert payload["answer"].strip()
    assert KNOWN_ANSWER_FRAGMENT in payload["answer"]
    assert payload["refused"] is False
    assert payload["grounded"] is True
    assert payload["sources"], "every grounded answer must return sources"
    assert payload["sources"][0]["citation"].startswith("[")
    assert payload["latency_ms"] > 0
    assert payload["retrieval"]["top_score"] > 0


def test_unanswerable_question_triggers_refusal(chain):
    payload = chain.ask(UNANSWERABLE_QUESTION, session_id="test-refusal")
    assert payload["refused"] is True
    assert "don't have enough information" in payload["answer"].lower()
    assert payload["grounded"] is False


# ---------------------------------------------------------------------------
# 7. History
# ---------------------------------------------------------------------------
def test_multi_turn_history_roundtrip(chain):
    session = "test-history"
    chain.clear_history(session)
    chain.ask(KNOWN_QUESTION, session_id=session)
    chain.ask("How long is the probation period?", session_id=session)

    turns = chain.get_history(session)
    assert len(turns) == 2
    assert turns[0]["question"] == KNOWN_QUESTION
    assert turns[1]["question"].startswith("How long")
    assert turns[0]["sources"], "history must remember the sources of each turn"
    assert chain.clear_history(session) == 2
    assert chain.get_history(session) == []


# ---------------------------------------------------------------------------
# 9. Token budgeting
# ---------------------------------------------------------------------------
def test_token_budget_trims_context(chain):
    hits = chain.index.search_unfiltered(KNOWN_QUESTION, k=5)
    trimmed = chain._trim_to_budget(hits, budget=120)
    assert trimmed, "the first chunk is always kept"
    assert sum(count_tokens(hit.text) for hit in trimmed) <= 130


def test_token_counter_is_sane():
    assert 1 <= count_tokens("hello") <= 5
    assert count_tokens("a" * 400) == 100


# ---------------------------------------------------------------------------
# 8. API
# ---------------------------------------------------------------------------
def test_api_root(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "rag-document-intelligence"
    assert body["chunks"] > 0
    assert "POST /ask" in body["endpoints"]


def test_api_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["vector_count"] > 0
    assert body["llm_provider"] in {"extractive", "gemini", "ollama"}
    assert body["embedding_backend"] == "offline-tfidf-svd"
    assert body["history_backend"] == "memory"


def test_api_ask(client):
    response = client.post(
        "/ask", json={"question": KNOWN_QUESTION, "session_id": "api-test"}
    )
    assert response.status_code == 200
    body = response.json()
    assert KNOWN_ANSWER_FRAGMENT in body["answer"]
    assert body["refused"] is False
    assert body["sources"]
    assert body["timings"]["total_ms"] >= 0
    assert body["mode"] == "extractive"


def test_api_ask_refusal(client):
    response = client.post(
        "/ask", json={"question": UNANSWERABLE_QUESTION, "session_id": "api-test"}
    )
    assert response.status_code == 200
    assert response.json()["refused"] is True


def test_api_ask_validation(client):
    too_short = client.post("/ask", json={"question": "hi"})
    assert too_short.status_code == 422
    missing = client.post("/ask", json={})
    assert missing.status_code == 422


def test_api_documents(client):
    response = client.get("/documents")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 3
    assert body["chunk_count"] > 0
    assert all(doc["source"] for doc in body["documents"])


def test_api_ingest_upload(client, tmp_path):
    before = client.get("/documents").json()["chunk_count"]
    upload = tmp_path / "vendor_terms.md"
    upload.write_text(
        "# Vendor Terms\n\nPayment terms are net 45 days from invoice date. "
        "Late payment attracts interest of 1.5 percent per month.\n",
        encoding="utf-8",
    )
    response = client.post(
        "/ingest", files={"files": ("vendor_terms.md", upload.read_bytes(), "text/markdown")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["files_ingested"] == ["vendor_terms.md"]
    assert body["chunks"] > 0
    after = client.get("/documents").json()["chunk_count"]
    assert after > before


def test_api_ingest_rejects_unsupported_type(client):
    response = client.post(
        "/ingest", files={"files": ("notes.csv", b"a,b\n1,2\n", "text/csv")}
    )
    assert response.status_code == 400
    assert "unsupported" in response.json()["detail"].lower()


def test_api_history_endpoints(client):
    session = "api-history"
    client.post("/ask", json={"question": KNOWN_QUESTION, "session_id": session})
    history = client.get(f"/history/{session}")
    assert history.status_code == 200
    assert history.json()["count"] == 1

    cleared = client.delete(f"/history/{session}")
    assert cleared.status_code == 200
    assert cleared.json()["deleted"] == 1
    assert client.get(f"/history/{session}").json()["count"] == 0


# ---------------------------------------------------------------------------
# Settings guardrails
# ---------------------------------------------------------------------------
def test_settings_reject_invalid_overlap():
    with pytest.raises(ValueError):
        Settings(chunk_size=200, chunk_overlap=200)


def test_chain_reports_health(chain):
    health = chain.health()
    assert health["status"] == "ok"
    assert health["vector_count"] == chain.index.count
    assert health["llm_provider"] == "extractive"
    assert health["llm"]["chain"] == ["extractive"]


def test_chain_requires_index_when_auto_build_disabled(settings, tmp_path):
    empty_settings = settings.model_copy(update={"vector_store_dir": tmp_path / "nothing"})
    with pytest.raises(RuntimeError):
        RagChain(settings=empty_settings, auto_build_index=False)


# ---------------------------------------------------------------------------
# Provider pinning (LLM_PROVIDER / HISTORY_BACKEND)
# ---------------------------------------------------------------------------
def test_forced_extractive_is_deterministic(settings):
    from src.llm import build_llm_chain

    pinned = settings.model_copy(update={"llm_provider": "extractive", "gemini_api_key": ""})
    chain = build_llm_chain(pinned)
    assert [p.name for p in chain.providers] == ["extractive"]
    assert chain.provider_name == "extractive"


def test_forced_gemini_without_key_keeps_extractive_fallback(settings):
    from src.llm import build_llm_chain

    pinned = settings.model_copy(update={"llm_provider": "gemini", "gemini_api_key": ""})
    chain = build_llm_chain(pinned)
    assert [p.name for p in chain.providers] == ["gemini", "extractive"]


def test_forced_sqlite_history_backend(settings, tmp_path):
    from src.history import build_history_store

    pinned = settings.model_copy(update={"history_backend": "sqlite"})
    store = build_history_store(pinned)
    assert type(store).__name__ == "SqliteHistoryStore"
    assert store.health()["status"] == "ok"


def test_forced_memory_history_backend(settings):
    from src.history import build_history_store

    pinned = settings.model_copy(update={"history_backend": "memory"})
    assert type(build_history_store(pinned)).__name__ == "InMemoryHistoryStore"
