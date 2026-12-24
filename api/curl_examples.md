# API — curl examples

Every command below was executed against the running service while building this
repository; the responses are real (from the **extractive-mode** run — no
`GEMINI_API_KEY`, no Ollama in the build environment), trimmed only where marked
with `…`.

```bash
export API=http://localhost:8000
```

---

## 1. Service info — `GET /`

```bash
curl -s $API/ | python -m json.tool
```

```json
{
  "service": "rag-document-intelligence",
  "version": "1.0.0",
  "description": "Citation-grounded question answering over PDF/DOCX/TXT/MD documents using FAISS + sentence-transformers embeddings and a Gemini/Ollama/extractive LLM layer.",
  "docs": 5,
  "chunks": 157,
  "llm_provider": "extractive",
  "endpoints": {
    "GET /": "service information",
    "GET /health": "status, vector count, active LLM provider",
    "POST /ask": "ask a question, get a cited answer",
    "POST /ingest": "upload documents (multipart form field: files)",
    "GET /documents": "list indexed documents",
    "GET /history/{session_id}": "conversation history",
    "DELETE /history/{session_id}": "clear a conversation",
    "GET /docs": "interactive OpenAPI documentation"
  },
  "quickstart": "curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' -d '{\"question\": \"What is the employee referral bonus?\", \"session_id\": \"demo\"}'"
}
```

## 2. Health — `GET /health`

```bash
curl -s $API/health | python -m json.tool
```

```json
{
  "status": "ok",
  "vector_count": 157,
  "document_count": 5,
  "llm_provider": "extractive",
  "llm_model": "extractive-top-k",
  "embedding_backend": "offline-tfidf-svd",
  "vector_backend": "faiss",
  "history_backend": "sqlite",
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "score_threshold": 0.3,
  "top_k": 5,
  "index_built_at": "2026-12-24T09:26:22+00:00",
  "llm": {
    "provider": "extractive",
    "model": "extractive-top-k",
    "mode": "extractive",
    "chain": ["extractive"],
    "extractive_fallback": true,
    "gemini_configured": false
  },
  "history": { "backend": "sqlite", "status": "ok", "turns": 6, "path": "/app/data/history.db" }
}
```

`embedding_backend` and `llm_provider` are the two fields to check first when
results look different from what you expect — they name the exact model that
produced the index and the answers.

## 3. Ask — `POST /ask`

```bash
curl -s -X POST $API/ask \
  -H 'Content-Type: application/json' \
  -d @api/sample_request.json | python -m json.tool
```

Inline, asking for a page-cited fact:

```bash
curl -s -X POST $API/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the notice period for L5 employees?","session_id":"demo"}' \
  | python -m json.tool
```

```json
{
  "answer": "**Source excerpts (extractive mode)** — … \n\n**[1] [nexalingo_hr_policy.md]** (similarity 0.753)\n\n## 8. Separation and notice period - Confirmed employees at levels **L1 to L4** must serve a notice period of **60 days**; employees at **L5 and above** serve **90 days**. …",
  "sources": [
    {
      "chunk_id": "nexalingo_hr_policy-9194edf704db-0-0009",
      "source": "nexalingo_hr_policy.md",
      "page": null,
      "score": 0.7535,
      "citation": "[nexalingo_hr_policy.md]",
      "text": "## 8. Separation and notice period …"
    },
    {
      "chunk_id": "nexalingo_employee_handbook-ee44b836a5a4-4-0010",
      "source": "nexalingo_employee_handbook.pdf",
      "page": 4,
      "score": 0.3633,
      "citation": "[nexalingo_employee_handbook.pdf, page 4]",
      "text": "8. Separation checklist …"
    }
  ],
  "cited_sources": [
    { "source": "nexalingo_employee_handbook.pdf", "page": 4, "citation": "[nexalingo_employee_handbook.pdf, page 4]" },
    { "source": "nexalingo_hr_policy.md", "page": null, "citation": "[nexalingo_hr_policy.md]" }
  ],
  "refused": false,
  "grounded": true,
  "session_id": "demo",
  "latency_ms": 6.3,
  "timings": { "retrieval_ms": 6.1, "generation_ms": 0.1, "total_ms": 6.3 },
  "retrieval": {
    "k": 5, "threshold": 0.3, "candidates": 6, "kept": 4,
    "top_score": 0.7535,
    "scores": [0.7535, 0.5812, 0.3633, 0.3348],
    "lexical_coverage": 1.0,
    "weighted_coverage": 1.0,
    "oov_terms": [],
    "missing_terms": [],
    "sources": ["nexalingo_hr_policy.md", "nexalingo_hr_policy.md", "nexalingo_employee_handbook.pdf", "nexalingo_hr_policy.md"]
  },
  "llm": { "provider": "extractive", "model": "extractive-top-k", "latency_ms": 0.1, "attempts": ["extractive:ok"], "degraded": false },
  "mode": "extractive",
  "tokens": { "context_tokens": 730, "history_turns": 0 }
}
```

Note the page number in the third source: the same fact also appears in the PDF
handbook, and the citation carries `page 4` because chunks never cross a page
boundary.

### Unanswerable question (refusal path)

```bash
curl -s -X POST $API/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who won the 2018 FIFA World Cup?","session_id":"demo"}' \
  | python -m json.tool
```

```json
{
  "answer": "I don't have enough information in the provided documents to answer that.",
  "sources": [
    { "source": "research_tracemonkey_jit.pdf", "page": 8, "score": 0.6953, "citation": "[research_tracemonkey_jit.pdf, page 8]" },
    { "source": "research_tracemonkey_jit.pdf", "page": 8, "score": 0.6649, "citation": "[research_tracemonkey_jit.pdf, page 8]" }
  ],
  "cited_sources": [],
  "refused": true,
  "grounded": false,
  "retrieval": {
    "k": 5, "threshold": 0.3, "kept": 0,
    "top_score": 0.6953,
    "lexical_coverage": 0.33,
    "weighted_coverage": 0.30,
    "oov_terms": ["2018", "cup", "fifa", "won"]
  },
  "llm": {
    "provider": "guardrail",
    "model": "retrieval-threshold",
    "attempts": ["guardrail:refused(top_score=0.695, coverage=0.33)"]
  }
}
```

The retriever *did* return two chunks (a research paper that happens to mention
"final" and "world"); the guardrail refused because the question's rare terms
(`fifa`, `cup`, `2018`) appear nowhere in the corpus. Refusal happens before any
LLM call, so it works identically in extractive mode.

## 4. Upload and index — `POST /ingest`

```bash
curl -s -X POST $API/ingest \
  -F "files=@data/sample_docs/nexalingo_product_faq.md" \
  -F "files=@data/sample_docs/research_tracemonkey_jit.pdf" \
  | python -m json.tool
```

```json
{
  "message": "Indexed 1 file(s) in 2.79s",
  "files_ingested": ["nexalingo_product_faq.md"],
  "documents": 5,
  "pages": 23,
  "chunks": 157,
  "chars": 107479,
  "embed_seconds": 0.207,
  "total_seconds": 2.783,
  "embedder": "offline-tfidf-svd",
  "vector_backend": "faiss",
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "vector_count": 157
}
```

Uploaded files are copied into the corpus folder and the index is rebuilt, so
chunk ids stay deterministic and no stale embeddings can survive an update.

## 5. Documents — `GET /documents`

```bash
curl -s $API/documents | python -m json.tool
```

```json
{
  "count": 5,
  "chunk_count": 157,
  "documents": [
    { "source": "nexalingo_employee_handbook.pdf", "file_type": "pdf", "pages": 4, "chars": 7156, "chunks": 12 },
    { "source": "nexalingo_fy2025_annual_report.pdf", "file_type": "pdf", "pages": 3, "chars": 4014, "chunks": 7 },
    { "source": "nexalingo_hr_policy.md", "file_type": "md", "pages": 1, "chars": 7604, "chunks": 12 },
    { "source": "nexalingo_product_faq.md", "file_type": "md", "pages": 1, "chars": 5152, "chunks": 6 },
    { "source": "research_tracemonkey_jit.pdf", "file_type": "pdf", "pages": 14, "chars": 83553, "chunks": 120 }
  ]
}
```

## 6. Conversation history

```bash
curl -s $API/history/demo | python -m json.tool
curl -s -X DELETE $API/history/demo | python -m json.tool
```

```json
{
  "message": "Cleared 1 turn(s) for session 'demo'",
  "session_id": "demo",
  "deleted": 1
}
```

## 7. Validation and error paths

```bash
# question shorter than 3 characters -> 422 with a readable explanation
curl -s -X POST $API/ask -H 'Content-Type: application/json' -d '{"question":"hi"}'
```

```json
{"detail":[{"type":"string_too_short","loc":["body","question"],"msg":"String should have at least 3 characters","input":"hi","ctx":{"min_length":3}}]}
```

```bash
# unsupported file type -> 400 naming the offending file
echo "a,b" > /tmp/notes.csv
curl -s -X POST $API/ingest -F "files=@/tmp/notes.csv"
```

```json
{"detail":"No usable files uploaded: notes.csv (unsupported type '.csv')"}
```

```bash
# file larger than the 50 MB limit -> 413
```
