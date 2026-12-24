# API — curl examples

Every command below was executed against the running service while building this
repository; the responses shown are real (from the extractive-mode run, i.e. no
`GEMINI_API_KEY` and no Ollama present).

Set a base URL once:

```bash
export API=http://localhost:8000
```

---

## 1. Service info

```bash
curl -s $API/ | python -m json.tool
```

```json
{
  "service": "rag-document-intelligence",
  "version": "1.0.0",
  "description": "Citation-grounded question answering over PDF/DOCX/TXT/MD documents ...",
  "docs": 5,
  "chunks": 157,
  "llm_provider": "extractive",
  "endpoints": { "POST /ask": "ask a question, get a cited answer", "...": "..." },
  "quickstart": "curl -X POST http://localhost:8000/ask ..."
}
```

## 2. Health

```bash
curl -s $API/health | python -m json.tool
```

```json
{
  "status": "ok",
  "vector_count": 157,
  "document_count": 5,
  "llm_provider": "extractive",
  "embedding_backend": "offline-tfidf-svd",
  "vector_backend": "faiss",
  "history_backend": "sqlite",
  "score_threshold": 0.3,
  "top_k": 5,
  "llm": { "provider": "extractive", "mode": "extractive", "chain": ["extractive"] }
}
```

## 3. Ask a question

```bash
curl -s -X POST $API/ask \
  -H 'Content-Type: application/json' \
  -d @api/sample_request.json | python -m json.tool
```

Inline version:

```bash
curl -s -X POST $API/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the notice period for L5 employees?","session_id":"demo"}' \
  | python -m json.tool
```

Response (truncated):

```json
{
  "answer": "**[1] [nexalingo_hr_policy.md]** (similarity 0.753) ... employees at L5 and above serve 90 days ...",
  "sources": [
    {
      "chunk_id": "nexalingo_hr_policy-9194edf704db-0-0007",
      "source": "nexalingo_hr_policy.md",
      "page": null,
      "score": 0.7531,
      "citation": "[nexalingo_hr_policy.md]",
      "text": "## 8. Separation and notice period - Confirmed employees at levels L1 to L4 ..."
    }
  ],
  "cited_sources": [{ "source": "nexalingo_hr_policy.md", "page": null, "citation": "[nexalingo_hr_policy.md]" }],
  "refused": false,
  "grounded": true,
  "session_id": "demo",
  "latency_ms": 21.4,
  "timings": { "retrieval_ms": 18.9, "generation_ms": 0.4, "total_ms": 23.6 },
  "retrieval": { "k": 5, "threshold": 0.3, "kept": 4, "top_score": 0.7531, "lexical_coverage": 1.0 },
  "llm": { "provider": "extractive", "model": "extractive-top-k", "attempts": ["extractive:ok"] },
  "mode": "extractive",
  "tokens": { "context_tokens": 812, "history_turns": 0 }
}
```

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
  "refused": true,
  "grounded": false,
  "llm": { "provider": "guardrail", "attempts": ["guardrail:refused(top_score=0.695, coverage=0.20)"] }
}
```

## 4. Upload and index documents

```bash
curl -s -X POST $API/ingest \
  -F "files=@data/sample_docs/nexalingo_product_faq.md" \
  -F "files=@data/sample_docs/research_tracemonkey_jit.pdf" \
  | python -m json.tool
```

```json
{
  "message": "Indexed 2 file(s) in 0.42s",
  "files_ingested": ["nexalingo_product_faq.md", "research_tracemonkey_jit.pdf"],
  "documents": 5,
  "pages": 23,
  "chunks": 157,
  "vector_count": 157
}
```

## 5. List documents

```bash
curl -s $API/documents | python -m json.tool
```

## 6. Conversation history

```bash
curl -s $API/history/demo | python -m json.tool
curl -s -X DELETE $API/history/demo | python -m json.tool
```

## 7. Validation errors

```bash
# question too short -> 422 with a readable message
curl -s -X POST $API/ask -H 'Content-Type: application/json' -d '{"question":"hi"}'
# unsupported upload type -> 400
echo "a,b" > /tmp/notes.csv
curl -s -X POST $API/ingest -F "files=@/tmp/notes.csv"
```
