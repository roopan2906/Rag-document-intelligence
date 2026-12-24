#!/usr/bin/env python3
"""
Generate ``notebooks/rag_walkthrough.ipynb``.

The notebook is generated from source (rather than hand-edited JSON) so it stays
in sync with the library and can be rebuilt at any time:

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/rag_walkthrough.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "notebooks" / "rag_walkthrough.ipynb"


def build() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    cells: list = []
    md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))  # noqa: E731
    code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))  # noqa: E731

    md(
        """
# RAG Document Intelligence — end-to-end walkthrough

This notebook walks the whole pipeline on the demo corpus, one layer at a time:

| Step | What you see |
|---|---|
| 1 | Install/setup and index construction |
| 2 | Text extraction and chunking (with metadata and statistics) |
| 3 | Embeddings + FAISS search for three different queries |
| 4 | The actual retrieved passages and their similarity scores |
| 5 | Grounded answers with inline citations, side by side |
| 6 | Refusal behaviour on a question the documents cannot answer |
| 7 | A five-question mini benchmark (hit-rate, correctness, latency) |

Everything runs on CPU in a few seconds. No API key is required: when
`GEMINI_API_KEY` is absent and no Ollama server is reachable, the platform falls
back to **extractive mode** and returns the highest-ranked passages, verbatim and
labelled — which is exactly what this notebook demonstrates.
"""
    )

    md(
        """
## 1. Setup

In a fresh environment run the cell below once (it is skipped by default so the
notebook stays fast when dependencies are already installed):

```bash
pip install -r ../requirements.txt
```
"""
    )
    code(
        """
import sys, pathlib
PROJECT_ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# %pip install -r {PROJECT_ROOT}/requirements.txt   # uncomment in a fresh environment
print("project root:", PROJECT_ROOT)

import logging
logging.getLogger().setLevel(logging.WARNING)   # keep notebook output readable

from src.config import get_settings
from src.ingest import ingest
from src.rag_chain import RagChain

settings = get_settings()
print("chunk size / overlap:", settings.chunk_size, "/", settings.chunk_overlap)
print("top-k / threshold   :", settings.top_k, "/", settings.score_threshold)
print("vector store        :", settings.vector_store_dir)
"""
    )

    md(
        """
## 2. Build the index

`src/ingest.py` loads every supported file, cleans it (whitespace normalisation,
header/footer scrubbing, hyphenation repair), splits it into overlapping chunks
that never cross a page boundary, embeds the chunks and persists a FAISS
`IndexFlatIP`.

The run below rebuilds from scratch so the output is reproducible; delete the
`rebuild=True` argument to reuse the committed index instead.
"""
    )
    code(
        """
index, stats = ingest(rebuild=True)
for key, value in stats.as_dict().items():
    print(f"{key:<18} {value}")
"""
    )

    md(
        """
### What is inside the index?

Every chunk keeps full provenance — document, page, chunk index, character count
— which is what makes `[filename, page N]` citations possible later.
"""
    )
    code(
        """
import pandas as pd

chunks_df = pd.DataFrame(
    [
        {
            "source": c["metadata"]["source"],
            "page": c["metadata"]["page"],
            "chunk": c["metadata"]["chunk_index"],
            "chars": c["metadata"]["char_count"],
            "preview": " ".join(c["text"].split())[:70] + "…",
        }
        for c in index.chunks
    ]
)
print(f"{len(chunks_df)} chunks from {chunks_df.source.nunique()} documents")
chunks_df.groupby("source").agg(chunks=("chunk", "count"), chars=("chars", "sum"))
"""
    )

    code(
        """
ax = chunks_df.groupby("source")["chars"].sum().sort_values().plot(
    kind="barh", figsize=(8, 3), color="#2563a8", title="Characters indexed per document"
)
ax.set_xlabel("characters");
"""
    )

    md(
        """
## 3. Retrieval

Three deliberately different queries:

1. a policy lookup (*referral bonus*),
2. a numeric question from the annual report (*FY2025 revenue*),
3. a research-paper question (*what problem does the JIT compiler solve*).

Watch the similarity scores: the rank order matters more than the absolute value.
"""
    )
    code(
        """
queries = [
    "What is the employee referral bonus?",
    "What was the revenue in FY2025?",
    "How does the trace-based JIT compiler improve performance?",
]

for query in queries:
    print("=" * 78)
    print("QUERY:", query)
    for rank, hit in enumerate(index.search_unfiltered(query, k=5), start=1):
        print(f"  {rank}. score={hit.score:.3f}  {hit.source} (page {hit.page})")
"""
    )

    md(
        """
## 4. The retrieved passages

Below are the actual chunks that would be pasted into the prompt, with the
citation string each one maps to.
"""
    )
    code(
        """
for hit in index.search_unfiltered(queries[0], k=3):
    print(hit.citation(), f"similarity={hit.score:.3f}")
    print(" ", " ".join(hit.text.split())[:420], "…\\n")
"""
    )

    md(
        """
## 5. Grounded answers with citations

`RagChain.ask()` runs the full pipeline: retrieve → drop chunks under the
similarity threshold → fit the context into the token budget → build the prompt →
generate → parse citations out of the answer → persist the turn.

The `mode` column tells you which provider produced the answer. In this notebook
it will be `extractive` (no LLM configured); with a Gemini key or Ollama running
the identical call returns generated prose instead.
"""
    )
    code(
        """
chain = RagChain(settings=settings)

rows = []
for query in queries[:2]:
    result = chain.ask(query, session_id="notebook-demo", use_history=False)
    rows.append(
        {
            "question": query,
            "mode": result["mode"],
            "refused": result["refused"],
            "latency_ms": result["latency_ms"],
            "citations": ", ".join(c["citation"] for c in result["cited_sources"]) or "—",
            "answer": result["answer"][:260].replace("\\n", " "),
        }
    )
pd.set_option("display.max_colwidth", 120)
pd.DataFrame(rows)
"""
    )

    md(
        """
## 6. Refusal: the behaviour that makes the product trustworthy

The guardrail refuses instead of guessing. The refusal is decided *before* any
model call when similarity and lexical grounding both fail, so it also works in
extractive mode.
"""
    )
    code(
        """
for question in ["What is the capital city of France?", "Who won the 2018 FIFA World Cup final?"]:
    result = chain.ask(question, session_id="notebook-refusal", use_history=False)
    print("Q:", question)
    print("   refused:", result["refused"], "| grounded:", result["grounded"])
    print("   top score:", round(result["retrieval"]["top_score"], 3),
          "| IDF coverage:", result["retrieval"]["weighted_coverage"],
          "| unknown words:", result["retrieval"]["oov_terms"])
    print("   A:", result["answer"][:120].replace("\\n", " "), "\\n")
"""
    )

    md(
        """
## 7. Mini benchmark

Five questions from `evaluation/qa_dataset.json`, scored the same way as the full
harness: was the gold chunk retrieved in the top 5, and does the answer contain
the expected keywords? The committed full run (35 questions) lives in
`evaluation/results/metrics_report.md`.
"""
    )
    code(
        """
import json, re

dataset = json.loads((PROJECT_ROOT / "evaluation" / "qa_dataset.json").read_text())
sample = [item for item in dataset["items"] if item["answerable"]][:4] + \
         [item for item in dataset["items"] if not item["answerable"]][:1]

def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9,%. ]", " ", text.lower()).split())

rows = []
for item in sample:
    result = chain.ask(item["question"], session_id="notebook-eval", use_history=False)
    keywords = item.get("expected_keywords") or []
    matched = [k for k in keywords if norm(k) in norm(result["answer"])]
    gold_rank = None
    for rank, hit in enumerate(index.search_unfiltered(item["question"], k=5), start=1):
        if hit.source == item.get("expected_source") and any(
            norm(a) in norm(hit.text) for a in (item.get("anchor_phrases") or [])
        ):
            gold_rank = rank
            break
    rows.append(
        {
            "id": item["id"],
            "category": item["category"],
            "answerable": item["answerable"],
            "hit@5": gold_rank is not None,
            "gold_rank": gold_rank,
            "keywords": f"{len(matched)}/{len(keywords)}" if keywords else "—",
            "refused": result["refused"],
            "latency_ms": round(result["latency_ms"], 1),
        }
    )

bench = pd.DataFrame(rows)
answerable = bench[bench.answerable]
print(f"hit-rate@5        : {answerable['hit@5'].mean():.2f}")
print(f"refusal accuracy  : {bench[~bench.answerable]['refused'].mean():.2f}")
bench
"""
    )

    md(
        """
## Where to go next

* Full benchmark and failure analysis → `evaluation/results/metrics_report.md`
* Architecture, API reference and deployment → `README.md`
* Serve the app locally:
  ```bash
  uvicorn api.main:app --port 8000          # backend
  streamlit run app/streamlit_app.py        # UI at http://localhost:8501
  ```
* Add a real LLM: put `GEMINI_API_KEY=...` in `.env` and re-run this notebook —
  the same cells will return generated, cited prose instead of raw excerpts.
"""
    )

    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "title": "RAG Document Intelligence — walkthrough",
    }
    return notebook


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    notebook = build()
    nbf.write(notebook, str(OUTPUT))
    nbf.validate(notebook)
    print(f"wrote {OUTPUT.relative_to(PROJECT_ROOT)} ({len(notebook['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
