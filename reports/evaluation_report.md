# Evaluation Report — NexaLingo RAG Document Intelligence

This is the analysis document for the benchmark. The machine-generated detail
(per-question table, raw CSV, machine summary) lives in
[`evaluation/results/`](../evaluation/results/):

| Artifact | Contents |
|---|---|
| [`evaluation/results/metrics_report.md`](../evaluation/results/metrics_report.md) | auto-generated report: headline metrics, category table, latency, failure analysis, per-question detail |
| [`evaluation/results/summary.json`](../evaluation/results/summary.json) | machine-readable summary of the run |
| [`evaluation/results/per_question.csv`](../evaluation/results/per_question.csv) | one row per question (scores, ranks, latency, diagnosis) |
| [`evaluation/results/per_question_chunk700.csv`](../evaluation/results/per_question_chunk700.csv) | the chunk-size tuning run |
| [`reports/screenshots/evaluation_metrics_by_category.png`](screenshots/evaluation_metrics_by_category.png) | the chart reproduced below |

---

## 1. What was measured

* **Dataset:** `evaluation/qa_dataset.json` — **35 questions** over the five demo
  documents: 10 factual, 6 numeric, 5 multi-hop, 5 yes/no, 4 comparison,
  5 deliberately **unanswerable** (refusal behaviour).
* **Pipeline under test:** the production code path — `RagChain.ask()` — not a
  re-implementation. Same chunking, embeddings, FAISS search, guardrail, prompt
  assembly, LLM resolution and history store the API and UI use.
* **Retrieval configuration:** `top_k = 5`, cosine similarity threshold `0.30`,
  chunk size `1000` / overlap `200`.

| Metric | Definition |
|---|---|
| **Hit-rate@5** | share of answerable questions where at least one of the top-5 retrieved chunks comes from the expected document *and* contains a gold anchor phrase |
| **MRR** | mean of `1 / rank` of the first relevant chunk |
| **Answer correctness** | answer contains ≥ 50 % of the expected keywords **and** the expected yes/no stance **and** is not a refusal |
| **Refusal accuracy** | unanswerable questions answered with the canonical refusal sentence |
| **False-refusal rate** | answerable questions the system wrongly refused |
| **Latency** | retrieval, generation and end-to-end times per question |

---

## 2. Headline results

Committed configuration — chunk `1000 / 200`, `k = 5`, threshold `0.30`:

| Metric | Result | Target | Status |
|---|---|---|---|
| Hit-rate@5 | **100.0 %** | ≥ 85 % | ✅ |
| MRR | **0.873** | ≥ 0.65 | ✅ |
| Answer correctness | **100.0 %** | ≥ 80 % | ✅ |
| Refusal accuracy | **100.0 %** | ≥ 90 % | ✅ |
| False-refusal rate | **0.0 %** (0 / 30) | ≤ 10 % | ✅ |
| Latency p50 / p95 (end-to-end) | **7.0 ms / 7.8 ms** | — | — |

Retrieval latency is the dominant cost (p50 6.9 ms of the 7.0 ms total); generation is 0.0–0.1 ms in
this run because answers are produced extractively. With Gemini in the loop the
end-to-end latency is dominated by the API call (typically 0.8–2.5 s for
`gemini-2.0-flash`), and retrieval becomes a rounding error — which is exactly
what you want from the retrieval layer.

### Results by question category

| Category | Questions | Hit-rate@5 | Answer correctness | Refusal accuracy | Avg top score |
|---|---|---|---|---|---|
| factual | 10 | 100.0 % | 100.0 % | — | 0.754 |
| numeric | 6 | 100.0 % | 100.0 % | — | 0.693 |
| multi-hop | 5 | 100.0 % | 100.0 % | — | 0.763 |
| yes/no | 5 | 100.0 % | 100.0 % | — | 0.842 |
| comparison | 4 | 100.0 % | 100.0 % | — | 0.736 |
| **unanswerable** | 5 | n/a | n/a | **100.0 %** | 0.508 |

Numeric and comparison questions have the *lowest* average top-1 similarity
(≈ 0.69–0.74) even though they are answered correctly — short questions about
figures carry little lexical signal, so the score alone would be a poor
relevance proxy. That is why the grounding guardrail in extractive mode does not
rely on the score alone (see §4).

---

## 3. What the failures look like (and why the defaults are what they are)

### 3.1 Chunk-size tuning — `1000 / 200` vs `700 / 140`

Both configurations were benchmarked on the same 35 questions
(`python evaluation/evaluate.py --compare-chunks 700`):

| Configuration | Hit-rate@5 | MRR | Correctness | Refusal accuracy | p95 latency |
|---|---|---|---|---|---|
| **1000 / 200 (default)** | **100.0 %** | **0.873** | **100.0 %** | 100.0 % | ≈7 ms |
| 700 / 140 | 96.7 % | 0.753 | 90.0 % | 100.0 % | ≈7 ms |

Smaller chunks produce 221 vectors instead of 157 (finer granularity, more
precise matching of single sentences) but they **split multi-sentence facts**.
The three failures at 700 are instructive:

| Question | Failure at chunk 700 | Root cause |
|---|---|---|
| *What is the minimum password length required by the security policy?* | false refusal (top score 0.52, coverage 0.40) | the "fourteen characters" sentence was split away from the words *security* and *minimum*, so IDF-weighted coverage fell under the guardrail |
| *What was NexaLingo's revenue in FY2025?* | answer lacked the figure | the sentence containing *INR 42.6 crore* was cut from its heading, leaving a fragment that no longer matched the anchor phrase cleanly |
| *How many employees did NexaLingo have at the end of FY2025?* | gold chunk outside top-5 | the *214 employees* sentence was fragmented across two chunks, so neither scored high enough |

Larger chunks keep a fact and its context together; that is worth more here than
finer granularity. **Default retained: `chunk_size=1000, chunk_overlap=200`.**

### 3.2 Retrieval-depth sensitivity

Same pipeline at `k = 3` (`python evaluation/evaluate.py --k 3`):

| k | Hit-rate@k | MRR | Correctness | Refusal accuracy |
|---|---|---|---|---|
| 5 (default) | 100.0 % | 0.873 | 100.0 % | 100.0 % |
| 3 | 96.7 % | 0.867 | 100.0 % | 100.0 % |

Dropping to `k = 3` loses exactly one multi-hop question (the two halves of the
answer sit at ranks 4–5). `k = 5` is the smallest depth that keeps everything
answerable, and it is the documented product default.

---

## 4. The grounding guardrail (and how it was calibrated)

The interesting engineering problem in a "zero hallucination" product is not
retrieval — it is **knowing when retrieval failed**. With a language model in the
loop, the model can read the passages and refuse. In *extractive* mode there is
no model to make that judgement, so the pipeline must decide by itself.

Similarity alone does not work. The unanswerable questions in the benchmark
score as high as 0.87 — *"What is the personal mobile number of the Chief
Executive Officer?"* matches the annual report's boilerplate about the CEO very
well, and is completely unanswerable. A pure score cut-off either refuses real
questions or answers fake ones.

The guardrail therefore combines three cheap signals (`src/retriever.py`):

1. **Similarity threshold** (`0.30`) — removes obviously irrelevant chunks.
2. **IDF-weighted coverage** — the share of the question's content words that
   appear in the retrieved context, each word weighted by how rare it is in the
   corpus (`log((N+1)/(df+1)) + 1`). Missing a rare word (*FIFA*, *contractor*,
   *ticker*) costs far more than missing a common one (*days*, *officer*).
3. **Out-of-vocabulary veto** — if a content word of the question never appears
   *anywhere* in the indexed corpus, the corpus cannot answer it verbatim.
   Graded: zero unknown words → coverage must reach `0.40`; exactly one unknown
   word (typical paraphrase, e.g. *"uploaded"*) → coverage must reach `0.65`;
   two or more unknown words → refuse.

Measured separation on the benchmark:

| Question set | IDF-weighted coverage | Unknown words | Outcome |
|---|---|---|---|
| 30 answerable questions | 0.41 – 1.00 | 0 – 1 | answered |
| 5 unanswerable questions | 0.00 – 0.53 | 1 – 4 | refused |

The weakest answerable case (`fact-08`, coverage 0.41, no unknown words) and the
strongest unanswerable case (`unans-05`, coverage 0.53, one unknown word) sit
close together — this is a **calibrated heuristic, not a classifier**. It is
documented as such, and it is only used when no LLM is available. With Gemini or
Ollama in the loop, only the similarity threshold gates the prompt; the model
makes the final refusal decision, which is the more robust design.

> **Calibration caveat (read this before quoting the 100 %).** The two guardrail
> constants (`0.40`, `0.65`) were chosen by looking at the distribution on this
> benchmark. That is standard practice for threshold tuning, but it means the
> refusal numbers are *in-sample*. Treat 100 % refusal accuracy as "the
> mechanism works and is understood", not as a generalisation claim. The next
> step is a held-out refusal set from a different corpus (`reports/` future work).

---

## 5. Threats to validity (honest limitations)

1. **Answers were generated extractively in this environment.** No
   `GEMINI_API_KEY` and no Ollama server were reachable in the benchmark sandbox,
   so `provider = extractive`: the answer *is* the retrieved passages, clearly
   labelled. Keyword correctness therefore measures **retrieval groundedness
   end-to-end**, not the generation quality of a model. The identical harness
   scores generated answers when a provider is configured (`--provider` is read
   from `LLM_PROVIDER`); the retrieval metrics are provider-independent.
2. **Embeddings came from the offline fallback.** The sandbox could not reach
   `huggingface.co`, so `sentence-transformers/all-MiniLM-L6-v2` could not be
   downloaded and the pipeline transparently used the bundled
   TF-IDF → SVD embedder (`offline-tfidf-svd`, 156-dim). Retrieval quality with
   MiniLM is typically *higher* on paraphrased questions (the offline embedder is
   lexical, so it is strongest on the keyword-rich questions this corpus
   contains). The index metadata records which embedder built it, and `/health`
   reports it — no result is ever silently attributed to the wrong model.
3. **The corpus is small (157 chunks) and partly synthetic.** It is deliberately
   self-contained so the benchmark reproduces offline in under a second. Hits at
   157 chunks are easier than hits at 157 000; the guardrail thresholds in
   particular would need re-tuning on a larger corpus.
4. **Five unanswerable questions is a small sample.** One misclassification moves
   refusal accuracy by 20 percentage points.

---

## 6. Reproducing

```bash
# 1. ingest the demo corpus (157 chunks, ~3 s)
python src/ingest.py --docs data/sample_docs

# 2. run the benchmark (~8 s)
python evaluation/evaluate.py --k 5 --threshold 0.3

# 3. chunk-size tuning experiment
python evaluation/evaluate.py --compare-chunks 700

# 4. retrieval-depth sensitivity
python evaluation/evaluate.py --k 3 --out-dir /tmp/eval_k3
```

Every number in this document comes from those four commands; the artefacts they
write are committed under `evaluation/results/`.

---

## 7. What I would do next

* **Reranking** — add a cross-encoder (`bge-reranker-base`) over the top-20
  candidates. Expected: MRR up on multi-hop questions, where the second half of
  an answer currently lands at rank 4–5.
* **A held-out refusal set** — 30–50 unanswerable questions from a different
  domain, to replace the in-sample guardrail calibration with a real
  precision/recall curve.
* **LLM-as-judge scoring** — grade answer correctness semantically (faithfulness
  and answer-relevance, RAGAS-style) instead of keyword overlap, so generation
  quality is measurable independently of retrieval.
* **Per-embedder benchmark** — run the same 35 questions with MiniLM and with the
  offline embedder and publish the delta; the harness already records the
  backend in `summary.json`.
