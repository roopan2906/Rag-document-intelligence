# RAG Evaluation Report

_Generated 2026-12-24 09:21 UTC_

**Dataset:** NexaLingo demo corpus — RAG benchmark  
**Questions:** 35 (30 answerable, 5 unanswerable)  
**Retrieval:** top-k = 5, similarity threshold = 0.3  
**Chunking:** size 1000 / overlap 200 (committed index)  
**Corpus:** 5 documents, 157 chunks  
**Embeddings:** `offline-tfidf-svd`  
**Vector store:** `faiss`  
**LLM provider:** `extractive` (model `extractive-top-k`)  
**History backend:** `memory`

## Headline metrics

| Metric | Result | Target | Status |
|---|---|---|---|
| Hit-rate@5 | **100.0%** | ≥ 85.0% | ✅ pass |
| MRR | **0.873** | ≥ 0.650 | ✅ pass |
| Answer correctness | **100.0%** | ≥ 80.0% | ✅ pass |
| Refusal accuracy | **100.0%** | ≥ 90.0% | ✅ pass |
| False-refusal rate | 0.0% | ≤ 10.0% | ✅ pass |

## Metrics by question category

| Category | Questions | Hit-rate@k | Answer correctness | Refusal accuracy | Avg top score |
|---|---|---|---|---|---|
| factual | 10 | 100.0% | 100.0% | — | 0.754 |
| numeric | 6 | 100.0% | 100.0% | — | 0.693 |
| multi-hop | 5 | 100.0% | 100.0% | — | 0.723 |
| yes/no | 5 | 100.0% | 100.0% | — | 0.853 |
| comparison | 4 | 100.0% | 100.0% | — | 0.737 |
| unanswerable | 5 | 0.0% | 0.0% | 100.0% | 0.000 |

## Latency

| Stage | p50 | p95 | Mean |
|---|---|---|---|
| Retrieval | 6.3 ms | 7.5 ms | 6.6 ms |
| Generation | 0.0 ms | 0.1 ms | 0.0 ms |
| **End-to-end** | **6.3 ms** | **7.6 ms** | **6.7 ms** |

## Failure analysis (0 of 35 questions)

No failures: every answerable question retrieved the gold chunk, produced an answer with the expected keywords, and every unanswerable question was refused.

## Chunk-size tuning experiment

| Configuration | Hit-rate@k | MRR | Correctness | Refusal accuracy | p95 latency |
|---|---|---|---|---|---|
| 1000 (baseline, committed index) | 100.0% | 0.873 | 100.0% | 100.0% | 7.6 ms |
| temporary rebuild | 96.7% | 0.753 | 90.0% | 100.0% | 8.2 ms |

Smaller chunks sharpen the embedding's focus (one idea per vector) but fragment multi-sentence facts; larger chunks keep context together but dilute similarity. The comparison above is what drove the default of 1000/200.

## Per-question detail

| ID | Category | Refused | Rank | Top score | Coverage | Correct | Latency |
|---|---|---|---|---|---|---|---|
| `fact-01` | factual | no | 1 | 0.933 | 1.00 | ✅ | 18 ms |
| `fact-02` | factual | no | 1 | 0.744 | 1.00 | ✅ | 7 ms |
| `fact-03` | factual | no | 1 | 0.947 | 0.75 | ✅ | 6 ms |
| `fact-04` | factual | no | 2 | 0.718 | 1.00 | ✅ | 7 ms |
| `fact-05` | factual | no | 1 | 0.865 | 1.00 | ✅ | 7 ms |
| `fact-06` | factual | no | 1 | 0.521 | 1.00 | ✅ | 7 ms |
| `fact-07` | factual | no | 2 | 0.669 | 1.00 | ✅ | 7 ms |
| `fact-08` | factual | no | 1 | 0.517 | 0.40 | ✅ | 6 ms |
| `fact-09` | factual | no | 1 | 0.887 | 0.80 | ✅ | 7 ms |
| `fact-10` | factual | no | 2 | 0.737 | 1.00 | ✅ | 8 ms |
| `num-01` | numeric | no | 1 | 0.649 | 1.00 | ✅ | 8 ms |
| `num-02` | numeric | no | 1 | 0.826 | 1.00 | ✅ | 7 ms |
| `num-03` | numeric | no | 5 | 0.490 | 1.00 | ✅ | 7 ms |
| `num-04` | numeric | no | 1 | 0.865 | 1.00 | ✅ | 6 ms |
| `num-05` | numeric | no | 1 | 0.503 | 0.80 | ✅ | 8 ms |
| `num-06` | numeric | no | 1 | 0.827 | 0.80 | ✅ | 6 ms |
| `multi-01` | multi-hop | no | 1 | 0.779 | 1.00 | ✅ | 6 ms |
| `multi-02` | multi-hop | no | 1 | 0.600 | 1.00 | ✅ | 7 ms |
| `multi-03` | multi-hop | no | 2 | 0.764 | 0.71 | ✅ | 6 ms |
| `multi-04` | multi-hop | no | 1 | 0.604 | 0.80 | ✅ | 6 ms |
| `multi-05` | multi-hop | no | 1 | 0.869 | 1.00 | ✅ | 6 ms |
| `yesno-01` | yes/no | no | 1 | 0.826 | 1.00 | ✅ | 6 ms |
| `yesno-02` | yes/no | no | 2 | 0.803 | 0.86 | ✅ | 6 ms |
| `yesno-03` | yes/no | no | 1 | 0.910 | 0.83 | ✅ | 6 ms |
| `yesno-04` | yes/no | no | 1 | 0.790 | 1.00 | ✅ | 6 ms |
| `yesno-05` | yes/no | no | 1 | 0.934 | 0.60 | ✅ | 6 ms |
| `cmp-01` | comparison | no | 1 | 0.813 | 0.80 | ✅ | 7 ms |
| `cmp-02` | comparison | no | 2 | 0.535 | 1.00 | ✅ | 6 ms |
| `cmp-03` | comparison | no | 1 | 0.908 | 0.75 | ✅ | 6 ms |
| `cmp-04` | comparison | no | 1 | 0.694 | 1.00 | ✅ | 6 ms |
| `unans-01` | unanswerable | yes | - | 0.000 | 0.00 | ✅ | 5 ms |
| `unans-02` | unanswerable | yes | - | 0.763 | 0.33 | ✅ | 5 ms |
| `unans-03` | unanswerable | yes | - | 0.587 | 0.20 | ✅ | 5 ms |
| `unans-04` | unanswerable | yes | - | 0.465 | 0.60 | ✅ | 6 ms |
| `unans-05` | unanswerable | yes | - | 0.870 | 0.50 | ✅ | 5 ms |

---

Reproduce with:

```bash
python evaluation/evaluate.py --k 5 --threshold 0.3
```
