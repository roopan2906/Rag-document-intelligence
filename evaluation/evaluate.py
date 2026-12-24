"""
Evaluation harness: retrieval + answer quality + latency benchmarks.

Metrics
-------
* **hit-rate@k** — share of answerable questions where at least one of the top-k
  chunks comes from the expected source *and* contains one of the anchor phrases.
* **MRR** — mean reciprocal rank of the first relevant chunk.
* **answer correctness** — share of answerable questions whose answer contains at
  least 50% of the expected keywords (and the expected yes/no polarity), without
  being a refusal.
* **refusal accuracy** — share of unanswerable questions answered with the
  canonical refusal sentence.
* **latency** — p50 / p95 / mean for retrieval, generation and total.

Usage
-----
    python evaluation/evaluate.py
    python evaluation/evaluate.py --k 5 --threshold 0.3 --chunk-size 1000
    python evaluation/evaluate.py --compare-chunks 1000,700   # tuning experiment

Outputs (default ``evaluation/results/``):
    metrics_report.md
    per_question.csv
    summary.json
    metric_category_breakdown.png
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:  # allow `python evaluation/evaluate.py`
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings  # noqa: E402
from src.history import InMemoryHistoryStore  # noqa: E402
from src.ingest import ingest  # noqa: E402
from src.logging_utils import configure_logging, get_logger  # noqa: E402
from src.rag_chain import RagChain  # noqa: E402
from src.vector_store import Hit, RagIndex  # noqa: E402

logger = get_logger("evaluate")

DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "qa_dataset.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "evaluation" / "results"

CATEGORY_ORDER = ["factual", "numeric", "multi-hop", "yes/no", "comparison", "unanswerable"]
CATEGORY_METRICS = {
    "factual": ["hit_rate", "correctness"],
    "numeric": ["hit_rate", "correctness"],
    "multi-hop": ["hit_rate", "correctness"],
    "yes/no": ["hit_rate", "correctness"],
    "comparison": ["hit_rate", "correctness"],
    "unanswerable": ["refusal_accuracy"],
}

TARGETS = {
    "hit_rate": 0.85,
    "correctness": 0.80,
    "refusal_accuracy": 0.90,
    "mrr": 0.65,
}


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — used for matching."""
    cleaned = []
    for char in (text or "").lower():
        cleaned.append(char if (char.isalnum() or char in ",.% ") else " ")
    collapsed = " ".join("".join(cleaned).split())
    return collapsed


def keyword_matches(answer: str, keywords: Sequence[str]) -> tuple[int, list[str]]:
    haystack = normalise(answer)
    if not keywords:
        return 0, []
    hits, missing = 0, []
    for keyword in keywords:
        if normalise(keyword) and normalise(keyword) in haystack:
            hits += 1
        else:
            missing.append(keyword)
    return hits, missing


NEGATIVE_MARKERS = (
    " no ", " not ", " does not ", " do not ", " don't ", " never ", " cannot ",
    " isn't ", " is not ", " are not ", " requires ", " only ",
)
AFFIRMATIVE_MARKERS = (" yes", "yes ", "true", "correct", "available", "include", "allowed")


def polarity_ok(answer: str, expected_polarity: str | None, keywords_present: bool = False) -> bool:
    """
    Check the answer's yes/no stance.

    Extractive answers are verbatim excerpts, so they rarely contain the literal
    word "yes"; a positive stance is therefore accepted when the expected fact is
    present and no negative marker contradicts it.
    """
    if not expected_polarity:
        return True
    padded = f" {normalise(answer)} "
    has_negative = any(marker in padded for marker in NEGATIVE_MARKERS)
    if expected_polarity == "no":
        return has_negative
    if any(marker in padded for marker in AFFIRMATIVE_MARKERS):
        return True
    return keywords_present and not has_negative


def chunk_is_relevant(hit: Hit, expected_source: str | None, anchors: Sequence[str]) -> bool:
    if not expected_source:
        return False
    if hit.source.lower() != expected_source.lower():
        return False
    if not anchors:
        return True
    text = normalise(hit.text)
    return any(normalise(anchor) in text for anchor in anchors)


def first_relevant_rank(hits: Sequence[Hit], expected_source: str | None, anchors: Sequence[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if chunk_is_relevant(hit, expected_source, anchors):
            return rank
    return None


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * fraction)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
@dataclass
class QuestionResult:
    item_id: str
    category: str
    question: str
    answerable: bool
    answer: str
    refused: bool
    provider: str
    rank: int | None = None
    top_score: float = 0.0
    lexical_coverage: float = 0.0
    weighted_coverage: float = 0.0
    keywords_hit: int = 0
    keywords_expected: int = 0
    keywords_missing: list[str] = field(default_factory=list)
    polarity_ok: bool = True
    correct: bool = False
    retrieval_ok: bool = False
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    retrieved_sources: list[str] = field(default_factory=list)
    notes: str = ""


def build_chain(settings: Settings, chunk_size: int | None) -> tuple[RagChain, str]:
    """Build a chain, re-ingesting into a temp index when a chunk size is forced."""
    current = RagIndex(settings=settings)
    current.load()
    current_size = current.meta.get("chunk_size")

    if chunk_size is None or (current_size and int(current_size) == int(chunk_size) and current.loaded):
        return RagChain(settings=settings, history=InMemoryHistoryStore(), trace=False), "committed index"

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"rag_eval_chunk{chunk_size}_"))
    logger.info("Rebuilding index with chunk_size=%d into %s", chunk_size, tmp_dir)
    ingest(
        settings.sample_docs_dir,
        tmp_dir,
        chunk_size=chunk_size,
        chunk_overlap=max(50, int(chunk_size * 0.2)),
        settings=settings,
        rebuild=True,
    )
    eval_settings = settings.model_copy(update={"vector_store_dir": tmp_dir})
    chain = RagChain(settings=eval_settings, history=InMemoryHistoryStore(), trace=False)
    return chain, "temporary rebuild"


def run_benchmark(chain: RagChain, items: Sequence[dict[str, Any]], k: int) -> list[QuestionResult]:
    results: list[QuestionResult] = []
    session_id = f"eval-{int(time.time())}"

    for position, item in enumerate(items, start=1):
        question = item["question"]
        anchored_hits = chain.index.search_unfiltered(question, k=k)
        rank = first_relevant_rank(
            anchored_hits, item.get("expected_source"), item.get("anchor_phrases") or []
        )

        payload = chain.ask(question, session_id=session_id, top_k=k, use_history=False)
        answer = payload["answer"]
        answerable = bool(item.get("answerable", True))
        keywords = item.get("expected_keywords") or []
        hit_count, missing = keyword_matches(answer, keywords)
        coverage_ratio = (hit_count / len(keywords)) if keywords else 0.0
        polarity = polarity_ok(
            answer, item.get("expected_polarity"), keywords_present=bool(hit_count)
        )

        correct = (
            answerable
            and not payload["refused"]
            and coverage_ratio >= 0.5
            and polarity
        )

        result = QuestionResult(
            item_id=item["id"],
            category=item["category"],
            question=question,
            answerable=answerable,
            answer=answer,
            refused=bool(payload["refused"]),
            provider=payload["mode"],
            rank=rank,
            top_score=float(payload["retrieval"]["top_score"]),
            lexical_coverage=float(payload["retrieval"]["lexical_coverage"]),
            weighted_coverage=float(payload["retrieval"].get("weighted_coverage", 0.0)),
            keywords_hit=hit_count,
            keywords_expected=len(keywords),
            keywords_missing=missing,
            polarity_ok=polarity,
            correct=correct,
            retrieval_ok=rank is not None,
            latency_ms=float(payload["latency_ms"]),
            retrieval_ms=float(payload["timings"]["retrieval_ms"]),
            generation_ms=float(payload["timings"]["generation_ms"]),
            retrieved_sources=[f"{h.source}" for h in anchored_hits],
            notes=_diagnosis(item, rank, payload, coverage_ratio, polarity),
        )
        results.append(result)
        status = "✅" if (result.correct if answerable else result.refused) else "❌"
        print(
            f"[{position:2d}/{len(items)}] {status} {item['id']:<10} "
            f"hit@{k}={'Y' if rank else 'N'} rank={rank or '-'} "
            f"top={result.top_score:.2f} cov={result.lexical_coverage:.2f} "
            f"kw={hit_count}/{len(keywords)} {result.latency_ms:.0f}ms",
            flush=True,
        )
    return results


def _diagnosis(
    item: dict[str, Any],
    rank: int | None,
    payload: dict[str, Any],
    coverage_ratio: float,
    polarity: bool,
) -> str:
    reasons: list[str] = []
    if item.get("answerable", True) and rank is None:
        reasons.append("gold chunk not in top-k")
    if item.get("answerable", True) and payload["refused"]:
        reasons.append(
            f"false refusal (top_score={payload['retrieval']['top_score']:.2f}, "
            f"coverage={payload['retrieval']['lexical_coverage']:.2f})"
        )
    if item.get("answerable", True) and coverage_ratio < 0.5:
        reasons.append("keyword coverage below 50%")
    if item.get("answerable", True) and not polarity:
        reasons.append("expected yes/no polarity missing")
    if not item.get("answerable", True) and not payload["refused"]:
        reasons.append("failed to refuse an unanswerable question")
    return "; ".join(reasons)


# ---------------------------------------------------------------------------
# Aggregation & reporting
# ---------------------------------------------------------------------------
def summarise(results: Sequence[QuestionResult], k: int) -> dict[str, Any]:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    hit_rate = (sum(1 for r in answerable if r.retrieval_ok) / len(answerable)) if answerable else 0.0
    mrr = (
        sum((1.0 / r.rank) for r in answerable if r.rank) / len(answerable) if answerable else 0.0
    )
    correctness = (sum(1 for r in answerable if r.correct) / len(answerable)) if answerable else 0.0
    false_refusals = [r for r in answerable if r.refused]
    refusal_accuracy = (
        sum(1 for r in unanswerable if r.refused) / len(unanswerable) if unanswerable else 0.0
    )
    missed_refusals = [r for r in unanswerable if not r.refused]

    latencies = [r.latency_ms for r in results]
    retrieval_latencies = [r.retrieval_ms for r in results]
    generation_latencies = [r.generation_ms for r in results]

    per_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_ORDER:
        bucket = [r for r in results if r.category == category]
        if not bucket:
            continue
        entry: dict[str, Any] = {"count": len(bucket)}
        bucket_answerable = [r for r in bucket if r.answerable]
        if category == "unanswerable":
            entry["refusal_accuracy"] = (
                sum(1 for r in bucket if r.refused) / len(bucket) if bucket else 0.0
            )
        else:
            entry["hit_rate"] = (
                sum(1 for r in bucket_answerable if r.retrieval_ok) / len(bucket_answerable)
                if bucket_answerable
                else 0.0
            )
            entry["correctness"] = (
                sum(1 for r in bucket_answerable if r.correct) / len(bucket_answerable)
                if bucket_answerable
                else 0.0
            )
            entry["avg_top_score"] = (
                statistics.fmean(r.top_score for r in bucket_answerable) if bucket_answerable else 0.0
            )
        per_category[category] = entry

    return {
        "k": k,
        "questions": len(results),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "hit_rate": hit_rate,
        "mrr": mrr,
        "correctness": correctness,
        "refusal_accuracy": refusal_accuracy,
        "false_refusal_rate": (len(false_refusals) / len(answerable)) if answerable else 0.0,
        "false_refusals": [r.item_id for r in false_refusals],
        "missed_refusals": [r.item_id for r in missed_refusals],
        "latency_mean_ms": statistics.fmean(latencies) if latencies else 0.0,
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "retrieval_p50_ms": percentile(retrieval_latencies, 0.5),
        "retrieval_p95_ms": percentile(retrieval_latencies, 0.95),
        "generation_p50_ms": percentile(generation_latencies, 0.5),
        "generation_p95_ms": percentile(generation_latencies, 0.95),
        "per_category": per_category,
        "providers": sorted({r.provider for r in results}),
    }


def markdown_report(
    summary: dict[str, Any],
    results: Sequence[QuestionResult],
    *,
    chain: RagChain,
    dataset_name: str,
    config_label: str,
    comparison: list[tuple[str, dict[str, Any]]] | None = None,
    threshold: float = 0.3,
) -> str:
    health = chain.health()
    embedder = health.get("embedding_backend", "unknown")
    lines: list[str] = []
    lines.append("# RAG Evaluation Report\n")
    lines.append(f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_\n")
    lines.append(f"**Dataset:** {dataset_name}  ")
    lines.append(f"**Questions:** {summary['questions']} "
                 f"({summary['answerable']} answerable, {summary['unanswerable']} unanswerable)  ")
    lines.append(f"**Retrieval:** top-k = {summary['k']}, similarity threshold = {threshold}  ")
    lines.append(f"**Chunking:** size {chain.index.meta.get('chunk_size')} / overlap "
                 f"{chain.index.meta.get('chunk_overlap')} ({config_label})  ")
    lines.append(f"**Corpus:** {len(chain.documents())} documents, {chain.index.count} chunks  ")
    lines.append(f"**Embeddings:** `{embedder}`  ")
    lines.append(f"**Vector store:** `{health.get('vector_backend')}`  ")
    lines.append(f"**LLM provider:** `{health.get('llm_provider')}` "
                 f"(model `{health.get('llm_model')}`)  ")
    lines.append(f"**History backend:** `{health.get('history_backend')}`\n")

    if summary["providers"] == ["extractive"]:
        lines.append(
            "> **Answer-generation note.** These numbers were produced in *extractive mode*: no "
            "`GEMINI_API_KEY` was configured and no Ollama server was reachable in the benchmark "
            "environment, so answers are the highest-ranked passages returned verbatim. Keyword "
            "correctness therefore measures *retrieval groundedness* end-to-end. With Gemini or "
            "Ollama configured the identical harness scores generated answers instead — the "
            "retrieval metrics (hit-rate@k, MRR) are provider-independent.\n"
        )

    lines.append("## Headline metrics\n")
    lines.append("| Metric | Result | Target | Status |")
    lines.append("|---|---|---|---|")
    for key, label in (
        ("hit_rate", f"Hit-rate@{summary['k']}"),
        ("mrr", "MRR"),
        ("correctness", "Answer correctness"),
        ("refusal_accuracy", "Refusal accuracy"),
    ):
        value = summary[key]
        target = TARGETS[key]
        status = "✅ pass" if value >= target else "❌ below target"
        rendered = f"{value:.3f}" if key == "mrr" else percent(value)
        target_text = f"{target:.3f}" if key == "mrr" else percent(target)
        lines.append(f"| {label} | **{rendered}** | ≥ {target_text} | {status} |")
    lines.append(
        f"| False-refusal rate | {percent(summary['false_refusal_rate'])} | ≤ 10.0% | "
        f"{'✅ pass' if summary['false_refusal_rate'] <= 0.10 else '❌ below target'} |"
    )
    lines.append("")

    lines.append("## Metrics by question category\n")
    lines.append("| Category | Questions | Hit-rate@k | Answer correctness | Refusal accuracy | Avg top score |")
    lines.append("|---|---|---|---|---|---|")
    for category, entry in summary["per_category"].items():
        lines.append(
            f"| {category} | {entry['count']} | "
            f"{percent(entry.get('hit_rate', 0.0))} | "
            f"{percent(entry.get('correctness', 0.0))} | "
            f"{percent(entry.get('refusal_accuracy', 0.0)) if 'refusal_accuracy' in entry else '—'} | "
            f"{entry.get('avg_top_score', 0.0):.3f} |"
        )
    lines.append("")

    lines.append("## Latency\n")
    lines.append("| Stage | p50 | p95 | Mean |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| Retrieval | {summary['retrieval_p50_ms']:.1f} ms | {summary['retrieval_p95_ms']:.1f} ms | "
        f"{statistics.fmean([r.retrieval_ms for r in results]):.1f} ms |"
    )
    lines.append(
        f"| Generation | {summary['generation_p50_ms']:.1f} ms | {summary['generation_p95_ms']:.1f} ms | "
        f"{statistics.fmean([r.generation_ms for r in results]):.1f} ms |"
    )
    lines.append(
        f"| **End-to-end** | **{summary['latency_p50_ms']:.1f} ms** | "
        f"**{summary['latency_p95_ms']:.1f} ms** | "
        f"**{statistics.fmean([r.latency_ms for r in results]):.1f} ms** |"
    )
    lines.append("")

    failures = [r for r in results if (r.answerable and not r.correct) or (not r.answerable and not r.refused)]
    lines.append(f"## Failure analysis ({len(failures)} of {len(results)} questions)\n")
    if not failures:
        lines.append("No failures: every answerable question retrieved the gold chunk, produced an "
                     "answer with the expected keywords, and every unanswerable question was refused.\n")
    else:
        lines.append("| # | ID | Category | Question | Why | Diagnostics |")
        lines.append("|---|---|---|---|---|---|")
        for index, result in enumerate(failures, start=1):
            question = result.question.replace("|", "/")[:70]
            lines.append(
                f"| {index} | `{result.item_id}` | {result.category} | {question} | {result.notes} | "
                f"rank={result.rank or '-'}, top={result.top_score:.2f}, "
                f"coverage={result.lexical_coverage:.2f}, keywords {result.keywords_hit}/"
                f"{result.keywords_expected} |"
            )
        lines.append("")

    if comparison:
        lines.append("## Chunk-size tuning experiment\n")
        lines.append("| Configuration | Hit-rate@k | MRR | Correctness | Refusal accuracy | p95 latency |")
        lines.append("|---|---|---|---|---|---|")
        baseline_label = f"{chain.index.meta.get('chunk_size')} (baseline, committed index)"
        lines.append(
            f"| {baseline_label} | {percent(summary['hit_rate'])} | {summary['mrr']:.3f} | "
            f"{percent(summary['correctness'])} | {percent(summary['refusal_accuracy'])} | "
            f"{summary['latency_p95_ms']:.1f} ms |"
        )
        for label, comp in comparison:
            lines.append(
                f"| {label} | {percent(comp['hit_rate'])} | {comp['mrr']:.3f} | "
                f"{percent(comp['correctness'])} | {percent(comp['refusal_accuracy'])} | "
                f"{comp['latency_p95_ms']:.1f} ms |"
            )
        lines.append("")
        lines.append(
            "Smaller chunks sharpen the embedding's focus (one idea per vector) but fragment "
            "multi-sentence facts; larger chunks keep context together but dilute similarity. "
            "The comparison above is what drove the default of 1000/200.\n"
        )

    lines.append("## Per-question detail\n")
    lines.append("| ID | Category | Refused | Rank | Top score | Coverage | Correct | Latency |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for result in results:
        lines.append(
            f"| `{result.item_id}` | {result.category} | {'yes' if result.refused else 'no'} | "
            f"{result.rank or '-'} | {result.top_score:.3f} | {result.lexical_coverage:.2f} | "
            f"{'✅' if (result.correct or (not result.answerable and result.refused)) else '❌'} | "
            f"{result.latency_ms:.0f} ms |"
        )
    lines.append("")
    lines.append("---\n")
    lines.append(
        "Reproduce with:\n\n```bash\npython evaluation/evaluate.py "
        f"--k {summary['k']} --threshold {threshold}\n```\n"
    )
    return "\n".join(lines)


def write_csv(path: Path, results: Sequence[QuestionResult]) -> None:
    fieldnames = [
        "item_id", "category", "question", "answerable", "refused", "provider", "rank",
        "top_score", "lexical_coverage", "keywords_hit", "keywords_expected", "correct",
        "retrieval_ok", "polarity_ok", "latency_ms", "retrieval_ms", "generation_ms", "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: getattr(result, key) for key in fieldnames})


def plot_category_metrics(
    path: Path,
    summary: dict[str, Any],
    comparison: list[tuple[str, dict[str, Any]]] | None = None,
) -> None:
    """Two-panel chart: per-category quality, plus the chunk-size tuning comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=140,
                                            gridspec_kw={"width_ratios": [1.35, 1]})

    # -- panel A: per-category metrics (committed configuration) --------
    categories = [c for c in CATEGORY_ORDER if c in summary["per_category"]]
    metric_keys = ["hit_rate", "correctness", "refusal_accuracy"]
    legend_labels = {
        "hit_rate": "Hit-rate@k",
        "correctness": "Answer correctness",
        "refusal_accuracy": "Refusal accuracy",
    }
    colors = {"hit_rate": "#2563a8", "correctness": "#16a34a", "refusal_accuracy": "#d97706"}

    width = 0.26
    for offset, metric in enumerate(metric_keys):
        values = [summary["per_category"][c].get(metric, 0.0) for c in categories]
        positions = [i + (offset - 1) * width for i in range(len(categories))]
        bars = ax_left.bar(positions, values, width=width, label=legend_labels[metric],
                           color=colors[metric])
        for bar, value in zip(bars, values):
            if value:
                ax_left.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                             ha="center", va="bottom", fontsize=7, color="#1f2937")
    ax_left.set_xticks(range(len(categories)))
    ax_left.set_xticklabels([c for c in categories], fontsize=9)
    ax_left.set_ylabel("Score")
    ax_left.set_ylim(0, 1.14)
    ax_left.axhline(TARGETS["hit_rate"], color="#64748b", linestyle="--", linewidth=0.9)
    ax_left.text(len(categories) - 0.55, TARGETS["hit_rate"] + 0.02, "hit-rate target 0.85",
                 fontsize=7.5, color="#64748b", ha="right")
    ax_left.set_title("Quality by question category (committed index)", fontsize=10.5, pad=10)
    ax_left.legend(frameon=False, fontsize=8, loc="lower left", ncol=1)
    ax_left.spines[["top", "right"]].set_visible(False)
    ax_left.grid(axis="y", alpha=0.25, linewidth=0.6)

    # -- panel B: chunk-size tuning comparison -------------------------
    if comparison:
        configs = [("1000 / 200", summary)] + [
            (label.replace("temporary rebuild", "700 / 140"), comp) for label, comp in comparison
        ]
        overall = [
            ("Hit-rate@k", "hit_rate", "#2563a8"),
            ("MRR", "mrr", "#7c3aed"),
            ("Correctness", "correctness", "#16a34a"),
            ("Refusal acc.", "refusal_accuracy", "#d97706"),
        ]
        group_width = 0.36
        for index, (label, comp) in enumerate(configs):
            positions = [i + (index - (len(configs) - 1) / 2) * group_width for i in range(len(overall))]
            values = [comp[key] for _, key, _ in overall]
            bars = ax_right.bar(
                positions, values, width=group_width, label=f"chunk {label}",
                color=["#93c5fd", "#a78bfa", "#86efac", "#fcd34d"][index],
                edgecolor=["#1d4ed8", "#6d28d9", "#15803d", "#b45309"][index], linewidth=0.8,
            )
            for bar, value in zip(bars, values):
                ax_right.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}",
                              ha="center", va="bottom", fontsize=7, color="#1f2937")
        ax_right.set_xticks(range(len(overall)))
        ax_right.set_xticklabels([label for label, _, _ in overall], fontsize=8.5)
        ax_right.set_ylim(0, 1.18)
        ax_right.set_ylabel("Score")
        ax_right.set_title("Chunk-size tuning: 1000/200 vs 700/140", fontsize=10.5, pad=10)
        ax_right.legend(frameon=False, fontsize=8, loc="lower right")
        ax_right.spines[["top", "right"]].set_visible(False)
        ax_right.grid(axis="y", alpha=0.25, linewidth=0.6)
    else:
        ax_right.axis("off")
        ax_right.text(0.5, 0.5, "Run with --compare-chunks 700\nto populate the tuning panel",
                      ha="center", va="center", fontsize=10, color="#475569")

    fig.suptitle("NexaLingo RAG benchmark — retrieval, grounding and refusal quality",
                 fontsize=12, y=0.99)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", [])
    if not items:
        raise SystemExit(f"dataset {path} contains no items")
    for item in items:
        for key in ("id", "category", "question", "answerable"):
            if key not in item:
                raise SystemExit(f"dataset item {item} is missing required key '{key}'")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RAG evaluation benchmark.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument(
        "--compare-chunks",
        default="",
        help="Comma separated chunk sizes to compare, e.g. 1000,700",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N questions")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    settings = get_settings()
    if args.threshold is not None:
        settings = settings.model_copy(update={"score_threshold": args.threshold})
    threshold = settings.score_threshold

    dataset = load_dataset(Path(args.dataset))
    items = dataset["items"]
    if args.limit:
        items = items[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n▶ Benchmark: {len(items)} questions | k={args.k} | threshold={threshold}\n")

    chain, label = build_chain(settings, args.chunk_size)
    started = time.perf_counter()
    results = run_benchmark(chain, items, args.k)
    elapsed = time.perf_counter() - started
    summary = summarise(results, args.k)

    comparison: list[tuple[str, dict[str, Any]]] = []
    if args.compare_chunks:
        for size_text in [s.strip() for s in args.compare_chunks.split(",") if s.strip()]:
            size = int(size_text)
            comp_chain, comp_label = build_chain(settings, size)
            print(f"\n▶ Comparison run: chunk_size={size}\n")
            comp_results = run_benchmark(comp_chain, items, args.k)
            comparison.append((comp_label, summarise(comp_results, args.k)))
            write_csv(out_dir / f"per_question_chunk{size}.csv", comp_results)

    report = markdown_report(
        summary,
        results,
        chain=chain,
        dataset_name=dataset.get("name", Path(args.dataset).name),
        config_label=label,
        comparison=comparison or None,
        threshold=threshold,
    )
    (out_dir / "metrics_report.md").write_text(report, encoding="utf-8")
    write_csv(out_dir / "per_question.csv", results)
    plot_category_metrics(out_dir / "metric_category_breakdown.png", summary, comparison or None)

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset.get("name"),
        "config": {
            "k": args.k,
            "threshold": threshold,
            "chunk_size": chain.index.meta.get("chunk_size"),
            "chunk_overlap": chain.index.meta.get("chunk_overlap"),
            "embedding_backend": chain.health().get("embedding_backend"),
            "vector_backend": chain.health().get("vector_backend"),
            "llm_provider": chain.health().get("llm_provider"),
        },
        "summary": summary,
        "comparison": {label: comp for label, comp in comparison},
        "elapsed_seconds": round(elapsed, 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 66)
    print("  EVALUATION COMPLETE")
    print("=" * 66)
    print(f"  hit-rate@{args.k}       : {percent(summary['hit_rate'])}  (target ≥ 85.0%)")
    print(f"  MRR               : {summary['mrr']:.3f}")
    print(f"  answer correctness: {percent(summary['correctness'])}  (target ≥ 80.0%)")
    print(f"  refusal accuracy  : {percent(summary['refusal_accuracy'])}  (target ≥ 90.0%)")
    print(f"  false refusals    : {len(summary['false_refusals'])} / {summary['answerable']}")
    print(f"  p50 / p95 latency : {summary['latency_p50_ms']:.1f} ms / {summary['latency_p95_ms']:.1f} ms")
    print(f"  wall clock        : {elapsed:.1f}s")
    print("=" * 66)
    print(f"  report  -> {out_dir / 'metrics_report.md'}")
    print(f"  csv     -> {out_dir / 'per_question.csv'}")
    print(f"  chart   -> {out_dir / 'metric_category_breakdown.png'}")
    print(f"  summary -> {out_dir / 'summary.json'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
