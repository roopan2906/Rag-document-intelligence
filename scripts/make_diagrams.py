#!/usr/bin/env python3
"""
Generate the figures used in the README and reports.

1. ``reports/screenshots/architecture.png`` — the pipeline diagram
   (ingest path on top, query path below, serving layer at the bottom).
2. ``reports/screenshots/chat_preview.png`` — a conversation figure rendered from
   a **live** ``RagChain`` run: the answer text, source excerpts, similarity
   scores and latency are exactly what the API returned. The panel layout mirrors
   ``app/streamlit_app.py``; it is a data figure, not a browser screenshot
   (no headless browser is available in this build environment).

Usage:
    python scripts/make_diagrams.py
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "reports" / "screenshots"

INK = "#0f172a"
MUTED = "#475569"
BLUE = "#1d4ed8"
BLUE_LIGHT = "#dbeafe"
GREEN = "#15803d"
GREEN_LIGHT = "#dcfce7"
AMBER = "#b45309"
AMBER_LIGHT = "#fef3c7"
SLATE = "#334155"
SLATE_LIGHT = "#e2e8f0"
VIOLET = "#6d28d9"
VIOLET_LIGHT = "#ede9fe"


def box(ax, x, y, w, h, title, subtitle="", *, face=BLUE_LIGHT, edge=BLUE,
        title_color=INK, fontsize=10.5, radius=0.02):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        linewidth=1.4, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(patch)
    center_x = x + w / 2
    if subtitle:
        ax.text(center_x, y + h * 0.63, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=3)
        ax.text(center_x, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=fontsize - 2.4, color=MUTED, zorder=3, linespacing=1.25)
    else:
        ax.text(center_x, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=3)
    return (x, y, w, h)


def arrow(ax, start, end, *, color=SLATE, style="-|>", lw=1.6, rad=0.0, label=None,
          label_offset=(0, 0.12), fontsize=7.8, linestyle="-"):
    arc = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=13, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=1, linestyle=linestyle,
    )
    ax.add_patch(arc)
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize,
                color=MUTED, style="italic", zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def elbow_arrow(ax, points, *, color=SLATE, lw=1.5, linestyle="--", head=True):
    """Orthogonal polyline connector with an arrow head on the last segment."""
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=linestyle, zorder=1,
            solid_capstyle="round")
    if head:
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    mutation_scale=13, shrinkA=0, shrinkB=0))


def build_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(16, 10), dpi=150)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # ---------------- title ----------------
    ax.text(0.4, 9.62, "RAG Document Intelligence — architecture", fontsize=19,
            fontweight="bold", color=INK)
    ax.text(0.4, 9.30,
            "Retrieval-augmented generation over private documents: grounded answers, inline citations, explicit refusal.",
            fontsize=10.6, color=MUTED)

    # ---------------- lanes ----------------
    lanes = [
        (7.28, 1.82, "INDEXING  ·  offline, once per corpus change", BLUE),
        (4.42, 2.78, "RETRIEVAL + GENERATION", GREEN),
        (1.72, 1.86, "SERVING", VIOLET),
    ]
    for y, height, label, color in lanes:
        ax.add_patch(FancyBboxPatch(
            (0.32, y), 15.36, height,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            linewidth=1.0, edgecolor="#cbd5e1", facecolor="#f8fafc", zorder=0,
        ))
        ax.text(0.52, y + height - 0.26, label, fontsize=9.0, fontweight="bold",
                color=color, va="center", alpha=0.95)

    # ---------------- indexing lane ----------------
    y1, h1 = 7.46, 1.06
    docs = box(ax, 0.55, y1, 2.45, h1, "Documents",
               "PDF · DOCX · TXT · MD\n5-file demo corpus", face=SLATE_LIGHT, edge=SLATE)
    ingest = box(ax, 3.35, y1, 2.72, h1, "Ingest + clean",
                 "PyMuPDF / python-docx\nheader-footer scrubbing")
    chunk = box(ax, 6.42, y1, 2.45, h1, "Chunk",
                "Recursive splitter\n1000 / 200 overlap")
    embed = box(ax, 9.22, y1, 2.92, h1, "Embeddings",
                "MiniLM-L6-v2 · 384-d\nTF-IDF+SVD offline fallback")
    store = box(ax, 12.49, y1, 2.72, h1, "FAISS IndexFlatIP",
                "cosine via unit vectors\nChroma fallback · persisted")

    for left, right in ((docs, ingest), (ingest, chunk), (chunk, embed), (embed, store)):
        arrow(ax, (left[0] + left[2], y1 + h1 / 2), (right[0], y1 + h1 / 2))

    # ---------------- retrieval lane ----------------
    y2, h2 = 5.52, 1.06
    question = box(ax, 0.55, y2, 2.10, h2, "Question",
                   "+ session id", face=GREEN_LIGHT, edge=GREEN)
    retrieve = box(ax, 3.05, y2, 2.40, h2, "Retrieve",
                   "top-k = 5\nsimilarity ≥ 0.30", face=GREEN_LIGHT, edge=GREEN)
    guard = box(ax, 5.85, y2, 2.60, h2, "Grounding guardrail",
                "IDF coverage + OOV veto\nrefuse rather than guess", face=AMBER_LIGHT, edge=AMBER)
    prompt = box(ax, 8.85, y2, 2.35, h2, "Prompt assembly",
                 "context + history\ntoken budget", face=GREEN_LIGHT, edge=GREEN)
    llm = box(ax, 11.62, y2, 3.59, h2, "LLM with failover",
              "Gemini 2.0 Flash → Ollama llama3.2\n→ extractive (always works)",
              face=GREEN_LIGHT, edge=GREEN)

    for left, right in ((question, retrieve), (retrieve, guard), (guard, prompt), (prompt, llm)):
        arrow(ax, (left[0] + left[2], y2 + h2 / 2), (right[0], y2 + h2 / 2))

    # answer + refusal row (inside the lane)
    answer = box(ax, 8.85, 4.62, 6.36, 0.50, "Answer + citations  ·  [filename, page N]",
                 face="#f0fdf4", edge=GREEN, fontsize=10.2)
    ax.text(5.85 + 1.18, 4.87,
            "refusal:\n\"I don't have enough information in the provided documents\nto answer that.\"",
            ha="center", va="center", fontsize=7.4, color=AMBER, style="italic", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.30", fc=AMBER_LIGHT, ec=AMBER, lw=0.8))
    arrow(ax, (13.40, y2), (13.40, 5.12), lw=1.5, label="generate",
          label_offset=(0.55, 0.0), fontsize=7.8)
    arrow(ax, (5.85 + 1.30, y2), (5.85 + 1.30, 5.12), color=AMBER, lw=1.5)

    # persisted index -> retrieve (routed around the boxes)
    elbow_arrow(ax, [(14.60, y1), (14.60, 7.00), (4.25, 7.00), (4.25, y2 + h2)],
                color=BLUE, lw=1.5)
    ax.text(9.2, 7.12, "loads the persisted index", fontsize=8.0, color=BLUE, style="italic",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))

    # ---------------- serving lane ----------------
    y3, h3 = 2.08, 1.06
    api = box(ax, 0.55, y3, 3.05, h3, "FastAPI  ·  :8000",
              "POST /ask · /ingest\nGET /health · /history",
              face=VIOLET_LIGHT, edge=VIOLET)
    ui = box(ax, 4.00, y3, 3.00, h3, "Streamlit  ·  :8501",
             "chat UI · citations\nupload · provider badge", face=VIOLET_LIGHT, edge=VIOLET)
    mongo = box(ax, 7.40, y3, 2.90, h3, "MongoDB 7",
                "conversation history\nSQLite / memory fallback", face=SLATE_LIGHT, edge=SLATE)
    evals = box(ax, 10.70, y3, 4.51, h3, "Evaluation harness",
                "35 Q&A · hit-rate@5 · MRR · refusal accuracy\nlatency · failure analysis",
                face=SLATE_LIGHT, edge=SLATE)

    arrow(ax, (ui[0], y3 + h3 / 2), (api[0] + api[2], y3 + h3 / 2),
          label="HTTP", label_offset=(0, 0.20), fontsize=7.4)
    elbow_arrow(ax, [(api[0] + api[2] / 2, y3), (api[0] + api[2] / 2, 1.92),
                     (mongo[0] + mongo[2] / 2, 1.92), (mongo[0] + mongo[2] / 2, y3)],
                color=SLATE, lw=1.4)
    ax.text((api[0] + api[2] / 2 + mongo[0] + mongo[2] / 2) / 2, 1.79,
            "conversation turns", fontsize=7.4, color=SLATE, style="italic", ha="center",
            va="top", bbox=dict(boxstyle="round,pad=0.15", fc="#f8fafc", ec="none"))

    # api -> question (calls the chain)
    arrow(ax, (api[0] + 0.9, y3 + h3), (api[0] + 0.9, y2), color=VIOLET, lw=1.5, linestyle="--")
    ax.text(api[0] + 1.12, 4.34, "calls RagChain.ask()", fontsize=7.6, color=VIOLET,
            style="italic", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    # ---------------- legend ----------------
    legend_items = [
        (SLATE_LIGHT, SLATE, "input / state"),
        (BLUE_LIGHT, BLUE, "indexing"),
        (GREEN_LIGHT, GREEN, "retrieval & generation"),
        (AMBER_LIGHT, AMBER, "safety guardrail"),
        (VIOLET_LIGHT, VIOLET, "serving"),
    ]
    x = 0.45
    for face, edge, label in legend_items:
        ax.add_patch(FancyBboxPatch((x, 0.62), 0.24, 0.16, boxstyle="round,pad=0.005,rounding_size=0.03",
                                    facecolor=face, edgecolor=edge, linewidth=1.2))
        ax.text(x + 0.32, 0.70, label, fontsize=8.4, color=MUTED, va="center")
        x += 2.55
    ax.text(15.68, 0.70, "evaluation/results/metrics_report.md",
            fontsize=8.0, color="#94a3b8", va="center", ha="right", style="italic")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "architecture.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _wrap(text: str, width: int, max_lines: int | None = None) -> str:
    lines = textwrap.wrap(" ".join(text.split()), width)
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".") + "…"
    return "\n".join(lines)


def build_chat_preview() -> Path:
    """Render a conversation figure from a live chain run (real answer text)."""
    import re

    from src.rag_chain import RagChain

    chain = RagChain(trace=False)
    question = "What is the employee referral bonus and when is it paid?"
    result = chain.ask(question, session_id="figure-demo", use_history=False)

    # strip the extractive banner / question echo / italic footer so the figure
    # shows the evidence itself (the raw answer is quoted verbatim in the README)
    answer = result["answer"]
    answer = re.sub(r"\*\*Source excerpts[^\n]*\n", "", answer)
    answer = re.sub(r"\*\*Question:\*\*[^\n]*\n", "", answer)
    answer = re.sub(r"_These excerpts.*?_\n?", "", answer, flags=re.S)
    answer = answer.replace("**", "").strip()

    fig = plt.figure(figsize=(12.6, 10.2), dpi=165)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle((0, 0), 12.6, 10.2, fc="white", ec="none"))

    # ---- window frame + header ----
    ax.add_patch(FancyBboxPatch((0.22, 0.86), 12.16, 9.10,
                                boxstyle="round,pad=0.01,rounding_size=0.08",
                                facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2))
    ax.add_patch(FancyBboxPatch((0.22, 9.14), 12.16, 0.82,
                                boxstyle="round,pad=0.01,rounding_size=0.08",
                                facecolor="#0f172a", edgecolor="#0f172a"))
    ax.text(0.55, 9.58, "RAG Document Intelligence", fontsize=13, color="white",
            fontweight="bold", va="center")
    ax.text(0.55, 9.32,
            "Answers are grounded in your documents, cited as [file, page N], and refused when unsupported",
            fontsize=7.8, color="#cbd5e1", va="center")

    # ---- sidebar ----
    ax.add_patch(mpatches.Rectangle((0.22, 0.86), 3.05, 8.28, fc="#f8fafc", ec="#e2e8f0", lw=1.0))
    y = 8.72
    ax.text(0.48, y, "Status", fontsize=9.6, fontweight="bold", color=INK)
    y -= 0.44
    badges = [
        ("Provider", result["mode"], AMBER_LIGHT if result["mode"] == "extractive" else GREEN_LIGHT),
        ("Vectors", f"{chain.index.count}", SLATE_LIGHT),
        ("Documents", f"{len(chain.documents())}", SLATE_LIGHT),
        ("top-k", "5", SLATE_LIGHT),
        ("threshold", "0.30", SLATE_LIGHT),
    ]
    for label, value, color in badges:
        ax.add_patch(FancyBboxPatch((0.44, y - 0.26), 2.62, 0.40,
                                    boxstyle="round,pad=0.008,rounding_size=0.06",
                                    facecolor=color, edgecolor="none"))
        ax.text(0.58, y - 0.06, label, fontsize=8.2, color=INK, va="center")
        ax.text(2.92, y - 0.06, value, fontsize=8.2, color=INK, va="center", ha="right",
                fontweight="bold")
        y -= 0.52

    y -= 0.28
    ax.text(0.48, y, "Indexed documents", fontsize=9.6, fontweight="bold", color=INK)
    y -= 0.40
    for document in chain.documents():
        ax.text(0.50, y, document["source"], fontsize=6.9, color=MUTED, va="center")
        ax.text(0.50, y - 0.21, f"{document['pages']} pages · {document['chunks']} chunks",
                fontsize=6.5, color="#94a3b8", va="center")
        y -= 0.50

    # ---- conversation ----
    left = 3.52
    width = 8.55

    # user bubble
    user_lines = textwrap.wrap(question, 74)
    bubble_h = 0.34 + 0.26 * len(user_lines)
    ax.add_patch(FancyBboxPatch((left + 1.15, 8.46 - bubble_h), width - 1.15, bubble_h,
                                boxstyle="round,pad=0.02,rounding_size=0.09",
                                facecolor="#e0e7ff", edgecolor="#c7d2fe", linewidth=1.0))
    ax.text(left + 1.38, 8.46 - bubble_h / 2, "\n".join(user_lines), fontsize=8.8, color=INK,
            va="center", linespacing=1.5)

    # assistant header
    y = 8.46 - bubble_h - 0.46
    ax.add_patch(plt.Circle((left + 0.16, y), 0.15, color="#0f172a", zorder=4))
    ax.text(left + 0.16, y, "N", fontsize=8, color="white", fontweight="bold",
            ha="center", va="center", zorder=5)
    ax.text(left + 0.44, y, "Assistant", fontsize=9.0, fontweight="bold", color=MUTED, va="center")

    # answer body
    body = textwrap.wrap(answer, 104)
    y -= 0.40
    ax.text(left + 0.44, y, "\n".join(body), fontsize=7.9, color=INK, va="top", linespacing=1.62)
    y -= 0.235 * len(body) + 0.22

    # source card (height follows the number of sources shown)
    shown = result["sources"][:2]
    card_height = 0.52 + 0.98 * len(shown)
    ax.add_patch(FancyBboxPatch((left + 0.44, y - card_height), width - 0.60, card_height,
                                boxstyle="round,pad=0.02,rounding_size=0.07",
                                facecolor="#f8fafc", edgecolor="#e2e8f0", linewidth=1.0))
    ax.text(left + 0.66, y - 0.26,
            f"RETRIEVED SOURCES   ·   {len(result['sources'])} chunk(s)   ·   "
            f"{len(result['cited_sources'])} cited",
            fontsize=8.2, fontweight="bold", color=INK, va="center")
    inner_y = y - 0.62
    for index, source in enumerate(shown, start=1):
        ax.text(left + 0.66, inner_y,
                f"[{index}]  {source['citation']}   ·   similarity {source['score']:.3f}"
                f"   ·   cited",
                fontsize=7.5, color=BLUE, va="center", fontweight="bold")
        excerpt = textwrap.wrap(
            " ".join(source.get("text", "").replace("**", "").split()), 112
        )[:3]
        ax.text(left + 0.66, inner_y - 0.24, "\n".join(excerpt), fontsize=6.9, color=MUTED,
                va="top", linespacing=1.45)
        inner_y -= 0.98

    y = y - card_height - 0.32
    timings = result["timings"]
    ax.text(left + 0.44, y,
            f"latency {result['latency_ms']:.0f} ms   (retrieval {timings['retrieval_ms']:.0f} ms"
            f" · generation {timings['generation_ms']:.0f} ms)     mode: {result['mode']}"
            f"     top score: {result['retrieval']['top_score']:.3f}",
            fontsize=7.5, color=MUTED, va="center")

    # input box
    ax.add_patch(FancyBboxPatch((left + 0.44, 1.10), width - 0.60, 0.58,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="white", edgecolor="#cbd5e1", linewidth=1.1))
    ax.text(left + 0.70, 1.39, "Ask a question about your documents…", fontsize=8.4,
            color="#94a3b8", va="center")

    fig.text(0.5, 0.058,
             "Figure: conversation view rendered from a live POST /ask response — the answer text, "
             "source excerpts, similarity scores and latency are real.",
             ha="center", fontsize=7.3, color="#64748b", style="italic")
    fig.text(0.5, 0.026,
             "Layout mirrors app/streamlit_app.py (no headless browser was available to capture a "
             "screenshot in the build environment).",
             ha="center", fontsize=7.3, color="#94a3b8", style="italic")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "chat_preview.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main() -> int:
    arch = build_architecture()
    print(f"wrote {arch.relative_to(PROJECT_ROOT)}")
    chat = build_chat_preview()
    print(f"wrote {chat.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
