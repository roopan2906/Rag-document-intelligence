"""
Prompt templates for grounded, citation-first answering.

The system prompt is deliberately strict: the model is a *reading comprehension*
engine over the supplied context, not a knowledge base. This is what makes the
"zero hallucination" claim measurable (``refusal_accuracy`` in the evaluation
suite).
"""

from __future__ import annotations

from typing import Any, Sequence

REFUSAL_MESSAGE = (
    "I don't have enough information in the provided documents to answer that."
)

SYSTEM_PROMPT = """You are NexaLingo, a document question-answering assistant.

ABSOLUTE RULES
1. Answer ONLY from the CONTEXT block supplied in the user message.
2. Never use outside knowledge, never guess, never invent facts, numbers, names,
   dates, prices, or policy clauses.
3. If the context does not contain the answer, reply with EXACTLY this sentence
   and nothing else:
   "I don't have enough information in the provided documents to answer that."
4. Cite the source of every claim directly after the claim using the bracket
   format [filename, page N]. When the source has no page number, use
   [filename]. Never cite a file that is not in the context.
5. Be concise and literal. Prefer short sentences over bullet walls. If several
   documents disagree, say so and cite both.
6. Answer in the language of the question.
7. If the question asks for something the context only partially covers, answer
   the covered part and state explicitly which part is not covered.

FORMAT
- Plain prose, or a short bullet list when enumerating items.
- Inline citations only; do not add a "Sources" section (the application adds
  source cards from the retrieval metadata).
"""

EXTRACTIVE_BANNER = (
    "**Source excerpts (extractive mode)** — no language model is configured, so the "
    "highest-ranked passages are returned verbatim. Set `GEMINI_API_KEY` or run Ollama "
    "for generated answers.\n"
)

MULTI_TURN_NOTE = (
    "The conversation history is provided for pronoun resolution only. Every factual "
    "claim must still be grounded in the CONTEXT block of the current turn."
)


def format_context(chunks: Sequence[Any]) -> str:
    """
    Render retrieved chunks into a numbered CONTEXT block.

    ``chunks`` are :class:`src.vector_store.Hit` objects (or dicts with the same
    keys) that have already been trimmed to the token budget.
    """
    blocks: list[str] = []
    for number, chunk in enumerate(chunks, start=1):
        if isinstance(chunk, dict):
            text = chunk.get("text", "")
            source = chunk.get("source") or chunk.get("metadata", {}).get("source", "unknown")
            page = chunk.get("page") or chunk.get("metadata", {}).get("page")
            score = chunk.get("score")
        else:
            text = chunk.text
            source = chunk.source
            page = chunk.page
            score = getattr(chunk, "score", None)

        location = f"{source}, page {page}" if page else str(source)
        header = f"[{number}] source: {location}"
        if score is not None:
            header += f" (similarity {float(score):.3f})"
        blocks.append(f"{header}\n{text.strip()}")
    return "\n\n---\n\n".join(blocks)


def format_history(history: Sequence[dict[str, Any]], max_exchanges: int = 3) -> str:
    """Render the last ``max_exchanges`` Q/A pairs for pronoun resolution."""
    if not history:
        return ""
    recent = list(history)[-max_exchanges:]
    lines: list[str] = []
    for turn in recent:
        question = str(turn.get("question", "")).strip()
        answer = str(turn.get("answer", "")).strip()
        if len(answer) > 400:
            answer = answer[:400].rstrip() + "…"
        lines.append(f"User: {question}\nAssistant: {answer}")
    return "\n\n".join(lines)


def build_user_prompt(
    question: str,
    context: str,
    history_text: str = "",
    *,
    max_context_note: bool = True,
) -> str:
    """Assemble the single user message: history + context + question."""
    parts: list[str] = []
    if history_text:
        parts.append(f"CONVERSATION HISTORY (for reference only)\n{MULTI_TURN_NOTE}\n\n{history_text}")
    parts.append(f"CONTEXT\n{context}")
    if max_context_note:
        parts.append(
            "Reminder: answer only from CONTEXT. If CONTEXT is insufficient, use the exact "
            "refusal sentence."
        )
    parts.append(f"QUESTION\n{question.strip()}")
    return "\n\n".join(parts)


def build_extractive_answer(chunks: Sequence[Any], question: str) -> str:
    """Deterministic, clearly-labelled answer used when no LLM is reachable."""
    if not chunks:
        return REFUSAL_MESSAGE
    lines: list[str] = [EXTRACTIVE_BANNER, f"**Question:** {question.strip()}\n"]
    for number, chunk in enumerate(chunks, start=1):
        if isinstance(chunk, dict):
            text = str(chunk.get("text", "")).strip()
            source = chunk.get("source", "unknown")
            page = chunk.get("page")
            score = chunk.get("score", 0.0)
        else:
            text = chunk.text.strip()
            source = chunk.source
            page = chunk.page
            score = chunk.score
        citation = f"[{source}, page {page}]" if page else f"[{source}]"
        snippet = " ".join(text.split())
        # chunks are ~1000 characters; show them whole so the excerpt really is the evidence
        if len(snippet) > 900:
            snippet = snippet[:900].rstrip() + "…"
        lines.append(f"**[{number}] {citation}** (similarity {float(score):.3f})\n\n{snippet}\n")
    lines.append(
        "\n_These excerpts are the closest matches in the indexed documents; verify before "
        "relying on them._"
    )
    return "\n".join(lines)
