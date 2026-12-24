"""
Retrieval layer: semantic top-k search + score filtering + grounding guardrail.

Two-stage grounding signal
--------------------------
1. **Similarity threshold** (default 0.30): chunks scoring below the cut-off are
   dropped, so irrelevant passages never reach the prompt.
2. **Lexical coverage** of the question by the retained chunks. This is a cheap
   second opinion that catches the classic failure mode of dense retrieval on
   small corpora: a middling cosine score for a question the corpus simply does
   not answer. The guardrail is applied by the chain in extractive mode (where
   there is no LLM to do the judging) and reported everywhere.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Sequence

from .config import Settings, get_settings
from .logging_utils import get_logger
from .vector_store import Hit, RagIndex

logger = get_logger(__name__)

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these",
    "those", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "have", "has", "had", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "about", "as", "into", "over", "under", "between", "per", "any", "all", "each",
    "how", "what", "when", "where", "which", "who", "whom", "whose", "why", "can",
    "could", "should", "would", "will", "shall", "may", "might", "must", "i", "we",
    "you", "they", "he", "she", "it", "its", "their", "our", "your", "my", "me", "us",
    "them", "there", "here", "not", "no", "yes", "so", "such", "also", "many", "much",
    "more", "most", "other", "some", "s", "t", "does", "according", "document",
    "documents", "policy", "please", "tell", "mention", "mentioned", "state", "stated",
    "give", "list", "explain",
}

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-\.]*")


def content_words(text: str) -> list[str]:
    """Lower-cased, stop-word filtered, lightly normalised content words."""
    words = _WORD_RE.findall(text.lower())
    cleaned: list[str] = []
    for word in words:
        word = word.strip(".-'")
        if len(word) < 3 or word in _STOPWORDS:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("es") and len(word) > 4 and not word.endswith("ses"):
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]
        cleaned.append(word)
    return cleaned


@dataclass
class RetrievalResult:
    """Everything retrieval knows about one question."""

    question: str
    hits: list[Hit] = field(default_factory=list)
    k_requested: int = 5
    threshold: float = 0.3
    candidates: int = 0
    top_score: float = 0.0
    lexical_coverage: float = 0.0
    weighted_coverage: float = 0.0
    oov_terms: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)

    @property
    def has_context(self) -> bool:
        return bool(self.hits)

    @property
    def scores(self) -> list[float]:
        return [round(hit.score, 4) for hit in self.hits]

    def diagnostics(self) -> dict[str, object]:
        return {
            "k": self.k_requested,
            "threshold": self.threshold,
            "candidates": self.candidates,
            "kept": len(self.hits),
            "top_score": round(self.top_score, 4),
            "scores": self.scores,
            "lexical_coverage": round(self.lexical_coverage, 3),
            "weighted_coverage": round(self.weighted_coverage, 3),
            "oov_terms": self.oov_terms[:8],
            "missing_terms": self.missing_terms[:8],
            "sources": [hit.source for hit in self.hits],
        }


class Retriever:
    """Top-k semantic retrieval with score filtering over a :class:`RagIndex`."""

    def __init__(self, index: RagIndex, settings: Settings | None = None) -> None:
        self.index = index
        self.settings = settings or get_settings()
        self._chunk_terms: list[set[str]] | None = None
        self._df: dict[str, int] = {}

    # -- corpus statistics (for IDF-weighted grounding) ------------
    def _refresh_term_stats(self) -> None:
        """Tokenise every chunk once so coverage can be weighted by term rarity."""
        chunk_terms: list[set[str]] = []
        df: dict[str, int] = {}
        for chunk in self.index.chunks:
            terms = set(content_words(chunk.get("text", "")))
            chunk_terms.append(terms)
            for term in terms:
                df[term] = df.get(term, 0) + 1
        self._chunk_terms = chunk_terms
        self._df = df

    def _idf(self, term: str) -> float:
        n = max(1, len(self._df))
        df = self._df.get(term, 0)
        # terms never seen in the corpus get the maximum weight
        return math.log((n + 1) / (df + 1)) + 1.0

    def oov_terms(self, question: str) -> list[str]:
        """Question content words that never occur anywhere in the indexed corpus."""
        if self._chunk_terms is None:
            self._refresh_term_stats()
        return [t for t in dict.fromkeys(content_words(question)) if self._df.get(t, 0) == 0]

    def weighted_coverage(self, question: str, hits: Sequence[Hit]) -> tuple[float, list[str]]:
        """
        IDF-weighted share of the question's content words present in the hits.

        Rare words ("fifa", "contractor") dominate: if the corpus never mentions
        them, coverage collapses even when common words ("days", "officer") match.
        This is the signal that separates "topically similar but unanswered" from
        "actually answered".
        """
        if self._chunk_terms is None:
            self._refresh_term_stats()
        terms = list(dict.fromkeys(content_words(question)))
        if not terms:
            return 0.0, []
        haystack: set[str] = set()
        for hit in hits:
            haystack.update(content_words(hit.text))
        total = sum(self._idf(t) for t in terms)
        matched = [t for t in terms if t in haystack]
        missing = [t for t in terms if t not in haystack]
        if total <= 0:
            return 0.0, missing
        return round(sum(self._idf(t) for t in matched) / total, 4), missing

    def retrieve(
        self,
        question: str,
        k: int | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        question = (question or "").strip()
        k = int(k or self.settings.top_k)
        threshold = self.settings.score_threshold if threshold is None else float(threshold)

        if not question:
            return RetrievalResult(question=question, k_requested=k, threshold=threshold)

        # Fetch one extra candidate so the threshold has something to reject.
        raw_hits = self.index.search_unfiltered(question, k=k + 1)
        kept = [hit for hit in raw_hits if hit.score >= threshold][:k]

        result = RetrievalResult(
            question=question,
            hits=kept,
            k_requested=k,
            threshold=threshold,
            candidates=len(raw_hits),
            top_score=raw_hits[0].score if raw_hits else 0.0,
        )
        result.lexical_coverage, result.missing_terms = self._coverage(question, kept)
        result.weighted_coverage, weighted_missing = self.weighted_coverage(question, kept)
        result.oov_terms = self.oov_terms(question)
        if weighted_missing:
            result.missing_terms = list(dict.fromkeys(result.missing_terms + weighted_missing))

        logger.info(
            "retrieve q=%r kept=%d/%d top=%.3f coverage=%.2f/%.2f",
            question[:70],
            len(kept),
            len(raw_hits),
            result.top_score,
            result.lexical_coverage,
            result.weighted_coverage,
        )
        return result

    def is_grounded(self, result: RetrievalResult, *, strict: bool = False) -> bool:
        """
        Decide whether the retrieved context is sufficient to attempt an answer.

        Non-strict (LLM providers): the similarity threshold is the only gate —
        the model reads the passages and refuses itself if they are irrelevant.

        Strict (extractive mode, no LLM to judge): two extra lexical gates run on
        top of the threshold —
          * **IDF-weighted coverage** of the question by the retrieved chunks must
            reach ``min_weighted_coverage`` (rare words count more than common ones);
          * an **out-of-vocabulary veto**: a question whose content words never
            appear anywhere in the corpus cannot be answered verbatim. A single
            unknown word is tolerated when the rest of the question is matched
            strongly, so ordinary paraphrases are not refused.
        """
        if not result.hits:
            return False
        if result.top_score < result.threshold:
            return False
        if not strict:
            return True
        if result.weighted_coverage < self.settings.min_weighted_coverage:
            return False
        # Graded out-of-vocabulary tolerance: zero unknown words -> the corpus
        # covers the question's vocabulary; one unknown word is tolerated when the
        # remaining terms are matched strongly (typical paraphrase); two or more
        # unknown words means the corpus cannot possibly answer it.
        if not result.oov_terms:
            return True
        if len(result.oov_terms) == 1:
            return result.weighted_coverage >= 0.65
        return False

    @staticmethod
    def _coverage(question: str, hits: Sequence[Hit]) -> tuple[float, list[str]]:
        terms = content_words(question)
        if not terms:
            return 0.0, []
        haystack = " ".join(" ".join(hit.text.lower().split()) for hit in hits)
        missing = [term for term in terms if term not in haystack]
        matched = len(terms) - len(missing)
        # de-duplicate terms so repeats do not skew the ratio
        unique_terms = list(dict.fromkeys(terms))
        unique_missing = [t for t in unique_terms if t in missing]
        coverage = 1.0 - (len(unique_missing) / len(unique_terms)) if unique_terms else 0.0
        return round(coverage, 4), unique_missing

    def describe(self) -> dict[str, object]:
        return {
            "top_k": self.settings.top_k,
            "score_threshold": self.settings.score_threshold,
            "min_weighted_coverage": self.settings.min_weighted_coverage,
            "vectors": self.index.count,
        }
