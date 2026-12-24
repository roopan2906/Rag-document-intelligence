"""
LLM layer with automatic provider resolution and graceful degradation.

Resolution order (no questions asked, no hard failures):

1. ``GEMINI_API_KEY`` present  -> Google Gemini (REST, default ``gemini-2.0-flash``)
2. Ollama reachable           -> local ``llama3.2`` (or ``OLLAMA_MODEL``)
3. Neither                    -> **extractive mode**: the top-ranked passages are
   returned verbatim, clearly labelled, so the application always answers.

``LLMChain`` keeps the whole ladder alive *at runtime* too: if Gemini returns a
quota/auth/network error mid-conversation, the request transparently retries on
Ollama and finally on the extractive provider, and the response records which
provider actually produced the text.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import httpx

from .config import Settings, get_settings
from .logging_utils import get_logger
from .prompts import REFUSAL_MESSAGE, build_extractive_answer

logger = get_logger(__name__)

GEMINI_HEADERS = {"Content-Type": "application/json"}


class LLMError(RuntimeError):
    """Raised when a provider fails; the chain then tries the next provider."""


@dataclass
class LLMResult:
    """One generated answer plus provenance."""

    text: str
    provider: str
    model: str
    latency_ms: float
    attempts: list[str] = field(default_factory=list)
    degraded: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 1),
            "attempts": self.attempts,
            "degraded": self.degraded,
        }


class LLMProvider(Protocol):
    name: str
    model: str

    def available(self) -> bool: ...

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        chunks: Sequence[Any],
        question: str,
    ) -> str: ...


# ---------------------------------------------------------------------------
# Google Gemini (REST, no SDK dependency)
# ---------------------------------------------------------------------------
class GeminiLLM:
    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.gemini_model
        self._api_key = settings.gemini_api_key.strip()

    def available(self) -> bool:
        return bool(self._api_key)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        chunks: Sequence[Any],
        question: str,
    ) -> str:
        if not self._api_key:
            raise LLMError("GEMINI_API_KEY is not configured")

        url = (
            f"{self.settings.gemini_api_base}/models/{self.model}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "topP": 0.9,
                "maxOutputTokens": 1024,
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            ],
        }
        try:
            with httpx.Client(timeout=self.settings.llm_timeout_s) as client:
                response = client.post(
                    url,
                    params={"key": self._api_key},
                    headers=GEMINI_HEADERS,
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc

        if response.status_code == 429:
            raise LLMError("Gemini quota exceeded (HTTP 429)")
        if response.status_code in (401, 403):
            raise LLMError(f"Gemini authentication failed (HTTP {response.status_code})")
        if response.status_code >= 400:
            raise LLMError(f"Gemini error HTTP {response.status_code}: {response.text[:300]}")

        try:
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                feedback = data.get("promptFeedback", {})
                raise LLMError(f"Gemini returned no candidates: {feedback}")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
        except (ValueError, KeyError, AttributeError) as exc:
            raise LLMError(f"Malformed Gemini response: {exc}") from exc

        if not text:
            raise LLMError("Gemini returned an empty answer")
        return text


# ---------------------------------------------------------------------------
# Ollama (local models, e.g. llama3.2 / qwen2.5)
# ---------------------------------------------------------------------------
class OllamaLLM:
    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.ollama_model
        self.base_url = settings.ollama_base_url.rstrip("/")

    def available(self) -> bool:
        try:
            with httpx.Client(timeout=1.5) as client:
                response = client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception:  # noqa: BLE001 - any error means "not available"
            return False

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        chunks: Sequence[Any],
        question: str,
    ) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.2, "num_ctx": 4096},
        }
        try:
            with httpx.Client(timeout=self.settings.llm_timeout_s) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        if response.status_code == 404:
            raise LLMError(
                f"Ollama model '{self.model}' is not pulled (run: ollama pull {self.model})"
            )
        if response.status_code >= 400:
            raise LLMError(f"Ollama error HTTP {response.status_code}: {response.text[:300]}")

        try:
            data = response.json()
            text = (data.get("message") or {}).get("content", "").strip()
        except ValueError as exc:
            raise LLMError(f"Malformed Ollama response: {exc}") from exc
        if not text:
            raise LLMError("Ollama returned an empty answer")
        return text


# ---------------------------------------------------------------------------
# Extractive fallback (always available)
# ---------------------------------------------------------------------------
class ExtractiveLLM:
    name = "extractive"
    model = "extractive-top-k"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def available(self) -> bool:
        return True

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        chunks: Sequence[Any],
        question: str,
    ) -> str:
        if not chunks:
            return REFUSAL_MESSAGE
        return build_extractive_answer(chunks, question)


# ---------------------------------------------------------------------------
# Runtime chain with failover
# ---------------------------------------------------------------------------
class LLMChain:
    """Ordered providers; the first that succeeds wins, failures are recorded."""

    def __init__(self, providers: Sequence[LLMProvider], settings: Settings) -> None:
        self.providers = list(providers)
        self.settings = settings

    @property
    def primary(self) -> LLMProvider:
        return self.providers[0]

    @property
    def provider_name(self) -> str:
        return self.primary.name

    @property
    def model_name(self) -> str:
        return getattr(self.primary, "model", "unknown")

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        chunks: Sequence[Any],
        question: str,
    ) -> LLMResult:
        started = time.perf_counter()
        attempts: list[str] = []

        for position, provider in enumerate(self.providers):
            try:
                text = provider.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    chunks=chunks,
                    question=question,
                )
                attempts.append(f"{provider.name}:ok")
                return LLMResult(
                    text=text,
                    provider=provider.name,
                    model=getattr(provider, "model", "unknown"),
                    latency_ms=(time.perf_counter() - started) * 1000,
                    attempts=attempts,
                    degraded=position > 0,
                )
            except LLMError as exc:
                attempts.append(f"{provider.name}:error({str(exc)[:90]})")
                logger.warning("Provider %s failed: %s", provider.name, exc)
            except Exception as exc:  # noqa: BLE001 - never 500 on an LLM hiccup
                attempts.append(f"{provider.name}:unexpected({type(exc).__name__})")
                logger.warning("Provider %s raised unexpectedly: %s", provider.name, exc)

        # Unreachable: ExtractiveLLM never raises, but stay safe.
        attempts.append("extractive:forced")
        return LLMResult(
            text=REFUSAL_MESSAGE,
            provider="none",
            model="none",
            latency_ms=(time.perf_counter() - started) * 1000,
            attempts=attempts,
            degraded=True,
        )

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "mode": self.provider_name,
            "chain": [p.name for p in self.providers],
            "extractive_fallback": any(p.name == "extractive" for p in self.providers),
        }


def build_llm_chain(settings: Settings | None = None) -> LLMChain:
    """Resolve providers in the documented order and return the failover chain."""
    settings = settings or get_settings()
    forced = settings.llm_provider
    providers: list[LLMProvider] = []

    gemini = GeminiLLM(settings)
    ollama = OllamaLLM(settings)
    extractive = ExtractiveLLM(settings)

    if forced == "gemini":
        providers = [gemini, extractive]
        if not gemini.available():
            logger.warning(
                "LLM_PROVIDER=gemini but GEMINI_API_KEY is empty -> Gemini will fail and the "
                "chain will serve extractive excerpts. Set the key to get generated answers."
            )
        else:
            logger.info("LLM provider pinned to Gemini (%s)", settings.gemini_model)
    elif forced == "ollama":
        providers = [ollama, extractive]
        if not ollama.available():
            logger.warning(
                "LLM_PROVIDER=ollama but no Ollama server answered at %s -> the chain will serve "
                "extractive excerpts. Start Ollama or run: ollama pull %s",
                settings.ollama_base_url,
                settings.ollama_model,
            )
        else:
            logger.info("LLM provider pinned to Ollama (%s)", settings.ollama_model)
    elif forced == "extractive":
        providers = [extractive]
        logger.info("LLM provider pinned to extractive mode (LLM_PROVIDER=extractive)")
    else:  # auto
        if gemini.available():
            providers = [gemini, extractive]
            if ollama.available():
                providers = [gemini, ollama, extractive]
            logger.info("LLM provider: Gemini (%s)", settings.gemini_model)
        elif ollama.available():
            providers = [ollama, extractive]
            logger.info("LLM provider: Ollama (%s)", settings.ollama_model)
        else:
            providers = [extractive]
            logger.warning(
                "No LLM available (no GEMINI_API_KEY, no Ollama) -> extractive mode. "
                "Answers are labelled source excerpts."
            )
    return LLMChain(providers, settings)


def llm_health(chain: LLMChain) -> dict[str, Any]:
    """Compact provider description for /health."""
    return {
        **chain.status(),
        "gemini_configured": bool(chain.settings.gemini_api_key),
    }


def summarise_attempts(attempts: Sequence[str]) -> str:
    return json.dumps(list(attempts))
