"""LLM interface with Ollama Cloud/server provider and offline Mock provider."""

import re
import ssl
from abc import ABC, abstractmethod
from typing import Any, Literal

import httpx
import truststore
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env."""

    ollama_base_url: str = ""
    ollama_api_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class LLMError(Exception):
    """Safe, sanitized error raised when the LLM provider fails."""

    def __init__(self, message: str, kind: Literal["error", "rate_limit"] = "error") -> None:
        super().__init__(message)
        self.kind = kind


class LLMProvider(ABC):
    """Abstract interface for chat-based LLM providers."""

    @abstractmethod
    def generate(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages and return the assistant text."""


def _extract_text(body: Any) -> str:
    """Extract generated text from common gateway response shapes."""
    if isinstance(body, str):
        return body
    if isinstance(body, dict):
        for key in ("response", "text", "content", "output", "message"):
            val = body.get(key)
            if isinstance(val, str):
                return val
            if isinstance(val, dict):
                return _extract_text(val)
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            return _extract_text(choices[0])
    raise LLMError("Unexpected response format from language model.", kind="error")


class OllamaProvider(LLMProvider):
    """Remote Ollama HTTPS gateway provider with apikey header."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        max_tokens: int = 4096,
    ) -> None:
        self.base_url = base_url.strip()
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def generate(self, messages: list[dict[str, str]]) -> str:
        if not self.base_url or not self.api_key:
            raise LLMError("LLM provider is not configured.", kind="error")
        prompt = "\n\n".join(m.get("content", "") for m in messages if m.get("content"))
        try:
            resp = httpx.post(
                self.base_url,
                headers={
                    "Content-Type": "application/json",
                    "apikey": self.api_key,
                },
                json={
                    "prompt": prompt,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "stream": False,
                },
                timeout=self.timeout,
                follow_redirects=False,
                verify=self._ssl_context,
            )
        except httpx.TimeoutException as exc:
            raise LLMError("The language model timed out. Please try again.", kind="error") from exc
        except httpx.HTTPError as exc:
            raise LLMError("Could not reach the language model service.", kind="error") from exc

        if resp.status_code == 429:
            raise LLMError(
                "Rate limit reached. Please wait a moment and try again.",
                kind="rate_limit",
            )
        if resp.status_code >= 400:
            raise LLMError(
                f"Language model returned an error (HTTP {resp.status_code}).",
                kind="error",
            )

        raw = _extract_text(resp.json())
        return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


class MockLLMProvider(LLMProvider):
    """Deterministic offline mock provider for unit tests."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        if not self._responses:
            return (
                '{"status": "not_found", '
                '"answer": "I don\'t know based on the documents.", "citations": []}'
            )
        return self._responses.pop(0)
