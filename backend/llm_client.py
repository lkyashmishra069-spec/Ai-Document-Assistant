"""Centralized Google Gemini API client using the official google-genai SDK."""

from __future__ import annotations

import json
import re
import time
from typing import Optional


from utils.helpers import PLACEHOLDER_API_KEYS


class LLMError(Exception):
    """Base exception for Gemini LLM failures."""


class MissingAPIKeyError(LLMError):
    """Raised when GEMINI_API_KEY is not configured."""


AVAILABLE_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-latest",
    "gemini-pro-latest",
]


class GeminiClient:
    """Thin, resilient wrapper around `google.genai.Client` for text and JSON generation."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        raw_key = (api_key or "").strip()
        self.api_key = "" if raw_key.lower() in PLACEHOLDER_API_KEYS else raw_key
        self.model = (model or "gemini-3.5-flash-lite").strip()
        self._client = None

    @property
    def is_configured(self) -> bool:
        """Return True if a non-empty API key is available."""
        return bool(self.api_key)

    def _get_client(self):
        if not self.is_configured:
            raise MissingAPIKeyError(
                "Gemini API key is not configured. Add `GEMINI_API_KEY` to your `.env` file "
                "or enter it in the **API & Settings** page."
            )
        if self._client is None:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except ImportError as exc:
                raise LLMError(
                    "The `google-genai` package is not installed. Run `pip install google-genai`."
                ) from exc
            except Exception as exc:
                raise LLMError(f"Failed to initialize Gemini client: {exc}") from exc
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        max_retries: int = 2,
    ) -> str:
        """Generate text from Gemini with clean error translation and light retry handling."""
        client = self._get_client()
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
        )

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None)
                if text and text.strip():
                    return text.strip()
                raise LLMError(
                    "Gemini returned an empty response. Try rephrasing your request or checking document content."
                )
            except MissingAPIKeyError:
                raise
            except LLMError:
                raise
            except Exception as exc:
                last_error = exc
                msg = str(exc)
                # Do not retry authentication or invalid-argument errors
                non_retryable = any(
                    marker in msg.lower()
                    for marker in ("api_key", "api key", "invalid", "permission", "403", "401", "404")
                )
                if non_retryable or attempt >= max_retries:
                    break
                time.sleep(1.0 * (attempt + 1))

        raise LLMError(self._friendly_error_message(last_error))

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 3072,
    ) -> dict | list:
        """Request JSON output from Gemini and robustly parse it."""
        client = self._get_client()
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
            response_mime_type="application/json",
        )

        try:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            raw_text = (getattr(response, "text", None) or "").strip()
        except Exception as exc:
            raise LLMError(self._friendly_error_message(exc)) from exc

        if not raw_text:
            raise LLMError("Gemini returned an empty JSON payload.")

        return extract_json_payload(raw_text)

    def test_connection(self) -> tuple[bool, str]:
        """Perform a lightweight live API key verification ping."""
        try:
            reply = self.generate_text(
                prompt="Reply with the single word: OK",
                temperature=0.0,
                max_output_tokens=256,
                max_retries=0,
            )
            return True, f"Connected successfully to `{self.model}` (response: {reply[:30]})."
        except Exception as exc:
            return False, str(exc)

    @staticmethod
    def _friendly_error_message(exc: Optional[Exception]) -> str:
        msg = str(exc) if exc else "Unknown error."
        lower = msg.lower()
        if "api_key" in lower or "api key not valid" in lower or "401" in lower:
            return "Invalid Gemini API key. Verify your `GEMINI_API_KEY` at https://aistudio.google.com/apikey."
        if "429" in lower or "quota" in lower or "rate limit" in lower:
            return "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
        if "404" in lower or "not found" in lower:
            return "Selected Gemini model was not found or is unavailable for your key. Try `gemini-3.5-flash-lite`."
        if "permission" in lower or "403" in lower:
            return "Gemini API permission denied. Check that your API key is enabled for the Generative Language API."
        return f"Gemini API error: {msg}"


def extract_json_payload(raw_text: str) -> dict | list:
    """Safely parse JSON from LLM output, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Fallback: extract outermost JSON container starting at whichever delimiter appears first
    candidates = []
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = cleaned.find(start_char)
        end = cleaned.rfind(end_char)
        if start != -1 and end > start:
            candidates.append((start, end))
    candidates.sort(key=lambda pair: pair[0])

    for start, end in candidates:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            continue

    raise LLMError(
        "The model response could not be parsed as valid JSON. Please try regenerating."
    )
