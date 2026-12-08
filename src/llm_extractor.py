"""LLM-backed skill extraction with schema validation and retry handling."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # Keep the CLI usable in a minimal Python installation.
    def load_dotenv() -> None:
        """Load simple KEY=VALUE pairs when python-dotenv is unavailable."""
        env_path = os.path.join(os.getcwd(), ".env")
        if not os.path.exists(env_path):
            return
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.normalizer import normalize_skills

LOGGER = logging.getLogger(__name__)
SYSTEM_PROMPT = """You extract skills from job advertisements for an academic benchmark.
Return JSON only with exactly these fields:
technical_skills: list[str], soft_skills: list[str], experience_years: int | null.
Extract only concrete technical skills explicitly present in the advertisement:
programming languages, frameworks, databases, cloud platforms, and DevOps tools.
Do not infer skills from the job title or responsibilities. Put communication,
teamwork, leadership, and similar interpersonal abilities in soft_skills.
If experience is not explicit, return null. Preserve the skill wording in the
response; canonicalisation is performed by the application.
"""


class ExtractedSkills(BaseModel):
    """Validated output contract shared by all LLM responses."""

    model_config = ConfigDict(extra="forbid")

    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    experience_years: int | None = Field(default=None, ge=0)


class LLMExtractionError(RuntimeError):
    """Raised when an LLM response remains invalid after retries."""


class LLMExtractor:
    """Extract and canonicalise skills through Groq or Google Gemini."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ) -> None:
        """Load provider settings from ``.env`` and validate retry settings."""
        load_dotenv()
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()
        self.model = model or self._default_model(self.provider)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        if self.provider not in {"groq", "gemini"}:
            raise ValueError("LLM_PROVIDER must be 'groq' or 'gemini'")
        if max_retries < 0 or backoff_seconds < 0:
            raise ValueError("Retry count and backoff must not be negative")

    @staticmethod
    def _default_model(provider: str) -> str:
        """Return a current, low-cost default model for a provider."""
        return (
            "openai/gpt-oss-20b" if provider == "groq" else "gemini-3.5-flash-lite"
        )

    def extract(self, job_text: str) -> ExtractedSkills:
        """Extract validated skills, retrying transient or schema failures."""
        if not isinstance(job_text, str) or not job_text.strip():
            raise ValueError("job_text must be a non-empty string")

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                raw_response, token_count = self._request(job_text)
                parsed = self._parse_response(raw_response)
                result = ExtractedSkills.model_validate(parsed)
                result.technical_skills = normalize_skills(result.technical_skills)
                result.soft_skills = normalize_skills(result.soft_skills)
                self._log_usage(started, token_count, attempt + 1)
                return result
            except Exception as exc:  # Provider SDKs expose different exception types.
                last_error = exc
                elapsed_ms = (time.perf_counter() - started) * 1000
                LOGGER.warning(
                    "LLM attempt=%d failed duration_ms=%.2f error=%s",
                    attempt + 1,
                    elapsed_ms,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (2**attempt))

        raise LLMExtractionError("LLM extraction failed after retries") from last_error

    def _request(self, job_text: str) -> tuple[str, int | None]:
        """Call the configured provider and return text plus token usage."""
        if self.provider == "groq":
            return self._request_groq(job_text)
        return self._request_gemini(job_text)

    def _request_groq(self, job_text: str) -> tuple[str, int | None]:
        """Call Groq's JSON-mode chat completion endpoint."""
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")
        request_body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": job_text},
            ],
            "temperature": 0.0,
        }
        try:
            from groq import Groq

            response = Groq(api_key=api_key).chat.completions.create(**request_body)
            content = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            return content, getattr(usage, "total_tokens", None)
        except ImportError:
            import requests

            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=request_body,
                timeout=60,
            )
            if not response.ok:
                raise RuntimeError(
                    f"Groq HTTP {response.status_code}: {response.text[:500]}"
                )
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            return content, payload.get("usage", {}).get("total_tokens")

    def _request_gemini(self, job_text: str) -> tuple[str, int | None]:
        """Call Gemini with JSON MIME type and deterministic generation."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        import google.generativeai as genai  # Imported only when Gemini is used.

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(self.model, system_instruction=SYSTEM_PROMPT)
        response = model.generate_content(
            job_text,
            generation_config={
                "temperature": 0.0,
                "response_mime_type": "application/json",
            },
        )
        metadata = getattr(response, "usage_metadata", None)
        token_count = getattr(metadata, "total_token_count", None)
        return response.text, token_count

    @staticmethod
    def _parse_response(response_text: str) -> dict[str, Any]:
        """Parse provider JSON and reject non-object responses."""
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        parsed = json.loads(cleaned.strip())
        if not isinstance(parsed, dict):
            raise ValueError("LLM response must be a JSON object")
        return parsed

    @staticmethod
    def _log_usage(started: float, token_count: int | None, attempt: int) -> None:
        """Log request duration and provider-reported total token usage."""
        elapsed_ms = (time.perf_counter() - started) * 1000
        LOGGER.info(
            "LLM request attempt=%d duration_ms=%.2f total_tokens=%s",
            attempt,
            elapsed_ms,
            token_count if token_count is not None else "unknown",
        )
