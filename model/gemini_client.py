"""Google Gemini API Provider Client for EvalClaim Benchmark.

Implements the model client using the official Google GenAI Python SDK
with support for environment-based credentials, transient error retries,
token count tracking, latency measurement, and mock injection for testing.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple, Union

# Attempt to load google-genai SDK if installed
try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False
    genai = None  # type: ignore
    genai_types = None  # type: ignore


@dataclass
class GenerationConfig:
    """Configuration for model generation and API requests."""
    temperature: float = 0.0
    seed: Optional[int] = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_delay_seconds: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelResponse:
    """Standardized record of an individual model invocation attempt."""
    raw_text: str
    is_api_error: bool
    api_error_details: Optional[str] = None
    latency_ms: float = 0.0
    prompt_token_count: Optional[int] = None
    candidates_token_count: Optional[int] = None
    model_identifier: str = ""
    provider: str = "gemini"
    generation_config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GeminiClient:
    """Client for invoking Google Gemini models with robust retry and error handling."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        default_config: Optional[GenerationConfig] = None,
        mock_handler: Optional[Callable[[str, GenerationConfig], ModelResponse]] = None,
    ) -> None:
        """Initialize the Gemini client.

        Parameters
        ----------
        api_key: Gemini API key. Defaults to GEMINI_API_KEY environment variable.
        model_name: Model identifier (e.g. 'gemini-2.5-flash'). Defaults to GEMINI_MODEL.
        default_config: GenerationConfig settings.
        mock_handler: Optional callable for offline testing without real API calls.
        """
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.mock_handler = mock_handler

        timeout = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", 60.0))
        retries = int(os.environ.get("GEMINI_MAX_RETRIES", 3))
        temp = float(os.environ.get("GEMINI_TEMPERATURE", 0.0))

        self.default_config = default_config or GenerationConfig(
            temperature=temp,
            timeout_seconds=timeout,
            max_retries=retries,
        )

        self._sdk_client: Optional[Any] = None
        if HAS_GENAI_SDK and self.api_key and not self.mock_handler:
            try:
                self._sdk_client = genai.Client(api_key=self.api_key)
            except Exception:
                self._sdk_client = None

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> ModelResponse:
        """Generate content from Gemini with transient retry handling.

        Does NOT retry invalid JSON or poor model answers; only retries transient
        API network failures, timeouts, rate limits (429), or server errors (5xx).
        """
        cfg = config or self.default_config

        # 1. Mock path for offline automated testing
        if self.mock_handler is not None:
            t0 = time.perf_counter()
            resp = self.mock_handler(prompt, cfg)
            resp.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp.model_identifier = self.model_name
            resp.provider = "gemini"
            resp.generation_config = cfg.to_dict()
            return resp

        # 2. Check credentials for live calls
        if not self.api_key:
            return ModelResponse(
                raw_text="",
                is_api_error=True,
                api_error_details="GEMINI_API_KEY environment variable or argument is missing.",
                model_identifier=self.model_name,
                provider="gemini",
                generation_config=cfg.to_dict(),
            )

        # 3. Live call with retries
        last_error_msg: Optional[str] = None
        for attempt in range(1, cfg.max_retries + 1):
            t0 = time.perf_counter()
            try:
                if self._sdk_client is not None:
                    raw_text, p_tok, c_tok = self._call_sdk(prompt, cfg)
                else:
                    raw_text, p_tok, c_tok = self._call_rest_fallback(prompt, cfg)

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return ModelResponse(
                    raw_text=raw_text,
                    is_api_error=False,
                    api_error_details=None,
                    latency_ms=latency_ms,
                    prompt_token_count=p_tok,
                    candidates_token_count=c_tok,
                    model_identifier=self.model_name,
                    provider="gemini",
                    generation_config=cfg.to_dict(),
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_str = f"{type(exc).__name__}: {str(exc)}"
                last_error_msg = err_str

                # Determine if transient
                is_transient = self._is_transient_error(exc)
                if not is_transient or attempt >= cfg.max_retries:
                    break

                # Exponential backoff
                sleep_time = cfg.retry_delay_seconds * (2 ** (attempt - 1))
                time.sleep(sleep_time)

        return ModelResponse(
            raw_text="",
            is_api_error=True,
            api_error_details=last_error_msg or "Unknown API error",
            latency_ms=0.0,
            model_identifier=self.model_name,
            provider="gemini",
            generation_config=cfg.to_dict(),
        )

    def _call_sdk(self, prompt: str, cfg: GenerationConfig) -> Tuple[str, Optional[int], Optional[int]]:
        """Call using the official google-genai SDK."""
        gen_config_kwargs: Dict[str, Any] = {
            "temperature": cfg.temperature,
        }
        if cfg.seed is not None:
            gen_config_kwargs["seed"] = cfg.seed

        sdk_config = genai_types.GenerateContentConfig(**gen_config_kwargs)

        response = self._sdk_client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=sdk_config,
        )

        text = response.text or ""
        p_tok = None
        c_tok = None
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            p_tok = getattr(response.usage_metadata, "prompt_token_count", None)
            c_tok = getattr(response.usage_metadata, "candidates_token_count", None)

        return text, p_tok, c_tok

    def _call_rest_fallback(
        self,
        prompt: str,
        cfg: GenerationConfig,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Execute request via Google Gemini REST API using standard library urllib."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )

        gen_config: Dict[str, Any] = {
            "temperature": cfg.temperature,
        }
        if cfg.seed is not None:
            gen_config["seed"] = cfg.seed

        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": gen_config,
        }

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=cfg.timeout_seconds) as resp:
            body = resp.read().decode("utf-8")

        result = json.loads(body)
        candidates = result.get("candidates", [])
        if not candidates:
            return "", None, None

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts)

        usage = result.get("usageMetadata", {})
        p_tok = usage.get("promptTokenCount")
        c_tok = usage.get("candidatesTokenCount")

        return text, p_tok, c_tok

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        """Classify whether an exception is transient (retryable)."""
        if isinstance(exc, (TimeoutError, urllib.error.URLError)):
            return True
        if isinstance(exc, urllib.error.HTTPError):
            # 429 Too Many Requests, or 5xx Server Errors
            return exc.code in (429, 500, 502, 503, 504)
        msg = str(exc).lower()
        if any(term in msg for term in ["rate limit", "429", "timeout", "temporarily unavailable", "503", "500"]):
            return True
        return False

