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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

# Attempt to load google-genai SDK if installed
try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False
    genai = None  # type: ignore
    genai_types = None  # type: ignore


def load_dotenv(filepath: Optional[Union[str, Path]] = None) -> None:
    """Load key-value pairs from a local .env file into os.environ if not already set.

    Preserves existing environment variables and ignores comments/blank lines.
    """
    if filepath:
        env_path = Path(filepath)
    else:
        env_path = Path(__file__).resolve().parent.parent / ".env"

    if not env_path.is_file():
        return

    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip("'\"")
                if key and val and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        pass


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
    latency_ms: float = 0.0          # Final attempt latency (ms), backward-compatible
    total_latency_ms: float = 0.0    # Total wall-clock elapsed time across all attempts & backoffs
    attempts: int = 1                # Total attempt count (1 for immediate success, >1 for retries)
    attempt_history: List[Dict[str, Any]] = field(default_factory=list)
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
        model_name: Model identifier (e.g. 'gemini-3.5-flash-lite'). Defaults to GEMINI_MODEL.
        default_config: GenerationConfig settings.
        mock_handler: Optional callable for offline testing without real API calls.
        """
        load_dotenv()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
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

    def _sanitize_error_message(self, error_message: str) -> str:
        """Sanitize error messages to ensure credentials are never logged or exposed."""
        if not error_message:
            return error_message
        sanitized = error_message
        if self.api_key and self.api_key in sanitized:
            sanitized = sanitized.replace(self.api_key, "[REDACTED_API_KEY]")
        import re
        sanitized = re.sub(r"key=[A-Za-z0-9_\-]+", "key=[REDACTED_API_KEY]", sanitized)
        return sanitized

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> ModelResponse:
        """Generate content from Gemini with transient retry handling.

        Note on ambiguity:
        An ambiguous timeout (e.g., read timeout) may occur after the server
        has already processed the request; retrying can cause an additional
        billable invocation on hosted APIs.

        Does NOT retry invalid JSON or poor model answers; only retries transient
        API network failures, timeouts, rate limits (429), or server errors (5xx).
        """
        cfg = config or self.default_config
        total_start = time.perf_counter()

        # 1. Mock path for offline automated testing
        if self.mock_handler is not None:
            t0 = time.perf_counter()
            resp = self.mock_handler(prompt, cfg)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.latency_ms == 0.0:
                resp.latency_ms = elapsed
            if resp.total_latency_ms == 0.0:
                resp.total_latency_ms = resp.latency_ms
            if not resp.attempt_history:
                resp.attempt_history = [
                    {
                        "attempt": 1,
                        "latency_ms": resp.latency_ms,
                        "status": "fatal_error" if resp.is_api_error else "success",
                        "error": resp.api_error_details,
                    }
                ]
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
                latency_ms=0.0,
                total_latency_ms=0.0,
                attempts=0,
                attempt_history=[],
                model_identifier=self.model_name,
                provider="gemini",
                generation_config=cfg.to_dict(),
            )

        # 3. Live call with retries
        last_error_msg: Optional[str] = None
        attempt_history: List[Dict[str, Any]] = []
        max_attempts = cfg.max_retries
        attempt = 0

        while attempt < max_attempts:
            attempt += 1
            t_attempt_start = time.perf_counter()
            try:
                if self._sdk_client is not None:
                    raw_text, p_tok, c_tok = self._call_sdk(prompt, cfg)
                else:
                    raw_text, p_tok, c_tok = self._call_rest_fallback(prompt, cfg)

                attempt_latency_ms = round((time.perf_counter() - t_attempt_start) * 1000.0, 2)
                total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

                attempt_history.append({
                    "attempt": attempt,
                    "latency_ms": attempt_latency_ms,
                    "status": "success",
                    "error": None,
                })

                return ModelResponse(
                    raw_text=raw_text,
                    is_api_error=False,
                    api_error_details=None,
                    latency_ms=attempt_latency_ms,
                    total_latency_ms=total_latency_ms,
                    attempts=attempt,
                    attempt_history=attempt_history,
                    prompt_token_count=p_tok,
                    candidates_token_count=c_tok,
                    model_identifier=self.model_name,
                    provider="gemini",
                    generation_config=cfg.to_dict(),
                )
            except Exception as exc:
                attempt_latency_ms = round((time.perf_counter() - t_attempt_start) * 1000.0, 2)
                err_str = self._sanitize_error_message(f"{type(exc).__name__}: {str(exc)}")
                last_error_msg = err_str

                is_transient = self._is_transient_error(exc)
                is_rate_limit = False
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    is_rate_limit = True
                elif "429" in err_str or "resource_exhausted" in err_str.lower() or "rate limit" in err_str.lower():
                    is_rate_limit = True

                # If rate limited (429), allow up to 5 attempts to let rolling quota window reset
                if is_rate_limit and max_attempts < 5:
                    max_attempts = 5

                attempt_history.append({
                    "attempt": attempt,
                    "latency_ms": attempt_latency_ms,
                    "status": "transient_error" if is_transient else "fatal_error",
                    "error": err_str,
                })

                if not is_transient or attempt >= max_attempts:
                    break

                if is_rate_limit and cfg.retry_delay_seconds >= 0.1:
                    sleep_time = max(30.0, cfg.retry_delay_seconds * (2 ** (attempt - 1)))
                else:
                    sleep_time = cfg.retry_delay_seconds * (2 ** (attempt - 1))
                time.sleep(sleep_time)

        total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
        return ModelResponse(
            raw_text="",
            is_api_error=True,
            api_error_details=last_error_msg or "Unknown API error",
            latency_ms=attempt_history[-1]["latency_ms"] if attempt_history else 0.0,
            total_latency_ms=total_latency_ms,
            attempts=len(attempt_history),
            attempt_history=attempt_history,
            model_identifier=self.model_name,
            provider="gemini",
            generation_config=cfg.to_dict(),
        )

    def _call_sdk(self, prompt: str, cfg: GenerationConfig) -> Tuple[str, Optional[int], Optional[int]]:
        """Call using the official google-genai SDK.

        Limitation note:
        When using the external google-genai SDK, request timeouts depend on the
        SDK client configuration. Since google-genai is not installed in the local
        environment, the REST fallback is used by default and reliably applies
        cfg.timeout_seconds.
        """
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
        # Use header x-goog-api-key; keep API key strictly out of the URL query string
        # Handle upstream Google AI Studio retirement of gemini-2.5-flash-lite (instructing use of gemini-3.5-flash-lite)
        effective_model = self.model_name
        if effective_model in ["gemini-2.5-flash-lite", "gemini-2.5-flash"]:
            effective_model = "gemini-3.5-flash-lite"

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{effective_model}:generateContent"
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
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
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

    @classmethod
    def _is_transient_error(cls, exc: Exception) -> bool:
        """Classify whether an exception is transient (retryable).

        Classification rules:
        - HTTP 429, 500, 502, 503, 504: Transient (retryable)
        - HTTP 400, 401, 403, 404, and other 4xx: Permanent (non-retryable)
        - TimeoutError: Transient (retryable)
        - URLError (non-HTTP, e.g. DNS failure, connection reset, connection refused): Transient
        - Other exceptions: Non-transient unless explicit transient signature matches
        """
        # CRITICAL: HTTPError MUST be checked BEFORE URLError because
        # urllib.error.HTTPError is a subclass of urllib.error.URLError!
        if isinstance(exc, urllib.error.HTTPError):
            return exc.code in (429, 500, 502, 503, 504)

        if isinstance(exc, (TimeoutError,)):
            return True

        if isinstance(exc, urllib.error.URLError):
            # Non-HTTP URLError: network connection drops, connection refused, DNS issues
            return True

        exc_type = type(exc).__name__
        if "timeout" in exc_type.lower():
            return True

        # Check status_code or code attribute for SDK or wrapped exceptions
        code = getattr(exc, "status_code", getattr(exc, "code", None))
        if isinstance(code, int):
            if code in (429, 500, 502, 503, 504):
                return True
            if 400 <= code < 500:
                return False

        # Precise regex/token matching for SDK string errors
        # Avoid false positives on arbitrary numbers like "max length 500"
        import re
        msg = str(exc).lower()
        if re.search(r"\b(http\s*(?:status|error)?\s*|status\s*(?:code)?\s*|error\s*code\s*|code\s*:?\s*)(429|500|502|503|504)\b", msg):
            return True
        if re.search(r"\b(429\s+too\s+many\s+requests|500\s+internal|502\s+bad\s+gateway|503\s+service\s+unavailable|504\s+gateway\s+timeout)\b", msg):
            return True
        if any(term in msg for term in [
            "rate limit",
            "resource_exhausted",
            "deadline exceeded",
            "service unavailable",
            "connection reset",
            "connection refused",
            "timed out",
        ]):
            return True

        return False

