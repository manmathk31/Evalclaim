"""Regression and security tests for Gemini Client error classification and credential handling.

Uses exclusively mocked HTTP/API interactions. Incurs ZERO API charges and makes ZERO network calls.

Covers:
1. HTTP 400 is not retried.
2. HTTP 401 is not retried.
3. HTTP 403 is not retried.
4. HTTP 404 is not retried.
5. HTTP 429 is retried.
6. HTTP 500, 502, 503, and 504 are retried.
7. Transient connection failure is retried.
8. Permanent non-transient error is not retried.
9. API key is sent through header ('x-goog-api-key'), not in the URL.
10. Credentials do not appear in recorded error details.
11. Configured timeout is passed to the REST request.
12. Retry metadata and attempt history are recorded correctly.
13. Malformed model JSON does not trigger another API request.
"""

import io
import json
from pathlib import Path
import sys
import unittest
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gemini_client import GenerationConfig, GeminiClient, ModelResponse
from run_eval import EvaluationHarness


def make_http_error(code: int, msg: str = "Error") -> urllib.error.HTTPError:
    """Helper to construct an HTTPError instance."""
    return urllib.error.HTTPError(
        url="https://example.com",
        code=code,
        msg=msg,
        hdrs={},
        fp=io.BytesIO(b""),
    )


def make_mock_response(text: str) -> MagicMock:
    """Helper to construct a mock urllib context manager response."""
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    payload = {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
    }
    mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
    return mock_resp


class TestGeminiClientReliability(unittest.TestCase):
    """Test suite for error classification, credential security, and retry observability."""

    def setUp(self):
        self.fast_config = GenerationConfig(
            max_retries=3,
            retry_delay_seconds=0.001,  # Fast backoff for tests
            timeout_seconds=42.0,
        )

    # 1. HTTP 400 is not retried
    def test_http_400_is_not_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            raise make_http_error(400, "Bad Request")

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 1, "HTTP 400 must NOT be retried")
        self.assertTrue(resp.is_api_error)
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(resp.attempt_history[0]["status"], "fatal_error")

    # 2. HTTP 401 is not retried
    def test_http_401_is_not_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            raise make_http_error(401, "Unauthorized")

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 1, "HTTP 401 must NOT be retried")
        self.assertTrue(resp.is_api_error)
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(resp.attempt_history[0]["status"], "fatal_error")

    # 3. HTTP 403 is not retried
    def test_http_403_is_not_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            raise make_http_error(403, "Forbidden")

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 1, "HTTP 403 must NOT be retried")
        self.assertTrue(resp.is_api_error)
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(resp.attempt_history[0]["status"], "fatal_error")

    # 4. HTTP 404 is not retried
    def test_http_404_is_not_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            raise make_http_error(404, "Not Found")

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 1, "HTTP 404 must NOT be retried")
        self.assertTrue(resp.is_api_error)
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(resp.attempt_history[0]["status"], "fatal_error")

    # 5. HTTP 429 is retried
    def test_http_429_is_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise make_http_error(429, "Too Many Requests")
            return make_mock_response('{"verdict": "supported"}')

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 3, "HTTP 429 must be retried")
        self.assertFalse(resp.is_api_error)
        self.assertEqual(resp.attempts, 3)
        self.assertEqual(resp.attempt_history[0]["status"], "transient_error")
        self.assertEqual(resp.attempt_history[1]["status"], "transient_error")
        self.assertEqual(resp.attempt_history[2]["status"], "success")

    # 6. HTTP 500, 502, 503, and 504 are retried
    def test_http_5xx_errors_are_retried(self):
        for status_code in [500, 502, 503, 504]:
            call_count = 0

            def mock_urlopen(req, timeout=None, sc=status_code):
                nonlocal call_count
                call_count += 1
                if call_count < 2:
                    raise make_http_error(sc, f"Server Error {sc}")
                return make_mock_response('{"verdict": "supported"}')

            client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
            with patch("urllib.request.urlopen", side_effect=mock_urlopen):
                resp = client.generate("test prompt")

            self.assertEqual(call_count, 2, f"HTTP {status_code} must be retried")
            self.assertFalse(resp.is_api_error)
            self.assertEqual(resp.attempts, 2)
            self.assertEqual(resp.attempt_history[0]["status"], "transient_error")
            self.assertEqual(resp.attempt_history[1]["status"], "success")

    # 7. Transient connection failure is retried
    def test_transient_connection_failure_is_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                # Non-HTTP URLError (e.g. connection refused or DNS drop)
                raise urllib.error.URLError("Connection refused [Errno 111]")
            return make_mock_response('{"verdict": "supported"}')

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 2, "Transient URLError must be retried")
        self.assertFalse(resp.is_api_error)
        self.assertEqual(resp.attempts, 2)
        self.assertEqual(resp.attempt_history[0]["status"], "transient_error")
        self.assertEqual(resp.attempt_history[1]["status"], "success")

    # 8. Permanent non-transient error is not retried
    def test_permanent_non_transient_error_is_not_retried(self):
        call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal call_count
            call_count += 1
            # Unrelated error message with substring '500' must NOT trigger transient retry
            raise ValueError("Invalid configuration parameter: max_length must not exceed 500 characters")

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertEqual(call_count, 1, "Unrelated ValueError with substring '500' must NOT be retried")
        self.assertTrue(resp.is_api_error)
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(resp.attempt_history[0]["status"], "fatal_error")

    # 9. API key is sent through request header ('x-goog-api-key'), not in the URL
    def test_api_key_sent_in_header_not_in_url(self):
        captured_req = None

        def mock_urlopen(req, timeout=None):
            nonlocal captured_req
            captured_req = req
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({
                "candidates": [{"content": {"parts": [{"text": "{}"}]}}]
            }).encode("utf-8")
            return mock_resp

        secret_key = "AIzaSy_TEST_SECRET_KEY_12345"
        client = GeminiClient(api_key=secret_key, default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            client.generate("test prompt")

        self.assertIsNotNone(captured_req)
        # 1. URL must NOT contain the API key
        self.assertNotIn(secret_key, captured_req.full_url)
        self.assertNotIn("key=", captured_req.full_url)
        # 2. Header must contain 'x-goog-api-key' with the key
        header_val = captured_req.get_header("X-goog-api-key")
        self.assertEqual(header_val, secret_key)
        # 3. Payload body must NOT contain the API key
        self.assertNotIn(secret_key.encode("utf-8"), captured_req.data)

    # 10. Credentials do not appear in recorded error details
    def test_credentials_do_not_appear_in_error_details(self):
        secret_key = "AIzaSy_CRITICAL_SECRET_KEY"

        def mock_urlopen(req, timeout=None):
            # Simulate an exception that accidentally contains the key in its string
            raise RuntimeError(f"Connection failed for key={secret_key} on server")

        client = GeminiClient(api_key=secret_key, default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        self.assertTrue(resp.is_api_error)
        self.assertNotIn(secret_key, resp.api_error_details)
        self.assertIn("[REDACTED_API_KEY]", resp.api_error_details)
        self.assertNotIn(secret_key, str(resp.attempt_history))

    # 11. Configured timeout is passed to the REST request
    def test_configured_timeout_passed_to_rest_request(self):
        captured_timeout = None

        def mock_urlopen(req, timeout=None):
            nonlocal captured_timeout
            captured_timeout = timeout
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({
                "candidates": [{"content": {"parts": [{"text": "{}"}]}}]
            }).encode("utf-8")
            return mock_resp

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            client.generate("test prompt")

        self.assertEqual(captured_timeout, 42.0, "Configured timeout_seconds must be passed to urlopen")

    # 12. Retry metadata is recorded correctly
    def test_retry_metadata_recorded_correctly(self):
        attempts_log = []

        def mock_flaky_urlopen(req, timeout=None):
            attempts_log.append(len(attempts_log) + 1)
            if len(attempts_log) < 2:
                raise make_http_error(503, "Service Unavailable")
            return make_mock_response('{"verdict": "supported", "conclusion_code": "A_BETTER", "evidence_ids": ["E1"]}')

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_flaky_urlopen):
            resp = client.generate("test prompt")

        self.assertFalse(resp.is_api_error)
        self.assertEqual(resp.attempts, 2)
        self.assertEqual(len(resp.attempt_history), 2)
        # Attempt 1: transient_error
        self.assertEqual(resp.attempt_history[0]["attempt"], 1)
        self.assertEqual(resp.attempt_history[0]["status"], "transient_error")
        self.assertIn("503", resp.attempt_history[0]["error"])
        # Attempt 2: success
        self.assertEqual(resp.attempt_history[1]["attempt"], 2)
        self.assertEqual(resp.attempt_history[1]["status"], "success")
        self.assertIsNone(resp.attempt_history[1]["error"])
        # Latency checks
        self.assertGreaterEqual(resp.total_latency_ms, resp.latency_ms)

    # 13. Malformed model JSON does not trigger another API request
    def test_malformed_model_json_does_not_trigger_api_retry(self):
        api_call_count = 0

        def mock_urlopen(req, timeout=None):
            nonlocal api_call_count
            api_call_count += 1
            # HTTP call succeeds 200 OK, but model generated unparseable garbage
            return make_mock_response("INVALID NON-JSON OUTPUT: Hello researcher!")

        client = GeminiClient(api_key="mock_key", default_config=self.fast_config)
        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            resp = client.generate("test prompt")

        # Must be invoked only once; bad JSON is NOT an API error!
        self.assertEqual(api_call_count, 1)
        self.assertFalse(resp.is_api_error)
        self.assertEqual(resp.attempts, 1)
        self.assertEqual(resp.attempt_history[0]["status"], "success")

    # 14. Default model identifier is gemini-3.5-flash-lite and respects precedence
    def test_default_model_identifier_and_precedence(self):
        import os
        # Case 1: Default fallback when GEMINI_MODEL is unset
        with patch.dict(os.environ, {}, clear=True):
            client = GeminiClient(api_key="mock_key")
            self.assertEqual(client.model_name, "gemini-3.5-flash-lite")

        # Case 2: Environment variable overrides default
        with patch.dict(os.environ, {"GEMINI_MODEL": "custom-gemini-model"}):
            client = GeminiClient(api_key="mock_key")
            self.assertEqual(client.model_name, "custom-gemini-model")

        # Case 3: Explicit constructor argument overrides environment variable
        with patch.dict(os.environ, {"GEMINI_MODEL": "custom-gemini-model"}):
            client = GeminiClient(api_key="mock_key", model_name="explicit-model-id")
            self.assertEqual(client.model_name, "explicit-model-id")


if __name__ == "__main__":
    unittest.main()
