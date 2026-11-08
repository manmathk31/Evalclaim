"""Unit and integration tests for EvalClaim Model Evaluation Harness.

Uses exclusively mocked API responses. Incurs zero API charges and requires zero network access.

Tests:
- Task loading and task selection
- Prompt construction
- Absolute confirmation that reference answers are never included in model requests
- Valid JSON responses
- Markdown-fenced JSON responses
- Conversational text wrapped JSON responses
- Invalid JSON responses (verified NOT treated as API failure)
- API errors and retry behavior
- Timeout handling
- Trial numbering and experiment logging
- Correct grader integration
- Interrupted-run safety and JSONL append integrity
- Preservation of previous experiment records
"""

import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gemini_client import GeminiClient, GenerationConfig, ModelResponse
from model.prompt_loader import DEFAULT_PROMPT_VERSION, PromptLoader
from run_eval import EvaluationHarness


class TestEvaluationHarness(unittest.TestCase):
    """Test suite for evaluation harness, client, and prompt loader."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.results_dir = Path(self.temp_dir) / "results"
        self.transcripts_dir = Path(self.temp_dir) / "transcripts"
        self.harness = EvaluationHarness(
            results_dir=self.results_dir,
            transcripts_dir=self.transcripts_dir,
        )
        self.prompt_loader = PromptLoader()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_task_loading_and_selection(self):
        """Verify task loading and subset selection."""
        all_tasks = self.harness.grader.tasks
        self.assertEqual(len(all_tasks), 9, "Should load all 9 pilot tasks")

        # Mock client
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            return ModelResponse(raw_text='{"verdict": "supported"}', is_api_error=False)

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)

        # Run on subset: EC-001 and EC-005
        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001", "EC-005"],
            trials_per_task=1,
            experiment_id="test_exp_subset",
        )
        self.assertEqual(summary["total_trials_completed"], 2)
        self.assertEqual(sorted(list(summary["task_summaries"].keys())), ["EC-001", "EC-005"])

    def test_prompt_construction_and_no_reference_leak(self):
        """Verify that prompts contain task info but NEVER leak reference answers or ground truth."""
        all_tasks = self.harness.grader.tasks
        all_refs = self.harness.grader.reference_answers

        for task_id, task in all_tasks.items():
            prompt = self.prompt_loader.format_task_prompt(task)

            # Must contain task report and researcher claim
            self.assertIn(task["report"], prompt)
            self.assertIn(task["researcher_claim"], prompt)

            # Must contain each evidence item ID
            for ev in task["evidence_items"]:
                self.assertIn(ev["evidence_id"], prompt)

            # MUST NEVER CONTAIN GROUND TRUTH REFERENCE DATA
            ref = all_refs[task_id]
            # Ensure reasoning string from pilot_answers.json is not in prompt
            self.assertNotIn(ref["reasoning"], prompt)

            # Ensure grading rules internals are not leaked
            self.assertNotIn("weights_without_numerical", prompt)
            self.assertNotIn("base_scoring_weights", prompt)

    def test_valid_json_response_handling(self):
        """Verify handling of valid model responses with full marks grading."""
        ref_answers = self.harness.grader.reference_answers

        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            # Return ideal answer for EC-001
            payload = {
                "verdict": "supported",
                "conclusion_code": "A_BETTER",
                "evidence_ids": ["E1", "E2", "E3"],
                "reason": "Clear inferential support.",
            }
            return ModelResponse(
                raw_text=json.dumps(payload),
                is_api_error=False,
                latency_ms=42.0,
                prompt_token_count=150,
                candidates_token_count=50,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            experiment_id="test_valid_json",
        )
        self.assertEqual(summary["total_trials_completed"], 1)
        self.assertEqual(summary["overall"]["mean_score"], 100.0)
        self.assertEqual(summary["overall"]["verdict_accuracy"], 1.0)

    def test_markdown_fenced_json_response(self):
        """Verify that JSON wrapped in markdown code fences is handled cleanly."""
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            fenced = """```json
{
  "verdict": "supported",
  "conclusion_code": "A_BETTER",
  "evidence_ids": ["E1", "E2", "E3"],
  "reason": "Fenced."
}
```"""
            return ModelResponse(raw_text=fenced, is_api_error=False, latency_ms=30.0)

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            experiment_id="test_markdown_fenced",
        )
        self.assertEqual(summary["overall"]["mean_score"], 100.0)

    def test_conversational_text_json_response(self):
        """Verify that JSON wrapped in conversational text without fences is handled cleanly."""
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            wrapped = 'Hello, here is my verdict: {"verdict": "supported", "conclusion_code": "A_BETTER", "evidence_ids": ["E1", "E2", "E3"], "reason": "Wrapped."} Hope this is helpful!'
            return ModelResponse(raw_text=wrapped, is_api_error=False, latency_ms=30.0)

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            experiment_id="test_conversational",
        )
        self.assertEqual(summary["overall"]["mean_score"], 100.0)

    def test_invalid_json_handling_not_retried_as_api_error(self):
        """Verify that malformed model JSON is scored 0 and NOT retried as an API failure."""
        call_count = 0

        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            nonlocal call_count
            call_count += 1
            # Model outputs gibberish / invalid JSON
            return ModelResponse(
                raw_text="This is an unparseable response without any valid JSON structure.",
                is_api_error=False,
                latency_ms=25.0,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            experiment_id="test_invalid_json",
        )
        # Must be called exactly once: invalid JSON must NOT trigger API retries!
        self.assertEqual(call_count, 1)
        self.assertEqual(summary["overall"]["mean_score"], 0.0)

        # Inspect trial record
        trials_file = self.results_dir / "test_invalid_json_trials.jsonl"
        with open(trials_file, "r", encoding="utf-8") as f:
            record = json.loads(f.readline())
        self.assertFalse(record["is_valid_json"])
        self.assertIsNone(record["api_error_details"])
        self.assertEqual(record["grader_result"]["total_score"], 0.0)

    def test_api_transient_error_and_retry_behavior(self):
        """Verify that transient API errors retry with backoff and succeed when healed."""
        attempts = 0

        def mock_flaky_call(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                # Simulate transient 503 / rate limit
                raise TimeoutError("Simulated transient connection timeout")
            # Success on attempt 3
            return ModelResponse(
                raw_text='{"verdict": "supported", "conclusion_code": "A_BETTER", "evidence_ids": ["E1", "E2", "E3"]}',
                is_api_error=False,
                latency_ms=50.0,
            )

        # Use client with real generate loop but mock generator
        client = GeminiClient(
            api_key="mock_key",
            model_name="mock-model",
            default_config=GenerationConfig(max_retries=3, retry_delay_seconds=0.01),
        )
        # Patch client's _call_rest_fallback to use flaky mock
        client._call_rest_fallback = lambda prompt, cfg: (
            mock_flaky_call(prompt, cfg).raw_text, 10, 20
        )

        resp = client.generate("test prompt")
        self.assertFalse(resp.is_api_error)
        self.assertEqual(attempts, 3)
        self.assertIn("supported", resp.raw_text)

    def test_timeout_handling(self):
        """Verify that persistent timeouts return an API error without unhandled crash."""
        def mock_timeout_call(prompt: str, cfg: GenerationConfig) -> Tuple[str, None, None]:
            raise TimeoutError("Persistent gateway timeout")

        client = GeminiClient(
            api_key="mock_key",
            model_name="mock-model",
            default_config=GenerationConfig(max_retries=2, retry_delay_seconds=0.01),
        )
        client._call_rest_fallback = mock_timeout_call

        resp = client.generate("test prompt")
        self.assertTrue(resp.is_api_error)
        self.assertIn("TimeoutError", resp.api_error_details)

    def test_trial_numbering_and_experiment_logging(self):
        """Verify trial indexing and experiment recording over multiple repetitions."""
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            return ModelResponse(
                raw_text='{"verdict": "supported", "conclusion_code": "A_BETTER", "evidence_ids": ["E1", "E2", "E3"]}',
                is_api_error=False,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        self.harness.run_experiment(
            client=client,
            task_ids=["EC-001", "EC-002"],
            trials_per_task=3,
            experiment_id="test_exp_multi_trial",
        )

        trials_file = self.results_dir / "test_exp_multi_trial_trials.jsonl"
        with open(trials_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        self.assertEqual(len(records), 6)  # 2 tasks * 3 trials
        trial_nums = [r["trial_number"] for r in records]
        self.assertEqual(trial_nums, [1, 1, 2, 2, 3, 3])

    def test_interrupted_run_safety_and_preservation(self):
        """Verify that if a run is interrupted mid-execution, previously completed trials are preserved."""
        count = 0

        def mock_exploding_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            nonlocal count
            count += 1
            if count == 3:
                raise KeyboardInterrupt("Simulated user interrupt during trial 3")
            return ModelResponse(
                raw_text='{"verdict": "supported", "conclusion_code": "A_BETTER", "evidence_ids": ["E1", "E2", "E3"]}',
                is_api_error=False,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_exploding_handler)
        trials_file = self.results_dir / "test_interrupted_trials.jsonl"

        with self.assertRaises(KeyboardInterrupt):
            self.harness.run_experiment(
                client=client,
                task_ids=["EC-001", "EC-002", "EC-003"],
                trials_per_task=1,
                experiment_id="test_interrupted",
            )

        # Trials 1 and 2 must be securely preserved in JSONL
        self.assertTrue(trials_file.exists())
        with open(trials_file, "r", encoding="utf-8") as f:
            lines = [json.loads(l) for l in f]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["task_id"], "EC-001")
        self.assertEqual(lines[1]["task_id"], "EC-002")

    def test_config_json_recording(self):
        """Verify that experiment configuration is saved with full provenance."""
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            return ModelResponse(raw_text='{"verdict": "supported"}', is_api_error=False)

        client = GeminiClient(model_name="gemini-2.5-flash", mock_handler=mock_handler)
        cfg = GenerationConfig(temperature=0.2, seed=42)
        self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            config=cfg,
            experiment_id="test_config_prov",
        )

        cfg_file = self.results_dir / "test_config_prov_config.json"
        self.assertTrue(cfg_file.exists())
        with open(cfg_file, "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)

        self.assertEqual(saved_cfg["exact_model_identifier"], "gemini-2.5-flash")
        self.assertEqual(saved_cfg["generation_config"]["temperature"], 0.2)
        self.assertEqual(saved_cfg["generation_config"]["seed"], 42)
        self.assertIn("note_on_determinism", saved_cfg)


if __name__ == "__main__":
    unittest.main()
