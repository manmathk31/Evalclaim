"""Offline regression tests for Prompt v2 and harness versioning.

Verifies:
1. Version resolution and alias normalization ('v1', 'v2', 'evalclaim_v1', 'evalclaim_v2').
2. Error handling for unsupported versions and missing prompt files.
3. Information isolation and zero-leakage across all tasks for both v1 and v2.
4. Schema enhancement in v2 (conclusion_code enum and numerical_checks) without mutating task source files.
5. Deterministic grader regression verifying 100/100 score for all 9 tasks with reference answers.
6. EvaluationHarness version provenance tracking in config JSON, trial JSONL, transcripts, and report.
7. Strict backward compatibility of v1 prompt generation.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from graders.pilot_grader import PilotGrader
from model.gemini_client import GeminiClient, GenerationConfig, ModelResponse
from model.prompt_loader import (
    DEFAULT_PROMPT_VERSION,
    PROMPT_VERSION_V1,
    PROMPT_VERSION_V2,
    PromptLoader,
    V2_CONCLUSION_CODES,
    normalize_prompt_version,
)
from run_eval import EvaluationHarness


class TestPromptV2AndVersioning(unittest.TestCase):
    """Test suite for Prompt v2, version management, and isolation."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parent.parent
        cls.tasks_path = cls.project_root / "tasks" / "pilot_tasks.json"
        cls.reference_path = cls.project_root / "reference" / "pilot_answers.json"
        cls.grading_rules_path = cls.project_root / "reference" / "grading_rules.json"

        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            cls.tasks = {t["task_id"]: t for t in json.load(f)}
        with open(cls.reference_path, "r", encoding="utf-8") as f:
            cls.reference_answers = {a["task_id"]: a for a in json.load(f)}

        cls.grader = PilotGrader(
            tasks_path=cls.tasks_path,
            reference_answers_path=cls.reference_path,
            grading_rules_path=cls.grading_rules_path,
        )
        cls.prompt_loader = PromptLoader()

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.results_dir = Path(self.temp_dir) / "results"
        self.transcripts_dir = Path(self.temp_dir) / "transcripts"
        self.harness = EvaluationHarness(
            tasks_path=self.tasks_path,
            reference_path=self.reference_path,
            grading_rules_path=self.grading_rules_path,
            results_dir=self.results_dir,
            transcripts_dir=self.transcripts_dir,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Version Normalization and Error Handling
    # -------------------------------------------------------------------------
    def test_version_normalization_aliases(self):
        """Verify that valid version names and aliases normalize correctly."""
        self.assertEqual(normalize_prompt_version("v1"), PROMPT_VERSION_V1)
        self.assertEqual(normalize_prompt_version("evalclaim_v1"), PROMPT_VERSION_V1)
        self.assertEqual(normalize_prompt_version("V1"), PROMPT_VERSION_V1)
        self.assertEqual(normalize_prompt_version("EVALCLAIM_V1"), PROMPT_VERSION_V1)

        self.assertEqual(normalize_prompt_version("v2"), PROMPT_VERSION_V2)
        self.assertEqual(normalize_prompt_version("evalclaim_v2"), PROMPT_VERSION_V2)
        self.assertEqual(normalize_prompt_version("V2"), PROMPT_VERSION_V2)
        self.assertEqual(normalize_prompt_version("EVALCLAIM_V2"), PROMPT_VERSION_V2)

        self.assertEqual(DEFAULT_PROMPT_VERSION, PROMPT_VERSION_V1)

    def test_unsupported_version_raises_value_error(self):
        """Verify that unrecognized prompt versions raise ValueError specifying supported choices."""
        invalid_versions = ["v6", "evalclaim_v6", "v0", "random_prompt", ""]
        for bad_ver in invalid_versions:
            with self.subTest(bad_ver=bad_ver):
                with self.assertRaises(ValueError) as ctx:
                    normalize_prompt_version(bad_ver)
                self.assertIn("Unsupported prompt version", str(ctx.exception))
                self.assertIn("Supported versions", str(ctx.exception))

    def test_non_string_version_raises_value_error(self):
        """Verify that non-string prompt versions raise ValueError."""
        with self.assertRaises(ValueError):
            normalize_prompt_version(None)  # type: ignore
        with self.assertRaises(ValueError):
            normalize_prompt_version(123)  # type: ignore

    def test_missing_prompt_file_raises_file_not_found(self):
        """Verify that a missing prompt text file raises FileNotFoundError."""
        # Create an empty prompts directory with no txt files
        empty_prompts_dir = Path(self.temp_dir) / "empty_prompts"
        empty_prompts_dir.mkdir(parents=True, exist_ok=True)
        loader = PromptLoader(prompts_dir=empty_prompts_dir)
        with self.assertRaises(FileNotFoundError) as ctx:
            loader.get_prompt_text("v2")
        self.assertIn("Prompt version file not found", str(ctx.exception))

    # -------------------------------------------------------------------------
    # 2. Strict Information Isolation (Zero Reference Leakage)
    # -------------------------------------------------------------------------
    def test_v1_and_v2_zero_reference_leakage(self):
        """Verify that neither v1 nor v2 leaks reference answers, reasoning, or grading rules."""
        versions = ["v1", "v2", "evalclaim_v1", "evalclaim_v2"]

        for ver in versions:
            for task_id, task in self.tasks.items():
                ref = self.reference_answers[task_id]
                prompt = self.prompt_loader.format_task_prompt(task, version=ver)

                # Required task context must be present
                self.assertIn(task["report"], prompt)
                self.assertIn(task["researcher_claim"], prompt)
                for item in task["evidence_items"]:
                    self.assertIn(item["evidence_id"], prompt)

                # Reference answers and reasoning MUST NEVER LEAK
                self.assertNotIn(ref["reasoning"], prompt)
                self.assertNotIn("weights_without_numerical", prompt)
                self.assertNotIn("base_scoring_weights", prompt)
                self.assertNotIn("grading_rules", prompt)

                # Specifically verify ground-truth expected values do not leak as ground truths
                self.assertNotIn(f"expected_verdict: {ref['expected_verdict']}", prompt)
                self.assertNotIn(f"expected_conclusion_code: {ref['expected_conclusion_code']}", prompt)
                self.assertNotIn("ground_truth", prompt.lower())

    # -------------------------------------------------------------------------
    # 3. Prompt v2 Structure and Schema Enhancement
    # -------------------------------------------------------------------------
    def test_v2_prompt_enumerates_all_9_conclusion_codes(self):
        """Verify that Prompt v2 text explicitly defines all 9 permitted conclusion codes."""
        v2_text = self.prompt_loader.get_prompt_text("v2")
        expected_codes = [
            "A_BETTER",
            "B_BETTER",
            "NO_SUPERIORITY_ESTABLISHED",
            "CANNOT_ASSESS_SIGNIFICANCE",
            "B_HAS_HIGHER_OBSERVED_SCORE",
            "A_HAS_HIGHER_OBSERVED_SCORE",
            "CANNOT_COMPARE",
            "METRIC_NOT_REPORTED",
            "B_HAS_HIGHER_AGGREGATE",
        ]
        self.assertEqual(len(expected_codes), 9)
        self.assertEqual(set(expected_codes), set(V2_CONCLUSION_CODES))

        for code in expected_codes:
            self.assertIn(code, v2_text)

        # Confirm 4 verdicts are present
        for verdict in ["supported", "contradicted", "unsupported", "insufficient_information"]:
            self.assertIn(verdict, v2_text)

    def test_v2_schema_injection_preserves_task_files_on_disk(self):
        """Verify that v2 prompt injects conclusion_code enum without mutating source tasks."""
        # Read raw tasks file from disk before test
        with open(self.tasks_path, "r", encoding="utf-8") as f:
            disk_content_before = f.read()

        for task_id, task in self.tasks.items():
            prompt_v2 = self.prompt_loader.format_task_prompt(task, version="v2")

            # Must contain the conclusion_code enum in schema block
            self.assertIn('"conclusion_code"', prompt_v2)
            for code in V2_CONCLUSION_CODES:
                self.assertIn(f'"{code}"', prompt_v2)

            # Must contain numerical_checks in schema
            self.assertIn('"numerical_checks"', prompt_v2)

            # For EC-008, specific numerical properties must be preserved
            if task_id == "EC-008":
                self.assertIn('"model_a_aggregate"', prompt_v2)
                self.assertIn('"model_b_aggregate"', prompt_v2)

            # Task object in memory must NOT have been mutated
            raw_conclusion_prop = task["expected_output_schema"]["properties"]["conclusion_code"]
            self.assertNotIn("enum", raw_conclusion_prop)

        # Read raw tasks file from disk after test
        with open(self.tasks_path, "r", encoding="utf-8") as f:
            disk_content_after = f.read()

        self.assertEqual(disk_content_before, disk_content_after)

    def test_v1_backward_compatibility(self):
        """Verify that v1 format_task_prompt produces identical output to legacy v1."""
        task_ec001 = self.tasks["EC-001"]
        prompt_default = self.prompt_loader.format_task_prompt(task_ec001)
        prompt_v1_alias = self.prompt_loader.format_task_prompt(task_ec001, version="v1")
        prompt_canonical = self.prompt_loader.format_task_prompt(task_ec001, version="evalclaim_v1")

        self.assertEqual(prompt_default, prompt_v1_alias)
        self.assertEqual(prompt_default, prompt_canonical)

        # In v1, the conclusion_code in EC-001 does NOT have the enum constraint
        self.assertNotIn('"A_BETTER"', prompt_default)

    # -------------------------------------------------------------------------
    # 4. Grader Regression Across All 9 Reference Answers
    # -------------------------------------------------------------------------
    def test_all_9_reference_answers_score_100_percent(self):
        """Verify that submitting the reference answer for all 9 tasks scores exactly 100.0/100.0."""
        expected_task_codes = {
            "EC-001": "A_BETTER",
            "EC-002": "NO_SUPERIORITY_ESTABLISHED",
            "EC-003": "B_BETTER",
            "EC-004": "CANNOT_ASSESS_SIGNIFICANCE",
            "EC-005": "B_HAS_HIGHER_OBSERVED_SCORE",
            "EC-006": "CANNOT_COMPARE",
            "EC-007": "METRIC_NOT_REPORTED",
            "EC-008": "B_HAS_HIGHER_AGGREGATE",
            "EC-009": "A_HAS_HIGHER_OBSERVED_SCORE",
        }

        # Verify bijection: all 9 unique tasks map to all 9 unique conclusion codes
        self.assertEqual(len(set(expected_task_codes.values())), 9)
        self.assertEqual(set(expected_task_codes.values()), set(V2_CONCLUSION_CODES))

        for task_id, expected_code in expected_task_codes.items():
            task = self.tasks[task_id]
            ref = self.reference_answers[task_id]

            self.assertEqual(ref["expected_conclusion_code"], expected_code)

            # Build perfect model response
            model_submission = {
                "verdict": ref["expected_verdict"],
                "conclusion_code": ref["expected_conclusion_code"],
                "evidence_ids": list(ref["required_evidence_ids"]),
                "reason": ref["reasoning"],
            }
            if ref.get("numerical_checks"):
                model_submission["numerical_checks"] = dict(ref["numerical_checks"])

            result = self.grader.grade(
                model_response=json.dumps(model_submission),
                reference_answer=ref,
                task=task,
            )

            with self.subTest(task_id=task_id):
                self.assertEqual(result.total_score, 100.0, f"Task {task_id} failed to score 100.0")
                self.assertTrue(result.breakdown.verdict.is_correct)
                self.assertTrue(result.breakdown.conclusion_code.is_correct)
                self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
                self.assertEqual(len(result.errors), 0, f"Errors logged: {result.errors}")

    # -------------------------------------------------------------------------
    # 5. Version Provenance in Evaluation Harness
    # -------------------------------------------------------------------------
    def test_harness_records_prompt_version_provenance_v1(self):
        """Verify that EvaluationHarness records prompt_version 'evalclaim_v1' accurately."""
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            return ModelResponse(
                raw_text=json.dumps({
                    "verdict": "supported",
                    "conclusion_code": "A_BETTER",
                    "evidence_ids": ["E1", "E2", "E3"],
                    "reason": "Test reasoning.",
                }),
                is_api_error=False,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        exp_id = "test_provenance_v1"

        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            prompt_version="v1",
            experiment_id=exp_id,
        )

        config_path = self.results_dir / f"{exp_id}_config.json"
        trials_path = self.results_dir / f"{exp_id}_trials.jsonl"
        transcripts_path = self.transcripts_dir / f"{exp_id}_transcripts.jsonl"
        report_path = self.results_dir / f"{exp_id}_report.md"

        self.assertTrue(config_path.exists())
        self.assertTrue(trials_path.exists())
        self.assertTrue(transcripts_path.exists())
        self.assertTrue(report_path.exists())

        # Check config JSON
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        self.assertEqual(cfg_data["prompt_version"], PROMPT_VERSION_V1)

        # Check trials JSONL
        with open(trials_path, "r", encoding="utf-8") as f:
            trial_record = json.loads(f.readline())
        self.assertEqual(trial_record["prompt_version"], PROMPT_VERSION_V1)

        # Check report Markdown
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()
        self.assertIn(f"- **Prompt Version**: `{PROMPT_VERSION_V1}`", report_text)

    def test_harness_records_prompt_version_provenance_v2(self):
        """Verify that EvaluationHarness records prompt_version 'evalclaim_v2' accurately."""
        captured_prompts = []

        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            captured_prompts.append(prompt)
            return ModelResponse(
                raw_text=json.dumps({
                    "verdict": "supported",
                    "conclusion_code": "A_BETTER",
                    "evidence_ids": ["E1", "E2", "E3"],
                    "reason": "V2 test reasoning.",
                }),
                is_api_error=False,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        exp_id = "test_provenance_v2"

        summary = self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            prompt_version="v2",
            experiment_id=exp_id,
        )

        config_path = self.results_dir / f"{exp_id}_config.json"
        trials_path = self.results_dir / f"{exp_id}_trials.jsonl"
        transcripts_path = self.transcripts_dir / f"{exp_id}_transcripts.jsonl"
        report_path = self.results_dir / f"{exp_id}_report.md"

        # Check config JSON
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        self.assertEqual(cfg_data["prompt_version"], PROMPT_VERSION_V2)

        # Check trials JSONL
        with open(trials_path, "r", encoding="utf-8") as f:
            trial_record = json.loads(f.readline())
        self.assertEqual(trial_record["prompt_version"], PROMPT_VERSION_V2)

        # Check report Markdown
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()
        self.assertIn(f"- **Prompt Version**: `{PROMPT_VERSION_V2}`", report_text)

        # Check that the prompt sent to the mock model was indeed the v2 formatted prompt
        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("NO_SUPERIORITY_ESTABLISHED", captured_prompts[0])
        self.assertIn("CANNOT_ASSESS_SIGNIFICANCE", captured_prompts[0])


if __name__ == "__main__":
    unittest.main()
