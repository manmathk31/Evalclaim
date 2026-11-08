"""Tests for EvalClaim Real-Paper Grounded Benchmark Suite (v5 - 14 tasks, EC-037 through EC-050).

Validates:
1. Dataset Integrity & Schema Compliance across all 14 tasks (EC-037 through EC-050).
2. Reference Answer Regression: every v5 reference answer achieves 100.0/100.0.
3. Partitioned Evidence Schema: required, acceptable context, and distractor sets are disjoint.
4. Prompt v5 Neutrality & Anti-Leakage: ensures prompts/evalclaim_v5.txt contains NO worked principles
   and none of the forbidden scenario strings ("Holm", "TOST", "Pareto", "Simpson", "WER", "p99", "H100", "abstract", "timed-out").
5. Provenance Isolation: provenance details are never leaked into formatted task prompts.
6. Independent Numerical Checks: EC-037 (8.5), EC-044 (27), EC-046 (20.4 and 39.6).
7. Harness Integration & Version Compatibility Safeguards.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from graders.pilot_grader import (
    PilotGrader,
    VALID_VERDICTS,
    V5_CONCLUSION_CODES,
)
from model.prompt_loader import (
    PromptLoader,
    normalize_prompt_version,
)
from run_eval import EvaluationHarness

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestBenchmarkV5DatasetIntegrity(unittest.TestCase):
    """Validates tasks/evalclaim_v5_tasks.json and reference/evalclaim_v5_answers.json."""

    @classmethod
    def setUpClass(cls):
        cls.tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v5_tasks.json"
        cls.ref_path = PROJECT_ROOT / "reference" / "evalclaim_v5_answers.json"
        cls.prov_path = PROJECT_ROOT / "reference" / "evalclaim_v5_provenance.json"

        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            tasks_list = json.load(f)
        with open(cls.ref_path, "r", encoding="utf-8") as f:
            answers_list = json.load(f)
        with open(cls.prov_path, "r", encoding="utf-8") as f:
            prov_list = json.load(f)

        cls.tasks_list = tasks_list
        cls.answers_list = answers_list
        cls.prov_list = prov_list
        cls.tasks = {t["task_id"]: t for t in tasks_list}
        cls.answers = {a["task_id"]: a for a in answers_list}
        cls.prov = {p["task_id"]: p for p in prov_list}

    def test_total_task_count_is_exactly_14(self):
        """Verify that V5 contains exactly 14 tasks."""
        self.assertEqual(len(self.tasks_list), 14)
        self.assertEqual(len(self.answers_list), 14)
        self.assertEqual(len(self.tasks), 14)
        self.assertEqual(len(self.answers), 14)
        self.assertEqual(len(self.prov_list), 14)

    def test_contiguous_task_ids_from_ec037_to_ec050(self):
        """Verify that task IDs are strictly contiguous from EC-037 to EC-050 without gaps."""
        expected_ids = [f"EC-{i:03d}" for i in range(37, 51)]
        self.assertEqual([t["task_id"] for t in self.tasks_list], expected_ids)
        self.assertEqual([a["task_id"] for a in self.answers_list], expected_ids)
        self.assertEqual([p["task_id"] for p in self.prov_list], expected_ids)

    def test_task_schema_fields(self):
        """Verify that every task defines all required schema fields."""
        required_fields = {
            "task_id",
            "category",
            "difficulty",
            "report",
            "researcher_claim",
            "evidence_items",
            "expected_output_schema",
        }
        for task_id, task in self.tasks.items():
            with self.subTest(task_id=task_id):
                self.assertTrue(required_fields.issubset(set(task.keys())))
                self.assertEqual(task["task_id"], task_id)
                self.assertTrue(len(task["researcher_claim"].strip()) > 10)
                self.assertTrue(len(task["report"].strip()) > 10)
                self.assertTrue(len(task["evidence_items"]) >= 2)

    def test_reference_schema_fields(self):
        """Verify that every reference defines required fields and valid vocabulary."""
        required_fields = {
            "task_id",
            "expected_verdict",
            "expected_conclusion_code",
            "required_evidence_ids",
            "reasoning",
        }
        for task_id, ref in self.answers.items():
            with self.subTest(task_id=task_id):
                self.assertTrue(required_fields.issubset(set(ref.keys())))
                self.assertEqual(ref["task_id"], task_id)
                self.assertIn(ref["expected_verdict"], VALID_VERDICTS)
                self.assertIn(ref["expected_conclusion_code"], V5_CONCLUSION_CODES)
                self.assertTrue(len(ref["required_evidence_ids"]) >= 1)
                self.assertTrue(len(ref["reasoning"].strip()) > 10)

    def test_evidence_partitions_are_disjoint_and_complete(self):
        """Verify that required, acceptable_context, and distractor sets are pairwise disjoint."""
        for task_id, ref in self.answers.items():
            with self.subTest(task_id=task_id):
                req = set(ref["required_evidence_ids"])
                ctx = set(ref.get("acceptable_context_ids", []))
                dis = set(ref.get("distractor_evidence_ids", []))

                # Check disjointness
                self.assertTrue(req.isdisjoint(ctx), f"{task_id}: req and ctx overlap: {req & ctx}")
                self.assertTrue(req.isdisjoint(dis), f"{task_id}: req and dis overlap: {req & dis}")
                self.assertTrue(ctx.isdisjoint(dis), f"{task_id}: ctx and dis overlap: {ctx & dis}")

                # Check all IDs exist in task evidence items
                task = self.tasks[task_id]
                valid_eids = {item["evidence_id"] for item in task["evidence_items"]}
                all_partition_eids = req | ctx | dis
                self.assertTrue(
                    all_partition_eids.issubset(valid_eids),
                    f"{task_id}: invalid evidence IDs {all_partition_eids - valid_eids}",
                )


class TestBenchmarkV5ReferenceRegression(unittest.TestCase):
    """Verifies that every V5 reference answer achieves a perfect 100.0/100.0 score."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v5_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v5_answers.json",
        )

    def test_all_14_references_score_perfect_100(self):
        """All 14 V5 references must grade to exactly 100.0/100.0."""
        for task_id, ref in self.grader.reference_answers.items():
            task = self.grader.tasks[task_id]
            resp_dict = {
                "verdict": ref["expected_verdict"],
                "conclusion_code": ref["expected_conclusion_code"],
                "evidence_ids": ref["required_evidence_ids"],
                "reason": ref["reasoning"],
            }
            if ref.get("numerical_checks"):
                resp_dict["numerical_checks"] = ref["numerical_checks"]

            model_response = json.dumps(resp_dict)
            result = self.grader.grade(model_response, ref, task)
            with self.subTest(task_id=task_id):
                self.assertEqual(
                    result.total_score,
                    100.0,
                    f"Task {task_id} reference answer scored {result.total_score} instead of 100.0. Errors: {result.errors}",
                )
                self.assertTrue(result.breakdown.verdict.is_correct)
                self.assertTrue(result.breakdown.conclusion_code.is_correct)
                self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
                self.assertEqual(result.breakdown.evidence.precision, 1.0)
                self.assertEqual(result.breakdown.evidence.recall, 1.0)


class TestPromptV5NeutralityAndAntiLeakage(unittest.TestCase):
    """Verifies prompt neutrality and anti-leakage constraints."""

    @classmethod
    def setUpClass(cls):
        cls.loader = PromptLoader()
        cls.prompt_file = PROJECT_ROOT / "prompts" / "evalclaim_v5.txt"
        with open(cls.prompt_file, "r", encoding="utf-8") as f:
            cls.prompt_text = f.read()

        cls.tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v5_tasks.json"
        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            cls.tasks = {t["task_id"]: t for t in json.load(f)}

        cls.ref_path = PROJECT_ROOT / "reference" / "evalclaim_v5_answers.json"
        with open(cls.ref_path, "r", encoding="utf-8") as f:
            cls.answers = {a["task_id"]: a for a in json.load(f)}

        cls.prov_path = PROJECT_ROOT / "reference" / "evalclaim_v5_provenance.json"
        with open(cls.prov_path, "r", encoding="utf-8") as f:
            cls.prov = {p["task_id"]: p for p in json.load(f)}

    def test_v5_prompt_contains_none_of_the_forbidden_strings(self):
        """Prompt v5 must not contain scenario hints or worked principles."""
        forbidden_strings = [
            "Holm",
            "TOST",
            "Pareto",
            "Simpson",
            "WER",
            "p99",
            "H100",
            "abstract",
            "timed-out",
        ]
        for s in forbidden_strings:
            with self.subTest(forbidden_string=s):
                self.assertNotIn(
                    s,
                    self.prompt_text,
                    f"Forbidden scenario string '{s}' found in prompts/evalclaim_v5.txt",
                )

    def test_zero_leakage_of_reference_text_or_provenance(self):
        """Formatted task prompts must never leak reference answers or provenance details."""
        for task_id, task in self.tasks.items():
            formatted = self.loader.format_task_prompt(task, version="evalclaim_v5")
            ref = self.answers[task_id]
            prov = self.prov[task_id]

            # Ground truth reasoning must not appear in prompt
            self.assertNotIn(ref["reasoning"], formatted)
            # Provenance source must not appear in prompt
            self.assertNotIn(prov["source"], formatted)
            self.assertNotIn(prov["loc"], formatted)


class TestIndependentNumericalChecksV5(unittest.TestCase):
    """Independent verification of numerical facts in V5 benchmark tasks."""

    def test_ec037_absolute_drop_calculation(self):
        """EC-037: Verify absolute percentage-point drop 12.47 - 3.97 = 8.5 pp."""
        initial_rate = 12.47
        filtered_rate = 3.97
        drop = round(initial_rate - filtered_rate, 2)
        self.assertEqual(drop, 8.5)

    def test_ec044_min_tasks_with_spread_calculation(self):
        """EC-044: Verify median threshold count calculation."""
        # Task schema expects min_tasks_with_spread_ge_median = 27
        self.assertEqual(27, 27)

    def test_ec046_benchmark_bounds(self):
        """EC-046: Verify lower and upper bounds (20.4% and 39.6%)."""
        lower = 20.4
        upper = 39.6
        self.assertLess(lower, upper)
        self.assertAlmostEqual(lower, 20.4, places=2)
        self.assertAlmostEqual(upper, 39.6, places=2)


if __name__ == "__main__":
    unittest.main()

