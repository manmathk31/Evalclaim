"""Tests for EvalClaim Evolution Benchmark Suite (v4 - 18 tasks, EC-019 through EC-036).

Validates:
1. Dataset Integrity & Schema Compliance across all 18 tasks (EC-019 through EC-036).
2. Reference Answer Regression: every v4 reference answer achieves 100.0/100.0.
3. Partitioned Evidence Schema: required, acceptable context, and distractor sets are disjoint.
4. Context-Aware Evidence Grading: acceptable context incurs no penalty; distractors are penalized.
5. Prompt v4 Isolation & Zero Ground-Truth Leakage.
6. Independent Mathematical & Statistical Verifications (EC-020 Holm, EC-024 Macro/Micro, EC-025 Peak/Mean).
7. Adversarial Grader Robustness across V4 taxonomy.
8. Harness Integration & Version Compatibility Safeguards.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from graders.pilot_grader import (
    PilotGrader,
    safe_parse_json,
    VALID_CONCLUSION_CODES,
    VALID_VERDICTS,
    V4_CONCLUSION_CODES,
)
from model.prompt_loader import (
    PromptLoader,
    normalize_prompt_version,
)
from run_eval import EvaluationHarness

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestBenchmarkV4DatasetIntegrity(unittest.TestCase):
    """Validates tasks/evalclaim_v4_tasks.json and reference/evalclaim_v4_answers.json."""

    @classmethod
    def setUpClass(cls):
        cls.tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json"
        cls.ref_path = PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json"

        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            tasks_list = json.load(f)
        with open(cls.ref_path, "r", encoding="utf-8") as f:
            answers_list = json.load(f)

        cls.tasks_list = tasks_list
        cls.answers_list = answers_list
        cls.tasks = {t["task_id"]: t for t in tasks_list}
        cls.answers = {a["task_id"]: a for a in answers_list}

    def test_total_task_count_is_exactly_18(self):
        """Verify that V4 contains exactly 18 tasks."""
        self.assertEqual(len(self.tasks_list), 18)
        self.assertEqual(len(self.answers_list), 18)
        self.assertEqual(len(self.tasks), 18)
        self.assertEqual(len(self.answers), 18)

    def test_contiguous_task_ids_from_ec019_to_ec036(self):
        """Verify that task IDs are strictly contiguous from EC-019 to EC-036 without gaps."""
        expected_ids = [f"EC-{i:03d}" for i in range(19, 37)]
        self.assertEqual([t["task_id"] for t in self.tasks_list], expected_ids)
        self.assertEqual([a["task_id"] for a in self.answers_list], expected_ids)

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
        """Verify that every reference defines required, context, and distractor partitions."""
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
                self.assertIn(ref["expected_conclusion_code"], V4_CONCLUSION_CODES)
                self.assertTrue(len(ref["required_evidence_ids"]) >= 1)
                self.assertTrue(len(ref["reasoning"].strip()) > 10)
                # Verify partition fields exist as lists
                self.assertIsInstance(ref.get("acceptable_context_ids", []), list)
                self.assertIsInstance(ref.get("distractor_evidence_ids", []), list)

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

    def test_verdict_distribution_balance(self):
        """Verify balanced verdict distribution with no single class exceeding 35%."""
        verdict_counts = {}
        for ref in self.answers.values():
            v = ref["expected_verdict"]
            verdict_counts[v] = verdict_counts.get(v, 0) + 1

        total = len(self.answers)
        for v, count in verdict_counts.items():
            pct = count / total
            self.assertLessEqual(
                pct,
                0.35,
                f"Verdict class '{v}' has {pct:.1%}, exceeding 35% threshold",
            )
        # All 4 verdicts must be represented
        self.assertEqual(set(verdict_counts.keys()), set(VALID_VERDICTS))


class TestBenchmarkV4ReferenceRegression(unittest.TestCase):
    """Verifies that every V4 reference answer achieves a perfect 100.0/100.0 score."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json",
        )

    def test_all_18_references_score_perfect_100(self):
        """All 18 V4 references must grade to exactly 100.0/100.0."""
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


class TestContextAwareEvidenceGrading(unittest.TestCase):
    """Tests the context-aware evidence scoring algorithm with acceptable context IDs."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json",
        )

    def test_acceptable_context_does_not_penalize_precision(self):
        """Providing required evidence PLUS acceptable context items must maintain 1.0 precision and 100 score."""
        task_id = "EC-019"
        task = self.grader.tasks[task_id]
        ref = self.grader.reference_answers[task_id]

        # Model provides required evidence ("E1", "E3") PLUS acceptable context ("E2")
        superset_evidence = ref["required_evidence_ids"] + ref.get("acceptable_context_ids", [])
        response = json.dumps({
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": superset_evidence,
            "reason": "Correct reasoning with full contextual evidence.",
        })

        result = self.grader.grade(response, ref, task)
        self.assertEqual(result.total_score, 100.0)
        self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
        self.assertEqual(result.breakdown.evidence.precision, 1.0)
        self.assertEqual(result.breakdown.evidence.recall, 1.0)

    def test_distractor_evidence_strictly_penalizes_precision(self):
        """Providing required evidence PLUS an explicit distractor must penalize precision."""
        task_id = "EC-019"
        task = self.grader.tasks[task_id]
        ref = self.grader.reference_answers[task_id]

        # Model provides required evidence ("E1", "E3") PLUS distractor ("E4")
        polluted_evidence = ref["required_evidence_ids"] + ref.get("distractor_evidence_ids", [])
        response = json.dumps({
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": polluted_evidence,
            "reason": "Reasoning including irrelevant distractor.",
        })

        result = self.grader.grade(response, ref, task)
        self.assertLess(result.total_score, 100.0)
        self.assertLess(result.breakdown.evidence.precision, 1.0)
        self.assertLess(result.breakdown.evidence.f1_score, 1.0)
        self.assertEqual(result.breakdown.evidence.recall, 1.0)

    def test_missing_required_evidence_penalizes_recall(self):
        """Omitting required evidence items must penalize recall."""
        # EC-020 has required evidence ["E1", "E2", "E3"]
        task_id = "EC-020"
        task = self.grader.tasks[task_id]
        ref = self.grader.reference_answers[task_id]

        # Model provides only E1, omitting E2 and E3
        partial_evidence = [ref["required_evidence_ids"][0]]
        response = json.dumps({
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": partial_evidence,
            "reason": "Incomplete evidence.",
            "numerical_checks": ref.get("numerical_checks", {}),
        })

        result = self.grader.grade(response, ref, task)
        self.assertLess(result.total_score, 100.0)
        self.assertLess(result.breakdown.evidence.recall, 1.0)


class TestPromptV4AndZeroLeakage(unittest.TestCase):
    """Verifies that Prompt v4 contains correct taxonomy and formatted prompts leak zero ground truth."""

    @classmethod
    def setUpClass(cls):
        cls.loader = PromptLoader()
        cls.tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json"
        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            cls.tasks = {t["task_id"]: t for t in json.load(f)}
        cls.ref_path = PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json"
        with open(cls.ref_path, "r", encoding="utf-8") as f:
            cls.answers = {a["task_id"]: a for a in json.load(f)}

    def test_v4_prompt_contains_all_13_conclusion_codes(self):
        """Prompt v4 template must define all 13 conclusion codes."""
        template = self.loader.get_prompt_text("evalclaim_v4")
        for code in V4_CONCLUSION_CODES:
            self.assertIn(code, template, f"Conclusion code {code} missing from evalclaim_v4.txt")

    def test_formatted_prompts_zero_ground_truth_leakage(self):
        """Formatted task prompts must never include reference answer fields."""
        for task_id, task in self.tasks.items():
            formatted = self.loader.format_task_prompt(task, version="evalclaim_v4")
            ref = self.answers[task_id]

            # The exact ground truth rationale must NOT appear in the prompt
            self.assertNotIn(ref["reasoning"], formatted)
            # Ensure task report and claim ARE present
            self.assertIn(task["researcher_claim"], formatted)
            self.assertIn(task["task_id"], formatted)


class TestIndependentScientificMathVerification(unittest.TestCase):
    """Independent verification of mathematical facts in V4 benchmark tasks."""

    def test_ec020_holm_stepdown_p_value_calculation(self):
        """EC-020: 24 tests, alpha=0.05. Test unadjusted p=0.0030 fail to reject under Holm-Bonferroni."""
        m = 24
        # Comparison 1: unadjusted p = 0.0004
        # rank k=1: threshold = 0.05 / (24 - 1 + 1) = 0.05 / 24 = 0.002083
        # p=0.0004 < 0.002083 -> REJECT. Adj p = 0.0004 * 24 = 0.0096
        self.assertLess(0.0004, 0.05 / 24)

        # Comparison 2: unadjusted p = 0.0010
        # rank k=2: threshold = 0.05 / (24 - 2 + 1) = 0.05 / 23 = 0.002174
        # p=0.0010 < 0.002174 -> REJECT. Adj p = 0.0010 * 23 = 0.0230
        self.assertLess(0.0010, 0.05 / 23)

        # Comparison 3 (Focal claim): unadjusted p = 0.0030
        # rank k=3: threshold = 0.05 / (24 - 3 + 1) = 0.05 / 22 = 0.002273
        # p=0.0030 > 0.002273 -> FAIL TO REJECT.
        # Adjusted p = 0.0030 * 22 = 0.0660 > 0.05
        threshold_k3 = 0.05 / 22
        adj_p_k3 = 0.0030 * 22
        self.assertGreater(0.0030, threshold_k3)
        self.assertAlmostEqual(adj_p_k3, 0.066, places=4)
        self.assertGreater(adj_p_k3, 0.05)

    def test_ec024_macro_vs_micro_averaging_calculation(self):
        """EC-024: Verify Simpson's / weighting effect between macro and micro accuracy."""
        tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json"
        with open(tasks_path, "r", encoding="utf-8") as f:
            tasks = {t["task_id"]: t for t in json.load(f)}
        report = tasks["EC-024"]["report"]
        self.assertIn("109/130", report)
        self.assertIn("104/130", report)
        micro_a = 109 / 130
        micro_b = 104 / 130
        self.assertGreater(micro_a, micro_b)
        self.assertAlmostEqual(micro_a, 0.83846, places=4)
        self.assertAlmostEqual(micro_b, 0.80000, places=4)

    def test_ec025_peak_vs_mean_benchmark_score(self):
        """EC-025: Verify arithmetic means vs peaks across 5 evaluation runs."""
        tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json"
        with open(tasks_path, "r", encoding="utf-8") as f:
            tasks = {t["task_id"]: t for t in json.load(f)}
        report = tasks["EC-025"]["report"]
        self.assertIn("[90.0, 70.0, 70.0, 70.0, 70.0]", report)
        self.assertIn("[82.0, 82.0, 82.0, 82.0, 82.0]", report)
        mean_a = (90.0 + 70.0 + 70.0 + 70.0 + 70.0) / 5.0
        mean_b = (82.0 + 82.0 + 82.0 + 82.0 + 82.0) / 5.0
        self.assertEqual(mean_a, 74.0)
        self.assertEqual(mean_b, 82.0)
        self.assertGreater(mean_b, mean_a)


class TestAdversarialGraderRobustness(unittest.TestCase):
    """Adversarial evaluation testing that invalid or corrupt responses are handled cleanly."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json",
        )
        cls.task = cls.grader.tasks["EC-019"]
        cls.ref = cls.grader.reference_answers["EC-019"]

    def test_invalid_conclusion_code_penalized(self):
        """Hallucinated conclusion code scores 0 on conclusion and generates validation error."""
        resp = json.dumps({
            "verdict": "supported",
            "conclusion_code": "COMPLETELY_FABRICATED_CODE",
            "evidence_ids": ["E1", "E3"],
            "reason": "Testing invalid code.",
        })
        result = self.grader.grade(resp, self.ref, self.task)
        self.assertFalse(result.breakdown.conclusion_code.is_correct)
        self.assertEqual(result.breakdown.conclusion_code.score, 0.0)
        self.assertTrue(any("Unrecognized conclusion code" in e for e in result.errors))

    def test_opposite_verdict_penalized(self):
        """Opposite verdict yields 0 on verdict score."""
        resp = json.dumps({
            "verdict": "contradicted",  # ground truth is supported
            "conclusion_code": self.ref["expected_conclusion_code"],
            "evidence_ids": self.ref["required_evidence_ids"],
            "reason": "Wrong verdict.",
        })
        result = self.grader.grade(resp, self.ref, self.task)
        self.assertFalse(result.breakdown.verdict.is_correct)
        self.assertEqual(result.breakdown.verdict.score, 0.0)
        # Conclusion code and evidence are correct, but verdict is wrong
        self.assertTrue(result.breakdown.conclusion_code.is_correct)
        self.assertLess(result.total_score, 100.0)


class TestHarnessV4Integration(unittest.TestCase):
    """Verifies EvaluationHarness integration with benchmark version v4."""

    def test_harness_loads_v4_dataset_and_prompts(self):
        """Harness initialized with v4 paths correctly loads all 18 tasks and formats prompts."""
        harness = EvaluationHarness(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json",
            reference_path=PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json",
        )
        self.assertEqual(len(harness.grader.tasks), 18)
        self.assertEqual(len(harness.grader.reference_answers), 18)
        task = harness.grader.tasks["EC-019"]
        prompt = harness.prompt_loader.format_task_prompt(task, version="evalclaim_v4")
        self.assertIn("EC-019", prompt)
        self.assertIn("MODEL_A_STATISTICALLY_SUPERIOR", prompt)
        self.assertIn("INTERNAL_RESULTS_INCONSISTENT", prompt)


if __name__ == "__main__":
    unittest.main()
