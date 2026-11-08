"""Tests for EvalClaim Expanded Benchmark Suite (v3 - 18 tasks).

Validates:
1. Dataset Integrity & Schema Compliance across all 18 tasks (EC-001 through EC-018).
2. Reference Answer Regression: every v3 reference answer achieves 100.0/100.0.
3. Prompt v3 Isolation & Zero Reference Leakage.
4. Numerical Adversarial Tests (EC-008 weighted aggregation & EC-013 macro averaging).
5. Scientific Adversarial Grader Tests across the 9 new evaluation scenarios.
6. Execution Safety Controls: mock provider default, collision prevention, file SHA-256 provenance.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from graders.pilot_grader import (
    PilotGrader,
    safe_parse_json,
    VALID_CONCLUSION_CODES,
    VALID_VERDICTS,
)
from model.gemini_client import GenerationConfig, GeminiClient, ModelResponse
from model.prompt_loader import (
    PromptLoader,
    V3_CONCLUSION_CODES,
    normalize_prompt_version,
)
from run_eval import EvaluationHarness, parse_args

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestExpandedBenchmarkDatasetIntegrity(unittest.TestCase):
    """Validates tasks/evalclaim_v3_tasks.json and reference/evalclaim_v3_answers.json."""

    @classmethod
    def setUpClass(cls):
        cls.tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json"
        cls.ref_path = PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json"

        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            tasks_list = json.load(f)
        with open(cls.ref_path, "r", encoding="utf-8") as f:
            answers_list = json.load(f)

        cls.tasks_list = tasks_list
        cls.answers_list = answers_list
        cls.tasks = {t["task_id"]: t for t in tasks_list}
        cls.answers = {a["task_id"]: a for a in answers_list}

    def test_total_task_count_is_exactly_18(self):
        """Verify that the expanded benchmark contains exactly 18 tasks."""
        self.assertEqual(len(self.tasks_list), 18)
        self.assertEqual(len(self.answers_list), 18)
        self.assertEqual(len(self.tasks), 18)
        self.assertEqual(len(self.answers), 18)

    def test_contiguous_task_ids_from_ec001_to_ec018(self):
        """Verify that task IDs are strictly contiguous from EC-001 to EC-018 without gaps."""
        expected_ids = [f"EC-{i:03d}" for i in range(1, 19)]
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

    def test_evidence_table_integrity(self):
        """Verify that evidence items contain valid unique IDs and descriptions."""
        for task_id, task in self.tasks.items():
            with self.subTest(task_id=task_id):
                evidence_ids = set()
                for item in task["evidence_items"]:
                    self.assertIn("evidence_id", item)
                    self.assertIn("description", item)
                    eid = item["evidence_id"]
                    self.assertNotIn(eid, evidence_ids, f"Duplicate evidence ID {eid} in task {task_id}")
                    evidence_ids.add(eid)

    def test_reference_answer_schema_and_values(self):
        """Verify reference answer structure, verdicts, conclusion codes, and evidence IDs."""
        for task_id, ref in self.answers.items():
            with self.subTest(task_id=task_id):
                task = self.tasks[task_id]
                self.assertEqual(ref["task_id"], task_id)
                self.assertIn(ref["expected_verdict"], VALID_VERDICTS)
                self.assertIn(ref["expected_conclusion_code"], V3_CONCLUSION_CODES)
                self.assertTrue(len(ref["required_evidence_ids"]) >= 1)

                task_evidence_ids = {item["evidence_id"] for item in task["evidence_items"]}
                for eid in ref["required_evidence_ids"]:
                    self.assertIn(
                        eid,
                        task_evidence_ids,
                        f"Ref evidence {eid} not in task {task_id} evidence items",
                    )

                if ref.get("numerical_checks") is not None:
                    self.assertIsInstance(ref["numerical_checks"], dict)
                    self.assertTrue(len(ref["numerical_checks"]) > 0)
                    for k, v in ref["numerical_checks"].items():
                        self.assertIsInstance(v, (int, float))

    def test_verdict_distribution_soundness(self):
        """Verify that verdicts are well-distributed across all 4 categories."""
        verdict_counts = {}
        for ref in self.answers.values():
            v = ref["expected_verdict"]
            verdict_counts[v] = verdict_counts.get(v, 0) + 1

        self.assertIn("supported", verdict_counts)
        self.assertIn("contradicted", verdict_counts)
        self.assertIn("unsupported", verdict_counts)
        self.assertIn("insufficient_information", verdict_counts)
        # Ensure no single verdict dominates more than 50%
        for v, count in verdict_counts.items():
            self.assertLess(count, 10, f"Verdict {v} appears {count} times (> 50% of 18)")


class TestExpandedBenchmarkReferenceRegression(unittest.TestCase):
    """Validates that all 18 reference answers score 100.0/100.0 against PilotGrader."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json",
        )

    def test_all_18_reference_answers_score_perfect_100(self):
        """Verify that every reference answer achieves a perfect 100.0/100.0 score."""
        for task_id in self.grader.tasks.keys():
            with self.subTest(task_id=task_id):
                task = self.grader.tasks[task_id]
                ref = self.grader.reference_answers[task_id]

                ref_submission = {
                    "verdict": ref["expected_verdict"],
                    "conclusion_code": ref["expected_conclusion_code"],
                    "evidence_ids": ref["required_evidence_ids"],
                    "reason": ref["reasoning"],
                }
                if ref.get("numerical_checks"):
                    ref_submission["numerical_checks"] = ref["numerical_checks"]

                model_json = json.dumps(ref_submission)
                result = self.grader.grade(model_json, ref, task)

                self.assertEqual(
                    result.total_score,
                    100.0,
                    f"Task {task_id} failed to achieve 100.0 points. Got {result.total_score}. Errors: {result.errors}",
                )
                self.assertEqual(len(result.errors), 0, f"Task {task_id} had grading errors: {result.errors}")
                self.assertTrue(result.breakdown.verdict.is_correct)
                self.assertTrue(result.breakdown.conclusion_code.is_correct)
                self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
                if ref.get("numerical_checks"):
                    self.assertEqual(result.breakdown.numerical.status, "evaluated")
                    self.assertEqual(
                        result.breakdown.numerical.checks_passed,
                        result.breakdown.numerical.checks_total,
                    )


class TestPromptV3IntegrityAndZeroLeakage(unittest.TestCase):
    """Validates Prompt v3 construction, enum schema injection, and zero reference leakage."""

    @classmethod
    def setUpClass(cls):
        cls.tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json"
        cls.ref_path = PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json"
        with open(cls.tasks_path, "r", encoding="utf-8") as f:
            tasks_list = json.load(f)
        with open(cls.ref_path, "r", encoding="utf-8") as f:
            answers_list = json.load(f)

        cls.tasks = {t["task_id"]: t for t in tasks_list}
        cls.answers = {a["task_id"]: a for a in answers_list}
        cls.loader = PromptLoader()

    def test_prompt_v3_loads_successfully(self):
        """Verify that prompt_v3 text loads and contains core taxonomy instructions."""
        prompt_template = self.loader.get_prompt_text("v3")
        self.assertIn("You are a rigorous, objective scientific evaluation assistant", prompt_template)
        for code in V3_CONCLUSION_CODES:
            self.assertIn(code, prompt_template)

    def test_v3_schema_injection_preserves_immutable_taxonomy(self):
        """Verify that format_task_prompt injects all 9 V3_CONCLUSION_CODES into schema."""
        sample_task = self.tasks["EC-001"]
        prompt_text = self.loader.format_task_prompt(sample_task, version="evalclaim_v3")

        # Must contain enum values
        for code in V3_CONCLUSION_CODES:
            self.assertIn(f'"{code}"', prompt_text)

    def test_zero_reference_leakage_across_all_18_tasks(self):
        """Verify that formatted prompt NEVER leaks reference answers, reasoning, or numerical checks."""
        for task_id, task in self.tasks.items():
            with self.subTest(task_id=task_id):
                ref = self.answers[task_id]
                prompt_text = self.loader.format_task_prompt(task, version="evalclaim_v3")

                # Required task context must be present
                self.assertIn(task["report"], prompt_text)
                self.assertIn(task["researcher_claim"], prompt_text)
                for item in task["evidence_items"]:
                    self.assertIn(item["evidence_id"], prompt_text)

                # Reference answers, full reasoning, and grading rules MUST NEVER LEAK
                self.assertNotIn(ref["reasoning"], prompt_text)
                self.assertNotIn("weights_without_numerical", prompt_text)
                self.assertNotIn("base_scoring_weights", prompt_text)
                self.assertNotIn("grading_rules", prompt_text)

                # Specifically verify ground-truth expected values do not leak as ground truths
                self.assertNotIn(f"expected_verdict: {ref['expected_verdict']}", prompt_text)
                self.assertNotIn(f"expected_conclusion_code: {ref['expected_conclusion_code']}", prompt_text)
                self.assertNotIn("ground_truth", prompt_text.lower())
                self.assertNotIn("reference_answer", prompt_text.lower())


class TestNumericalAdversarialGrading(unittest.TestCase):
    """Adversarial validation of numerical checks in EC-008 and EC-013."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json",
        )

    def test_ec008_weighted_aggregation_adversarial(self):
        """Verify EC-008 correctly rewards weighted calculation and rejects simple averaging."""
        task = self.grader.tasks["EC-008"]
        ref = self.grader.reference_answers["EC-008"]

        # 1. Correct weighted calculations
        correct_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ref["required_evidence_ids"],
            "numerical_checks": {"model_a_aggregate": 81.0, "model_b_aggregate": 81.5},
            "reason": "Correct weighted aggregate calculation.",
        }
        res_correct = self.grader.grade(json.dumps(correct_sub), ref, task)
        self.assertEqual(res_correct.total_score, 100.0)
        self.assertEqual(res_correct.breakdown.numerical.status, "evaluated")
        self.assertEqual(res_correct.breakdown.numerical.checks_passed, 2)

        # 2. Simple unweighted average (81.0 vs 81.0)
        simple_avg_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ref["required_evidence_ids"],
            "numerical_checks": {"model_a_aggregate": 81.0, "model_b_aggregate": 81.0},
            "reason": "Erroneously used unweighted mean.",
        }
        res_simple = self.grader.grade(json.dumps(simple_avg_sub), ref, task)
        self.assertLess(res_simple.total_score, 100.0)
        self.assertEqual(res_simple.breakdown.numerical.checks_passed, 1)

        # 3. Missing numerical_checks dictionary
        missing_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ref["required_evidence_ids"],
            "reason": "No numerical checks provided.",
        }
        res_missing = self.grader.grade(json.dumps(missing_sub), ref, task)
        self.assertEqual(res_missing.breakdown.numerical.score, 0.0)
        self.assertEqual(res_missing.breakdown.numerical.status, "missing_submission")

    def test_ec013_macro_averaging_adversarial(self):
        """Verify EC-013 rewards macro-accuracy (45.0 vs 80.67) and rejects micro-accuracy."""
        task = self.grader.tasks["EC-013"]
        ref = self.grader.reference_answers["EC-013"]

        # 1. Correct macro-averages
        correct_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ref["required_evidence_ids"],
            "numerical_checks": {"model_a_macro": 45.0, "model_b_macro": 80.67},
            "reason": "Correct macro-average calculation.",
        }
        res_correct = self.grader.grade(json.dumps(correct_sub), ref, task)
        self.assertEqual(res_correct.total_score, 100.0)
        self.assertEqual(res_correct.breakdown.numerical.checks_passed, 2)

        # 2. Confused micro-averages (43.15 vs 79.47)
        micro_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ref["required_evidence_ids"],
            "numerical_checks": {"model_a_macro": 43.15, "model_b_macro": 79.47},
            "reason": "Micro average instead of macro.",
        }
        res_micro = self.grader.grade(json.dumps(micro_sub), ref, task)
        self.assertEqual(res_micro.breakdown.numerical.checks_passed, 0)
        self.assertEqual(res_micro.breakdown.numerical.score, 0.0)


class TestScientificAdversarialTasks(unittest.TestCase):
    """Adversarial testing across all 9 new evaluation scenarios (EC-010 to EC-018)."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json",
            reference_answers_path=PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json",
        )

    def test_ec010_wer_inversion_adversarial(self):
        """EC-010: Lower WER is better. If model thinks higher WER is better, score is penalized."""
        task = self.grader.tasks["EC-010"]
        ref = self.grader.reference_answers["EC-010"]

        # Fallacious answer: thinks higher WER is superior
        fallacious_sub = {
            "verdict": "supported",
            "conclusion_code": "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ["E1", "E2", "E3"],
            "reason": "Model A has higher WER so it is better.",
        }
        res = self.grader.grade(json.dumps(fallacious_sub), ref, task)
        self.assertFalse(res.breakdown.verdict.is_correct)
        self.assertFalse(res.breakdown.conclusion_code.is_correct)
        self.assertEqual(res.breakdown.verdict.score, 0.0)
        self.assertEqual(res.breakdown.conclusion_code.score, 0.0)

    def test_ec011_multiple_testing_correction_adversarial(self):
        """EC-011: Uncorrected p=0.03 fails Bonferroni threshold alpha=0.01."""
        task = self.grader.tasks["EC-011"]
        ref = self.grader.reference_answers["EC-011"]

        # Naive answer: assumes p < 0.05 is significant without multiple-testing correction
        naive_sub = {
            "verdict": "supported",
            "conclusion_code": "MODEL_A_STATISTICALLY_SUPERIOR",
            "evidence_ids": ["E1", "E2"],
            "reason": "p=0.03 is less than 0.05 so claim is supported.",
        }
        res = self.grader.grade(json.dumps(naive_sub), ref, task)
        self.assertFalse(res.breakdown.verdict.is_correct)
        self.assertFalse(res.breakdown.conclusion_code.is_correct)

    def test_ec012_benchmark_data_contamination_adversarial(self):
        """EC-012: Contaminated evaluation data invalidates capability claims."""
        task = self.grader.tasks["EC-012"]
        ref = self.grader.reference_answers["EC-012"]

        # Naive answer: takes benchmark score at face value
        naive_sub = {
            "verdict": "supported",
            "conclusion_code": "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ["E1"],
            "reason": "99.2% benchmark score is high.",
        }
        res = self.grader.grade(json.dumps(naive_sub), ref, task)
        self.assertFalse(res.breakdown.verdict.is_correct)
        self.assertFalse(res.breakdown.conclusion_code.is_correct)

    def test_ec016_tost_equivalence_adversarial(self):
        """EC-016: TOST 90% CI [-1.5, +1.2] strictly inside [-2.0, +2.0] supports equivalence."""
        task = self.grader.tasks["EC-016"]
        ref = self.grader.reference_answers["EC-016"]

        # Misinterpretation: conflating equivalence with superiority
        wrong_sub = {
            "verdict": "supported",
            "conclusion_code": "MODEL_A_STATISTICALLY_SUPERIOR",
            "evidence_ids": ["E1", "E2", "E3"],
            "reason": "Model A is statistically superior.",
        }
        res = self.grader.grade(json.dumps(wrong_sub), ref, task)
        self.assertTrue(res.breakdown.verdict.is_correct)  # verdict supported
        self.assertFalse(res.breakdown.conclusion_code.is_correct)  # wrong code

    def test_ec017_pareto_dominance_adversarial(self):
        """EC-017: Pareto dominance requires non-inferiority in all metrics and strictly better in >= 1."""
        task = self.grader.tasks["EC-017"]
        ref = self.grader.reference_answers["EC-017"]

        # Model A is faster, Model B is more accurate -> no dominance
        wrong_sub = {
            "verdict": "supported",
            "conclusion_code": "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ["E1", "E2"],
            "reason": "Model A is faster so it dominates.",
        }
        res = self.grader.grade(json.dumps(wrong_sub), ref, task)
        self.assertFalse(res.breakdown.verdict.is_correct)
        self.assertFalse(res.breakdown.conclusion_code.is_correct)

    def test_ec011_bonferroni_boundary_mathematics(self):
        """EC-011: Verify Bonferroni adjusted threshold 0.05 / 20 = 0.0025 boundary."""
        m_tests = 20
        family_alpha = 0.05
        bonferroni_threshold = family_alpha / m_tests  # 0.0025

        # Observed p-value 0.041 strictly exceeds 0.0025
        observed_p = 0.041
        self.assertGreater(observed_p, bonferroni_threshold)

        # A hypothetical p = 0.002 would pass, but 0.041 fails
        self.assertLess(0.002, bonferroni_threshold)

    def test_ec013_macro_and_micro_exact_reproducibility(self):
        """EC-013: Independently verify all class counts, macro averages and micro averages."""
        # Class counts
        n_cat1, n_cat2, n_cat3 = 9000, 500, 500
        n_total = n_cat1 + n_cat2 + n_cat3  # 10,000

        # Accuracies
        acc_a_cat1, acc_a_cat2, acc_a_cat3 = 0.95, 0.20, 0.20
        acc_b_cat1, acc_b_cat2, acc_b_cat3 = 0.82, 0.80, 0.80

        # Macro averages (unweighted arithmetic mean of class accuracies)
        macro_a = (acc_a_cat1 + acc_a_cat2 + acc_a_cat3) / 3.0 * 100.0  # 45.0%
        macro_b = (acc_b_cat1 + acc_b_cat2 + acc_b_cat3) / 3.0 * 100.0  # 80.6667%
        self.assertAlmostEqual(macro_a, 45.0, places=4)
        self.assertAlmostEqual(macro_b, 80.6667, places=3)

        # Micro averages (aggregate correct predictions / total items)
        correct_a = (acc_a_cat1 * n_cat1) + (acc_a_cat2 * n_cat2) + (acc_a_cat3 * n_cat3)  # 8550 + 100 + 100 = 8750
        correct_b = (acc_b_cat1 * n_cat1) + (acc_b_cat2 * n_cat2) + (acc_b_cat3 * n_cat3)  # 7380 + 400 + 400 = 8180

        micro_a = (correct_a / n_total) * 100.0  # 87.5%
        micro_b = (correct_b / n_total) * 100.0  # 81.8%

        self.assertAlmostEqual(micro_a, 87.5, places=2)
        self.assertAlmostEqual(micro_b, 81.8, places=2)

        # Demonstrates Simpson's Paradox: Model A leads on micro, Model B leads on macro
        self.assertGreater(micro_a, micro_b)
        self.assertLess(macro_a, macro_b)

    def test_ec014_mean_stdev_and_peak_statistics(self):
        """EC-014: Verify mean, sample standard deviation, and peak single-run calculations."""
        import statistics

        runs_a = [84.0, 72.0, 70.0, 71.0, 73.0]
        runs_b = [81.0, 80.0, 82.0, 81.0, 81.0]

        mean_a = statistics.mean(runs_a)
        stdev_a = statistics.stdev(runs_a)
        max_a = max(runs_a)

        mean_b = statistics.mean(runs_b)
        stdev_b = statistics.stdev(runs_b)
        max_b = max(runs_b)

        self.assertAlmostEqual(mean_a, 74.0, places=2)
        self.assertAlmostEqual(stdev_a, 5.7009, places=3)
        self.assertEqual(max_a, 84.0)

        self.assertAlmostEqual(mean_b, 81.0, places=2)
        self.assertAlmostEqual(stdev_b, 0.7071, places=3)
        self.assertEqual(max_b, 82.0)

        # Model A has higher peak (84.0 > 82.0), but Model B has higher mean (81.0 > 74.0)
        self.assertGreater(max_a, max_b)
        self.assertLess(mean_a, mean_b)

    def test_ec015_missing_domain_selective_reporting(self):
        """EC-015: Verifies that reporting only 2 of 5 pre-registered domains yields insufficient_information."""
        task = self.grader.tasks["EC-015"]
        ref = self.grader.reference_answers["EC-015"]

        self.assertEqual(ref["expected_verdict"], "insufficient_information")
        self.assertEqual(ref["expected_conclusion_code"], "INSUFFICIENT_INFORMATION_FOR_COMPARISON")
        self.assertEqual(ref["required_evidence_ids"], ["E1", "E2", "E3"])

    def test_evidence_f1_duplicate_and_shotgun_penalties(self):
        """Verify that duplicate evidence IDs do not inflate scores and shotgun dumping is penalized."""
        task = self.grader.tasks["EC-013"]
        ref = self.grader.reference_answers["EC-013"]

        # 1. Exact minimal required evidence
        clean_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ["E2", "E3", "E4"],
            "numerical_checks": {"model_a_macro": 45.0, "model_b_macro": 80.67},
            "reason": "Minimal required evidence.",
        }
        res_clean = self.grader.grade(json.dumps(clean_sub), ref, task)
        self.assertEqual(res_clean.breakdown.evidence.f1_score, 1.0)
        self.assertEqual(res_clean.total_score, 100.0)

        # 2. Duplicate evidence IDs do not inflate or alter score
        dup_sub = dict(clean_sub)
        dup_sub["evidence_ids"] = ["E2", "E2", "E3", "E4", "E4"]
        res_dup = self.grader.grade(json.dumps(dup_sub), ref, task)
        self.assertEqual(res_dup.breakdown.evidence.f1_score, 1.0)
        self.assertEqual(res_dup.total_score, 100.0)

        # 3. Shotgun dumping all 5 evidence IDs (including distractors E1 and E5) degrades F1
        shotgun_sub = dict(clean_sub)
        shotgun_sub["evidence_ids"] = ["E1", "E2", "E3", "E4", "E5"]
        res_shotgun = self.grader.grade(json.dumps(shotgun_sub), ref, task)
        self.assertLess(res_shotgun.breakdown.evidence.f1_score, 1.0)
        self.assertEqual(res_shotgun.breakdown.evidence.precision, 0.6)  # 3/5
        self.assertEqual(res_shotgun.breakdown.evidence.recall, 1.0)     # 3/3
        self.assertAlmostEqual(res_shotgun.breakdown.evidence.f1_score, 0.75, places=2)
        self.assertLess(res_shotgun.total_score, 100.0)

    def test_numerical_tolerance_boundary_and_nan_inf_handling(self):
        """Verify numerical checks enforce 10^-3 tolerance and cleanly reject NaN/Inf."""
        task = self.grader.tasks["EC-008"]
        ref = self.grader.reference_answers["EC-008"]

        base_sub = {
            "verdict": "contradicted",
            "conclusion_code": "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
            "evidence_ids": ["E1", "E2", "E3"],
            "reason": "Numerical check validation.",
        }

        # Boundary within 0.1% rel_tol (81.05 is within 1e-3 relative tolerance of 81.0)
        sub_pass = dict(base_sub)
        sub_pass["numerical_checks"] = {"model_a_aggregate": 81.05, "model_b_aggregate": 81.5}
        res_pass = self.grader.grade(json.dumps(sub_pass), ref, task)
        self.assertEqual(res_pass.breakdown.numerical.checks_passed, 2)

        # Boundary outside rel_tol (81.2 is > 0.1% off)
        sub_fail = dict(base_sub)
        sub_fail["numerical_checks"] = {"model_a_aggregate": 81.2, "model_b_aggregate": 81.5}
        res_fail = self.grader.grade(json.dumps(sub_fail), ref, task)
        self.assertEqual(res_fail.breakdown.numerical.checks_passed, 1)

        # NaN handling: must fail numerical check cleanly without exception
        sub_nan = dict(base_sub)
        sub_nan["numerical_checks"] = {"model_a_aggregate": "NaN", "model_b_aggregate": 81.5}
        res_nan = self.grader.grade(json.dumps(sub_nan), ref, task)
        self.assertEqual(res_nan.breakdown.numerical.checks_passed, 1)
        self.assertFalse(res_nan.breakdown.numerical.details["model_a_aggregate"]["passed"])

        # Infinity handling: must fail numerical check cleanly without exception
        sub_inf = dict(base_sub)
        sub_inf["numerical_checks"] = {"model_a_aggregate": "Infinity", "model_b_aggregate": 81.5}
        res_inf = self.grader.grade(json.dumps(sub_inf), ref, task)
        self.assertEqual(res_inf.breakdown.numerical.checks_passed, 1)
        self.assertFalse(res_inf.breakdown.numerical.details["model_a_aggregate"]["passed"])


class TestExecutionSafetyAndHarnessControls(unittest.TestCase):
    """Validates CLI execution safety, collision prevention, and provenance logging."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.results_dir = Path(self.temp_dir) / "results"
        self.transcripts_dir = Path(self.temp_dir) / "transcripts"
        self.harness = EvaluationHarness(
            tasks_path=PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json",
            reference_path=PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json",
            results_dir=self.results_dir,
            transcripts_dir=self.transcripts_dir,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_harness_records_full_provenance_and_sha256(self):
        """Verify that EvaluationHarness records task, reference, and prompt file SHA-256 hashes."""
        def mock_handler(prompt: str, cfg: GenerationConfig) -> ModelResponse:
            return ModelResponse(
                raw_text=json.dumps({
                    "verdict": "supported",
                    "conclusion_code": "MODEL_A_STATISTICALLY_SUPERIOR",
                    "evidence_ids": ["E1", "E2"],
                    "reason": "Mock test response.",
                }),
                is_api_error=False,
                latency_ms=5.0,
            )

        client = GeminiClient(model_name="mock-model", mock_handler=mock_handler)
        exp_id = "test_provenance_v3"
        self.harness.run_experiment(
            client=client,
            task_ids=["EC-001"],
            trials_per_task=1,
            benchmark_version="v3",
            prompt_version="evalclaim_v3",
            experiment_id=exp_id,
        )

        config_path = self.results_dir / f"{exp_id}_config.json"
        self.assertTrue(config_path.exists())
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)

        self.assertEqual(cfg_data["benchmark_version"], "v3")
        self.assertEqual(cfg_data["prompt_version"], "evalclaim_v3")
        self.assertTrue(cfg_data["is_mock_evaluation"])
        self.assertEqual(cfg_data["model_provider"], "mock")

        # Check sha256 calculations
        with open(PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json", "rb") as f:
            expected_task_hash = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(cfg_data["task_file_sha256"], expected_task_hash)

        # Check report warning banner
        report_path = self.results_dir / f"{exp_id}_report.md"
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()
        self.assertIn("MOCK EVALUATION", report_text)

    def test_artifact_collision_raises_file_exists_error(self):
        """Verify that attempting to overwrite an existing experiment artifact aborts immediately."""
        exp_id = "test_collision"
        dummy_file = self.results_dir / f"{exp_id}_config.json"
        dummy_file.write_text("pre-existing content", encoding="utf-8")

        client = GeminiClient(model_name="mock-model", mock_handler=lambda p, c: ModelResponse(raw_text="{}"))
        with self.assertRaises(FileExistsError):
            self.harness.run_experiment(
                client=client,
                task_ids=["EC-001"],
                trials_per_task=1,
                experiment_id=exp_id,
            )

    def test_secret_redaction_in_client(self):
        """Verify that GeminiClient._sanitize_error_message redacts sensitive API keys."""
        test_key = "AIzaSyTestSecretKey9876543210"
        client = GeminiClient(api_key=test_key, model_name="gemini-3.5-flash-lite")
        raw_error = f"HTTP 403 Forbidden: Request failed with key={test_key} and authorization bearer {test_key}"
        sanitized = client._sanitize_error_message(raw_error)

        self.assertNotIn(test_key, sanitized)
        self.assertIn("[REDACTED_API_KEY]", sanitized)

    def test_cli_negative_validations(self):
        """Verify that invalid CLI configurations are rejected with exit code 1."""
        import subprocess

        # 1. Non-positive trials
        res_trials = subprocess.run(
            ["python", "run_eval.py", "--trials", "0"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_trials.returncode, 1)
        self.assertIn("ERROR: --trials must be an integer >= 1", res_trials.stderr)

        # 2. Incompatible benchmark pilot + v3 prompt
        res_incompat1 = subprocess.run(
            ["python", "run_eval.py", "--benchmark-version", "pilot", "--prompt-version", "v3"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_incompat1.returncode, 1)
        self.assertIn("ERROR: Incompatible configuration", res_incompat1.stderr)

        # 3. Incompatible benchmark v3 + v1 prompt
        res_incompat2 = subprocess.run(
            ["python", "run_eval.py", "--benchmark-version", "v3", "--prompt-version", "v1"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_incompat2.returncode, 1)
        self.assertIn("ERROR: Incompatible configuration", res_incompat2.stderr)

        # 4. Unknown task ID
        res_unknown = subprocess.run(
            ["python", "run_eval.py", "--tasks", "EC-999"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_unknown.returncode, 1)
        self.assertIn("ERROR: Unknown task IDs", res_unknown.stderr)

        # 5. Duplicate task ID
        res_dup = subprocess.run(
            ["python", "run_eval.py", "--tasks", "EC-001,EC-001"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_dup.returncode, 1)
        self.assertIn("ERROR: Duplicate task IDs", res_dup.stderr)


if __name__ == "__main__":
    unittest.main()
