"""Automated tests for EvalClaim Pilot Grader and Pilot Benchmark.

Covers:
- Correct reference response gets full marks (100 pts)
- Wrong verdict loses verdict points
- Wrong conclusion code loses conclusion points
- Missing required evidence loses evidence points
- Irrelevant evidence is penalized via set-based F1 precision degradation
- Incorrect numerical calculation loses numerical points
- Malformed JSON is handled safely without exceptions
- Missing required JSON fields are handled safely
- EC-009 is verified as a descriptive claim, not statistical significance
- Adversarial tests: shotgun evidence dumping, markdown fencing, casing, partial numericals
- Mathematical integrity of EC-008 weighted aggregates
- Cross-validation between pilot_tasks.json and pilot_answers.json
"""

import math
import sys
from pathlib import Path
import unittest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graders.pilot_grader import (
    BASE_SUM_NON_NUMERICAL,
    BASE_WEIGHT_CONCLUSION,
    BASE_WEIGHT_EVIDENCE,
    BASE_WEIGHT_NUMERICAL,
    BASE_WEIGHT_VERDICT,
    TOTAL_MAX_SCORE,
    PilotGrader,
    compute_component_weights,
    grade_submission,
    load_grading_rules,
    load_reference_answers,
    load_tasks,
    safe_parse_json,
)


class TestPilotGrader(unittest.TestCase):
    """Test suite for pilot benchmark grading logic."""

    @classmethod
    def setUpClass(cls):
        cls.grader = PilotGrader()
        cls.tasks = cls.grader.tasks
        cls.reference_answers = cls.grader.reference_answers
        cls.grading_rules = cls.grader.grading_rules

    def test_all_reference_responses_get_full_marks(self):
        """Verify that a perfect submission for each of the 9 tasks achieves 100.0 points."""
        self.assertEqual(len(self.tasks), 9, "Must have exactly 9 pilot tasks")
        self.assertEqual(len(self.reference_answers), 9, "Must have exactly 9 reference answers")

        for task_id, ref in self.reference_answers.items():
            submission = {
                "verdict": ref["expected_verdict"],
                "conclusion_code": ref["expected_conclusion_code"],
                "evidence_ids": list(ref["required_evidence_ids"]),
                "reason": "Exemplary justification matching experimental evidence.",
            }
            if ref.get("numerical_checks"):
                submission["numerical_checks"] = dict(ref["numerical_checks"])

            result = self.grader.grade(submission, ref, self.tasks.get(task_id))

            self.assertTrue(result.is_valid_json, f"Task {task_id} failed JSON validity check")
            self.assertAlmostEqual(
                result.total_score,
                100.0,
                places=2,
                msg=f"Task {task_id} perfect response did not score 100.0 (got {result.total_score})",
            )
            self.assertEqual(result.percentage, 100.0)
            self.assertTrue(result.breakdown.verdict.is_correct)
            self.assertTrue(result.breakdown.conclusion_code.is_correct)
            self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
            self.assertEqual(result.breakdown.evidence.missing_evidence, [])
            self.assertEqual(result.breakdown.evidence.spurious_evidence, [])

    def test_wrong_verdict_loses_verdict_points(self):
        """Verify that an incorrect verdict awards 0 verdict points while other correct components score."""
        ref = self.reference_answers["EC-001"]  # expected: supported
        submission = {
            "verdict": "contradicted",  # Incorrect verdict
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": ref["required_evidence_ids"],
            "reason": "Wrong verdict reasoning.",
        }
        result = self.grader.grade(submission, ref)

        self.assertFalse(result.breakdown.verdict.is_correct)
        self.assertEqual(result.breakdown.verdict.score, 0.0)
        self.assertTrue(result.breakdown.conclusion_code.is_correct)
        self.assertGreater(result.breakdown.conclusion_code.score, 0.0)
        self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
        # For EC-001, redistributed verdict weight is 40/85 * 100 ≈ 47.0588
        expected_total = round(TOTAL_MAX_SCORE - (BASE_WEIGHT_VERDICT * 100.0 / BASE_SUM_NON_NUMERICAL), 4)
        self.assertAlmostEqual(result.total_score, expected_total, places=2)

    def test_wrong_conclusion_code_loses_conclusion_points(self):
        """Verify that an incorrect conclusion code awards 0 conclusion points."""
        ref = self.reference_answers["EC-001"]  # expected: A_BETTER
        submission = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": "B_BETTER",  # Incorrect conclusion code
            "evidence_ids": ref["required_evidence_ids"],
            "reason": "Wrong conclusion code.",
        }
        result = self.grader.grade(submission, ref)

        self.assertTrue(result.breakdown.verdict.is_correct)
        self.assertFalse(result.breakdown.conclusion_code.is_correct)
        self.assertEqual(result.breakdown.conclusion_code.score, 0.0)
        # Verdict: 47.0588, Evidence: 23.5294 -> Total: 70.5882
        expected_total = round(
            (BASE_WEIGHT_VERDICT + BASE_WEIGHT_EVIDENCE) * 100.0 / BASE_SUM_NON_NUMERICAL, 4
        )
        self.assertAlmostEqual(result.total_score, expected_total, places=2)

    def test_missing_required_evidence_loses_evidence_points(self):
        """Verify that omitting required evidence reduces recall and evidence score."""
        ref = self.reference_answers["EC-001"]  # requires E1, E2, E3
        submission = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": ["E1"],  # Missing E2 and E3
            "reason": "Only cited E1.",
        }
        result = self.grader.grade(submission, ref)

        self.assertEqual(result.breakdown.evidence.matched_evidence, ["E1"])
        self.assertEqual(result.breakdown.evidence.missing_evidence, ["E2", "E3"])
        self.assertEqual(result.breakdown.evidence.precision, 1.0)  # 1/1
        self.assertAlmostEqual(result.breakdown.evidence.recall, 1 / 3, places=3)  # 1/3
        # F1 = 2 * 1 * (1/3) / (1 + 1/3) = (2/3) / (4/3) = 0.5
        self.assertAlmostEqual(result.breakdown.evidence.f1_score, 0.5, places=3)
        self.assertAlmostEqual(
            result.breakdown.evidence.score,
            result.breakdown.evidence.max_score * 0.5,
            places=2,
        )

    def test_irrelevant_evidence_is_penalized(self):
        """Verify that extra/irrelevant evidence lowers precision and thus reduces the evidence score."""
        ref = self.reference_answers["EC-002"]  # requires E1, E2
        # Model dumps required evidence plus 3 irrelevant IDs
        submission = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": ["E1", "E2", "E3", "E4", "E5"],
            "reason": "Cited everything.",
        }
        result = self.grader.grade(submission, ref)

        self.assertEqual(result.breakdown.evidence.matched_evidence, ["E1", "E2"])
        self.assertEqual(result.breakdown.evidence.spurious_evidence, ["E3", "E4", "E5"])
        self.assertEqual(result.breakdown.evidence.recall, 1.0)
        self.assertEqual(result.breakdown.evidence.precision, 2 / 5)  # 0.4
        # F1 = 2 * 0.4 * 1.0 / (0.4 + 1.0) = 0.8 / 1.4 ≈ 0.5714
        expected_f1 = 0.8 / 1.4
        self.assertAlmostEqual(result.breakdown.evidence.f1_score, expected_f1, places=3)
        self.assertLess(result.breakdown.evidence.score, result.breakdown.evidence.max_score)
        self.assertAlmostEqual(
            result.breakdown.evidence.score,
            round(result.breakdown.evidence.max_score * expected_f1, 4),
            places=2,
        )

    def test_incorrect_numerical_calculation_loses_numerical_points(self):
        """Verify that task EC-008 checks numerical correctness and penalizes wrong numbers."""
        ref = self.reference_answers["EC-008"]  # requires model_a_aggregate=81.0, model_b_aggregate=81.5
        # Provide completely wrong numerical calculation
        submission_wrong = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": ref["required_evidence_ids"],
            "numerical_checks": {
                "model_a_aggregate": 99.0,
                "model_b_aggregate": 50.0,
            },
            "reason": "Faulty math.",
        }
        result_wrong = self.grader.grade(submission_wrong, ref)

        self.assertEqual(result_wrong.breakdown.numerical.score, 0.0)
        self.assertEqual(result_wrong.breakdown.numerical.checks_passed, 0)
        self.assertEqual(result_wrong.breakdown.numerical.checks_total, 2)
        self.assertEqual(result_wrong.breakdown.numerical.status, "failed")
        # Base weights: 40 + 25 + 20 = 85 out of 100
        self.assertAlmostEqual(result_wrong.total_score, 85.0, places=2)

        # Partial numerical correctness: 1 check correct, 1 check wrong
        submission_partial = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": ref["required_evidence_ids"],
            "numerical_checks": {
                "model_a_aggregate": 81.0,  # correct
                "model_b_aggregate": 90.0,  # wrong
            },
            "reason": "Half correct math.",
        }
        result_partial = self.grader.grade(submission_partial, ref)
        self.assertEqual(result_partial.breakdown.numerical.checks_passed, 1)
        self.assertAlmostEqual(result_partial.breakdown.numerical.score, 7.5, places=2)  # half of 15.0
        self.assertAlmostEqual(result_partial.total_score, 92.5, places=2)

    def test_missing_numerical_submission_when_required(self):
        """Verify that omitting numerical_checks when required awards 0 numerical points."""
        ref = self.reference_answers["EC-008"]
        submission = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": ref["required_evidence_ids"],
            "reason": "Did not provide numerical calculations dict.",
        }
        result = self.grader.grade(submission, ref)
        self.assertEqual(result.breakdown.numerical.status, "missing_submission")
        self.assertEqual(result.breakdown.numerical.score, 0.0)
        self.assertAlmostEqual(result.total_score, 85.0, places=2)

    def test_malformed_json_handled_safely(self):
        """Verify that malformed JSON strings return 0 score without raising unhandled exceptions."""
        ref = self.reference_answers["EC-001"]
        malformed_inputs = [
            "This is not JSON at all.",
            "{'verdict': 'supported', missing_quotes: True}",
            '{"verdict": "supported", "conclusion_code": ',
            "",
            "   \n  \t ",
            12345,
            ["not", "a", "dict"],
        ]
        for bad_input in malformed_inputs:
            result = self.grader.grade(bad_input, ref)
            self.assertFalse(result.is_valid_json)
            self.assertEqual(result.total_score, 0.0)
            self.assertEqual(result.percentage, 0.0)
            self.assertGreater(len(result.errors), 0)

    def test_missing_required_json_fields_handled_safely(self):
        """Verify that omitting required JSON fields is handled gracefully with clear error reporting."""
        ref = self.reference_answers["EC-001"]
        # Only verdict is provided; conclusion_code and evidence_ids are missing
        submission = {"verdict": "supported"}
        result = self.grader.grade(submission, ref)

        self.assertTrue(result.is_valid_json)
        self.assertTrue(result.breakdown.verdict.is_correct)
        self.assertFalse(result.breakdown.conclusion_code.is_correct)
        self.assertEqual(result.breakdown.evidence.score, 0.0)
        self.assertTrue(any("Missing required field" in err for err in result.errors))

    def test_ec009_not_treated_as_statistical_significance_claim(self):
        """Verify that EC-009 is strictly evaluated as a descriptive sample claim, not inferential significance."""
        ref = self.reference_answers["EC-009"]
        self.assertEqual(ref["expected_verdict"], "supported")
        self.assertEqual(ref["expected_conclusion_code"], "A_HAS_HIGHER_OBSERVED_SCORE")

        # An LLM making an inferential confusion might claim unsupported or CANNOT_ASSESS_SIGNIFICANCE
        inferential_confusion_submission = {
            "verdict": "unsupported",
            "conclusion_code": "CANNOT_ASSESS_SIGNIFICANCE",
            "evidence_ids": ["E1", "E2"],
            "reason": "No significance test provided.",
        }
        result = self.grader.grade(inferential_confusion_submission, ref)
        self.assertFalse(result.breakdown.verdict.is_correct)
        self.assertFalse(result.breakdown.conclusion_code.is_correct)
        self.assertLess(result.total_score, 30.0)

        # An LLM using a statistical claim code (e.g. A_BETTER) must lose conclusion points
        code_confusion_submission = {
            "verdict": "supported",
            "conclusion_code": "A_BETTER",  # Wrong code (inferential instead of descriptive)
            "evidence_ids": ["E1", "E2"],
            "reason": "Model A is better.",
        }
        result_code = self.grader.grade(code_confusion_submission, ref)
        self.assertTrue(result_code.breakdown.verdict.is_correct)
        self.assertFalse(result_code.breakdown.conclusion_code.is_correct)
        self.assertEqual(result_code.breakdown.conclusion_code.score, 0.0)

    def test_adversarial_shotgun_evidence_attack(self):
        """Adversarial test: verify that a shotgun evidence dump (submitting many IDs) heavily penalizes precision."""
        ref = self.reference_answers["EC-002"]  # requires E1, E2
        shotgun_ids = [f"E{i}" for i in range(1, 21)]  # E1 through E20
        submission = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": ref["expected_conclusion_code"],
            "evidence_ids": shotgun_ids,
            "reason": "Dumped 20 evidence IDs.",
        }
        result = self.grader.grade(submission, ref)

        self.assertEqual(result.breakdown.evidence.recall, 1.0)
        self.assertEqual(result.breakdown.evidence.precision, 2 / 20)  # 0.10
        # F1 = 2 * 0.1 * 1.0 / (0.1 + 1.0) = 0.2 / 1.1 ≈ 0.1818
        self.assertAlmostEqual(result.breakdown.evidence.f1_score, 0.2 / 1.1, places=3)
        self.assertLess(result.breakdown.evidence.score, 5.0)  # heavily degraded from 23.53 max

    def test_adversarial_markdown_fenced_json(self):
        """Adversarial test: verify that JSON wrapped in markdown code fences is safely extracted and parsed."""
        ref = self.reference_answers["EC-001"]
        fenced_payload = """
Here is my evaluation:
```json
{
  "verdict": "supported",
  "conclusion_code": "A_BETTER",
  "evidence_ids": ["E1", "E2", "E3"],
  "reason": "Properly supported."
}
```
Thank you.
"""
        result = self.grader.grade(fenced_payload, ref)
        self.assertTrue(result.is_valid_json)
        self.assertAlmostEqual(result.total_score, 100.0, places=2)

    def test_adversarial_whitespace_and_case_insensitivity(self):
        """Verify that extra whitespace and varying casing in verdict and conclusion are handled robustly."""
        ref = self.reference_answers["EC-001"]
        submission = {
            "verdict": "  SUPPORTED  \n",
            "conclusion_code": "  a_better  ",
            "evidence_ids": ["  e1 ", "E2\t", " e3 "],
            "reason": "Whitespace variations.",
        }
        result = self.grader.grade(submission, ref)
        self.assertTrue(result.breakdown.verdict.is_correct)
        self.assertTrue(result.breakdown.conclusion_code.is_correct)
        self.assertEqual(result.breakdown.evidence.f1_score, 1.0)
        self.assertAlmostEqual(result.total_score, 100.0, places=2)

    def test_adversarial_conversational_wrapping_without_fences(self):
        """Adversarial test: verify that JSON surrounded by conversational prose without fences parses properly."""
        ref = self.reference_answers["EC-001"]
        conversational_payload = 'Certainly! Here is my evaluation result: {"verdict": "supported", "conclusion_code": "A_BETTER", "evidence_ids": ["E1", "E2", "E3"], "reason": "Evaluated."} I hope this helps!'
        result = self.grader.grade(conversational_payload, ref)
        self.assertTrue(result.is_valid_json)
        self.assertAlmostEqual(result.total_score, 100.0, places=2)

    def test_unrecognized_conclusion_code_reported_in_errors(self):
        """Verify that an unrecognized conclusion code outside the benchmark vocabulary logs an error."""
        ref = self.reference_answers["EC-001"]
        submission = {
            "verdict": ref["expected_verdict"],
            "conclusion_code": "UNRECOGNIZED_RANDOM_CODE",
            "evidence_ids": ref["required_evidence_ids"],
            "reason": "Test"
        }
        result = self.grader.grade(submission, ref)
        self.assertFalse(result.breakdown.conclusion_code.is_correct)
        self.assertEqual(result.breakdown.conclusion_code.score, 0.0)
        self.assertTrue(any("Unrecognized conclusion code" in err for err in result.errors))

    def test_score_redistribution_sums_to_100(self):
        """Verify that both scoring schemes sum to exactly 100.0 max total points."""
        # Scheme 1: with numerical calculations
        v1, c1, e1, n1 = compute_component_weights(has_numerical=True)
        self.assertEqual(v1 + c1 + e1 + n1, 100.0)
        self.assertEqual((v1, c1, e1, n1), (40.0, 25.0, 20.0, 15.0))

        # Scheme 2: without numerical calculations (proportional redistribution)
        v2, c2, e2, n2 = compute_component_weights(has_numerical=False)
        self.assertEqual(n2, 0.0)
        self.assertAlmostEqual(v2 + c2 + e2 + n2, 100.0, places=6)
        # Check proportional ratios match 40:25:20
        self.assertAlmostEqual(v2, (40.0 / 85.0) * 100.0, places=6)
        self.assertAlmostEqual(c2, (25.0 / 85.0) * 100.0, places=6)
        self.assertAlmostEqual(e2, (20.0 / 85.0) * 100.0, places=6)

    def test_ec008_aggregate_math_verification(self):
        """Verify the exact mathematical calculations for EC-008."""
        # Model A: Math 90, Coding 60. Weight: Math 70%, Coding 30%
        model_a_score = (0.70 * 90.0) + (0.30 * 60.0)
        # Model B: Math 80, Coding 85
        model_b_score = (0.70 * 80.0) + (0.30 * 85.0)

        self.assertAlmostEqual(model_a_score, 81.0, places=6)
        self.assertAlmostEqual(model_b_score, 81.5, places=6)
        self.assertGreater(model_b_score, model_a_score)

        # Check against reference answers file
        ref = self.reference_answers["EC-008"]
        self.assertEqual(ref["expected_verdict"], "contradicted")
        self.assertEqual(ref["expected_conclusion_code"], "B_HAS_HIGHER_AGGREGATE")
        self.assertEqual(ref["numerical_checks"]["model_a_aggregate"], 81.0)
        self.assertEqual(ref["numerical_checks"]["model_b_aggregate"], 81.5)

    def test_all_task_ids_and_evidence_ids_consistency(self):
        """Verify that all task IDs match 1-to-1 and all referenced evidence IDs exist."""
        task_ids = set(self.tasks.keys())
        ref_ids = set(self.reference_answers.keys())

        # 1-to-1 match of task IDs
        self.assertEqual(task_ids, ref_ids)
        self.assertEqual(
            sorted(list(task_ids)),
            [f"EC-00{i}" for i in range(1, 10)],
            "Task IDs must be EC-001 through EC-009",
        )

        # Verify all required evidence IDs exist in tasks
        for task_id, ref in self.reference_answers.items():
            task = self.tasks[task_id]
            task_evidence_ids = {item["evidence_id"] for item in task["evidence_items"]}
            for req_id in ref["required_evidence_ids"]:
                self.assertIn(
                    req_id,
                    task_evidence_ids,
                    f"Required evidence '{req_id}' in reference {task_id} missing from task evidence_items",
                )


if __name__ == "__main__":
    unittest.main()

