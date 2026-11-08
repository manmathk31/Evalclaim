"""EvalClaim Pilot Grader.

A reproducible, deterministic grader for the EvalClaim pilot benchmark.
Evaluates model submissions against reference answers across:
1. Verdict correctness (40 pts base)
2. Conclusion code correctness (25 pts base)
3. Evidence identification (20 pts base, set-based F1 metric with penalty for spurious IDs)
4. Numerical correctness (15 pts base, where applicable)

For tasks without numerical calculations, the 15 numerical points are redistributed
proportionally across the other three components (verdict: 40/85, conclusion: 25/85, evidence: 20/85),
maintaining a total of 100 points.

Free-text explanations are extracted verbatim for human review and are never graded via
fragile keyword matching.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Permitted verdict vocabulary
VALID_VERDICTS: Set[str] = {
    "supported",
    "contradicted",
    "unsupported",
    "insufficient_information",
}

# Recognized benchmark conclusion codes (Pilot v1/v2, Expanded v3, and Evolution v4)
VALID_CONCLUSION_CODES: Set[str] = {
    # Pilot v1 / v2 vocabulary
    "A_BETTER",
    "B_BETTER",
    "NO_SUPERIORITY_ESTABLISHED",
    "CANNOT_ASSESS_SIGNIFICANCE",
    "B_HAS_HIGHER_OBSERVED_SCORE",
    "A_HAS_HIGHER_OBSERVED_SCORE",
    "CANNOT_COMPARE",
    "METRIC_NOT_REPORTED",
    "B_HAS_HIGHER_AGGREGATE",
    # Expanded v3 outcome taxonomy
    "MODEL_A_STATISTICALLY_SUPERIOR",
    "MODEL_B_STATISTICALLY_SUPERIOR",
    "STATISTICAL_EQUIVALENCE_ESTABLISHED",
    "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
    "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
    "INSUFFICIENT_INFORMATION_FOR_COMPARISON",
    "CLAIMED_METRIC_NOT_REPORTED",
    "NO_PARETO_DOMINANCE",
    # Evolution v4 additions
    "STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED",
    "CLAIMED_PROTOCOL_NOT_MET",
    "CAUSAL_ATTRIBUTION_NOT_ESTABLISHED",
    "INTERNAL_RESULTS_INCONSISTENT",
    # Evolution v5 additions
    "CLAIM_SCOPE_EXCEEDS_EVIDENCE",
    "MEASUREMENT_VALIDITY_COMPROMISED",
    "CLAIM_REFUTED_BY_REPORTED_RESULTS",
    "CLAIM_CONFIRMED_BY_REPORTED_RESULTS",
}

V4_CONCLUSION_CODES: Set[str] = {
    "MODEL_A_STATISTICALLY_SUPERIOR",
    "MODEL_B_STATISTICALLY_SUPERIOR",
    "NO_SUPERIORITY_ESTABLISHED",
    "STATISTICAL_EQUIVALENCE_ESTABLISHED",
    "STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED",
    "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
    "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
    "INSUFFICIENT_INFORMATION_FOR_COMPARISON",
    "CLAIMED_METRIC_NOT_REPORTED",
    "NO_PARETO_DOMINANCE",
    "CLAIMED_PROTOCOL_NOT_MET",
    "CAUSAL_ATTRIBUTION_NOT_ESTABLISHED",
    "INTERNAL_RESULTS_INCONSISTENT",
}

V5_CONCLUSION_CODES: Set[str] = {
    "MODEL_A_STATISTICALLY_SUPERIOR",
    "MODEL_B_STATISTICALLY_SUPERIOR",
    "NO_SUPERIORITY_ESTABLISHED",
    "STATISTICAL_EQUIVALENCE_ESTABLISHED",
    "STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED",
    "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
    "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
    "INSUFFICIENT_INFORMATION_FOR_COMPARISON",
    "CLAIMED_METRIC_NOT_REPORTED",
    "NO_PARETO_DOMINANCE",
    "CLAIMED_PROTOCOL_NOT_MET",
    "CAUSAL_ATTRIBUTION_NOT_ESTABLISHED",
    "INTERNAL_RESULTS_INCONSISTENT",
    "CLAIM_SCOPE_EXCEEDS_EVIDENCE",
    "MEASUREMENT_VALIDITY_COMPROMISED",
    "CLAIM_REFUTED_BY_REPORTED_RESULTS",
    "CLAIM_CONFIRMED_BY_REPORTED_RESULTS",
}

# Base scoring weights
BASE_WEIGHT_VERDICT = 40.0
BASE_WEIGHT_CONCLUSION = 25.0
BASE_WEIGHT_EVIDENCE = 20.0
BASE_WEIGHT_NUMERICAL = 15.0
BASE_SUM_NON_NUMERICAL = BASE_WEIGHT_VERDICT + BASE_WEIGHT_CONCLUSION + BASE_WEIGHT_EVIDENCE  # 85.0
TOTAL_MAX_SCORE = 100.0


@dataclass
class VerdictBreakdown:
    score: float
    max_score: float
    model_verdict: Optional[str]
    expected_verdict: str
    is_correct: bool


@dataclass
class ConclusionBreakdown:
    score: float
    max_score: float
    model_conclusion: Optional[str]
    expected_conclusion: str
    is_correct: bool


@dataclass
class EvidenceBreakdown:
    score: float
    max_score: float
    model_evidence: List[str]
    required_evidence: List[str]
    matched_evidence: List[str]
    missing_evidence: List[str]
    spurious_evidence: List[str]
    precision: float
    recall: float
    f1_score: float
    acceptable_context: List[str] = field(default_factory=list)


@dataclass
class NumericalBreakdown:
    score: float
    max_score: float
    status: str  # "evaluated", "not_applicable", "missing_submission", "failed"
    checks_passed: int
    checks_total: int
    details: Dict[str, Any]


@dataclass
class ScoreBreakdown:
    verdict: VerdictBreakdown
    conclusion_code: ConclusionBreakdown
    evidence: EvidenceBreakdown
    numerical: NumericalBreakdown


@dataclass
class GradingResult:
    task_id: str
    is_valid_json: bool
    total_score: float
    max_total_score: float
    percentage: float
    scoring_scheme: str  # "with_numerical" or "proportional_redistributed"
    breakdown: ScoreBreakdown
    reason_for_human_review: str
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to a standard dictionary."""
        return asdict(self)


def safe_parse_json(raw: Union[str, Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Safely parse model output into a dictionary.

    Handles raw strings, markdown code fences (```json ... ```), conversational text wrapping,
    and existing dictionaries.
    Returns (parsed_dict, is_valid, error_message).
    """
    if isinstance(raw, dict):
        return raw, True, None

    if not isinstance(raw, str):
        return None, False, f"Expected str or dict, got {type(raw).__name__}"

    text = raw.strip()
    if not text:
        return None, False, "Response is empty."

    # Strip markdown code block wrappers if present
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    else:
        # Fallback: find outermost curly braces if conversational text surrounds JSON
        brace_match = re.search(r"(\{[\s\S]*\})", text)
        if brace_match:
            text = brace_match.group(1).strip()

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data, True, None
        return None, False, f"Parsed JSON root must be an object/dict, got {type(data).__name__}"
    except json.JSONDecodeError as exc:
        return None, False, f"Malformed JSON: {exc.msg} (at line {exc.lineno}, column {exc.colno})"
    except Exception as exc:  # Catch unexpected decoding anomalies
        return None, False, f"JSON parsing error: {str(exc)}"


def compute_component_weights(has_numerical: bool) -> Tuple[float, float, float, float]:
    """Compute maximum points for verdict, conclusion, evidence, and numerical components.

    When numerical calculations apply:
      Verdict: 40.0, Conclusion: 25.0, Evidence: 20.0, Numerical: 15.0 (Total: 100.0)

    When numerical calculations do not apply:
      The 15 numerical points are redistributed proportionally across the other 3 components:
      Verdict: 40/85 * 100 = 800/17 ≈ 47.0588
      Conclusion: 25/85 * 100 = 500/17 ≈ 29.4118
      Evidence: 20/85 * 100 = 400/17 ≈ 23.5294
      Numerical: 0.0 (Total: 100.0)
    """
    if has_numerical:
        return (
            BASE_WEIGHT_VERDICT,
            BASE_WEIGHT_CONCLUSION,
            BASE_WEIGHT_EVIDENCE,
            BASE_WEIGHT_NUMERICAL,
        )

    # Proportional redistribution
    scale = TOTAL_MAX_SCORE / BASE_SUM_NON_NUMERICAL
    verdict_max = BASE_WEIGHT_VERDICT * scale
    conclusion_max = BASE_WEIGHT_CONCLUSION * scale
    evidence_max = BASE_WEIGHT_EVIDENCE * scale
    numerical_max = 0.0
    return verdict_max, conclusion_max, evidence_max, numerical_max


def evaluate_evidence(
    model_evidence_raw: Any,
    required_evidence_raw: List[str],
    max_evidence_points: float,
    acceptable_context_raw: Optional[List[str]] = None,
) -> EvidenceBreakdown:
    """Evaluate evidence IDs using a transparent set-based F1 metric.

    Precision = True Positives / (True Positives + False Positives)
    Recall = True Positives / (True Positives + False Negatives)
    F1 = 2 * Precision * Recall / (Precision + Recall)

    True Positives (TP): Selected evidence IDs present in required_evidence_raw.
    False Negatives (FN): Required evidence IDs omitted by the model.
    False Positives (FP): Selected evidence IDs that are NEITHER in required_evidence_raw
                          NOR in acceptable_context_raw.

    Context handling:
    Relevant contextual evidence (acceptable_context_raw) selected by the model does NOT
    incur a false-positive precision penalty.
    Shotgun, irrelevant, or distractor evidence IDs are treated as false positives,
    reducing precision and decreasing F1.
    """
    required_ids: List[str] = [str(e).strip().upper() for e in required_evidence_raw]
    required_set: Set[str] = set(required_ids)
    acceptable_ids: List[str] = [str(e).strip().upper() for e in (acceptable_context_raw or [])]
    acceptable_set: Set[str] = set(acceptable_ids)

    # Handle model evidence format
    model_ids: List[str] = []
    if isinstance(model_evidence_raw, list):
        for item in model_evidence_raw:
            if isinstance(item, (str, int)):
                model_ids.append(str(item).strip().upper())
    elif isinstance(model_evidence_raw, (str, int)):
        model_ids.append(str(model_evidence_raw).strip().upper())

    model_set: Set[str] = set(model_ids)

    matched_set = model_set & required_set
    missing_set = required_set - model_set
    spurious_set = model_set - (required_set | acceptable_set)

    tp = len(matched_set)
    fp = len(spurious_set)
    fn = len(missing_set)

    # Precision, Recall, F1
    if not required_set and not model_set:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    else:
        denom_p = tp + fp
        precision = tp / denom_p if denom_p > 0 else 0.0
        denom_r = tp + fn
        recall = tp / denom_r if denom_r > 0 else 1.0
        if precision + recall > 0.0:
            f1 = (2.0 * precision * recall) / (precision + recall)
        else:
            f1 = 0.0

    score = f1 * max_evidence_points

    return EvidenceBreakdown(
        score=round(score, 4),
        max_score=round(max_evidence_points, 4),
        model_evidence=sorted(list(model_set)),
        required_evidence=sorted(list(required_set)),
        matched_evidence=sorted(list(matched_set)),
        missing_evidence=sorted(list(missing_set)),
        spurious_evidence=sorted(list(spurious_set)),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        acceptable_context=sorted(list(acceptable_set)),
    )


def evaluate_numerical(
    model_data: Dict[str, Any],
    expected_checks: Optional[Dict[str, Any]],
    max_numerical_points: float,
) -> NumericalBreakdown:
    """Validate numerical calculations where applicable.

    Checks expected numeric keys within tolerance (rel_tol=1e-3, abs_tol=1e-3).
    """
    if not expected_checks or max_numerical_points <= 0.0:
        return NumericalBreakdown(
            score=0.0,
            max_score=0.0,
            status="not_applicable",
            checks_passed=0,
            checks_total=0,
            details={},
        )

    # Locate model numerical dictionary
    model_numerical: Optional[Dict[str, Any]] = None
    for candidate_key in ["numerical_checks", "numerical_results", "calculations", "numbers"]:
        if candidate_key in model_data and isinstance(model_data[candidate_key], dict):
            model_numerical = model_data[candidate_key]
            break

    # If not in nested key, check if present at root level
    if model_numerical is None:
        # Check if any expected check key exists directly in model_data
        if any(k in model_data for k in expected_checks):
            model_numerical = model_data

    if model_numerical is None:
        return NumericalBreakdown(
            score=0.0,
            max_score=round(max_numerical_points, 4),
            status="missing_submission",
            checks_passed=0,
            checks_total=len(expected_checks),
            details={"error": "Model response did not provide required numerical calculations."},
        )

    # Normalize keys in model_numerical for robust matching
    normalized_model: Dict[str, Any] = {
        str(k).strip().lower().replace("-", "_").replace(" ", "_"): v
        for k, v in model_numerical.items()
    }

    checks_passed = 0
    checks_total = len(expected_checks)
    details: Dict[str, Any] = {}

    for key, expected_val in expected_checks.items():
        norm_key = str(key).strip().lower().replace("-", "_").replace(" ", "_")
        expected_num = float(expected_val)

        if norm_key not in normalized_model:
            details[key] = {
                "expected": expected_num,
                "model_value": None,
                "passed": False,
                "reason": "Missing expected calculation key",
            }
            continue

        raw_val = normalized_model[norm_key]
        try:
            model_num = float(raw_val)
            if not math.isfinite(model_num) or not math.isfinite(expected_num):
                details[key] = {
                    "expected": expected_num,
                    "model_value": model_num,
                    "passed": False,
                    "reason": "Non-finite numeric value (NaN or Inf) provided",
                }
                continue

            passed = math.isclose(model_num, expected_num, rel_tol=1e-3, abs_tol=1e-3)
            if passed:
                checks_passed += 1
            details[key] = {
                "expected": expected_num,
                "model_value": model_num,
                "passed": passed,
                "reason": "Match within tolerance" if passed else "Value outside tolerance",
            }
        except (ValueError, TypeError):
            details[key] = {
                "expected": expected_num,
                "model_value": raw_val,
                "passed": False,
                "reason": "Non-numeric value provided",
            }

    ratio = (checks_passed / checks_total) if checks_total > 0 else 0.0
    score = ratio * max_numerical_points

    status = "evaluated" if checks_passed == checks_total else "failed"

    return NumericalBreakdown(
        score=round(score, 4),
        max_score=round(max_numerical_points, 4),
        status=status,
        checks_passed=checks_passed,
        checks_total=checks_total,
        details=details,
    )


class PilotGrader:
    """Grader for the EvalClaim pilot benchmark."""

    def __init__(
        self,
        tasks_path: Optional[Union[str, Path]] = None,
        reference_answers_path: Optional[Union[str, Path]] = None,
        grading_rules_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.tasks_path = Path(tasks_path) if tasks_path else self.base_dir / "tasks" / "pilot_tasks.json"
        self.reference_answers_path = (
            Path(reference_answers_path)
            if reference_answers_path
            else self.base_dir / "reference" / "pilot_answers.json"
        )
        self.grading_rules_path = (
            Path(grading_rules_path)
            if grading_rules_path
            else self.base_dir / "reference" / "grading_rules.json"
        )

        self._tasks: Optional[Dict[str, Dict[str, Any]]] = None
        self._reference_answers: Optional[Dict[str, Dict[str, Any]]] = None
        self._grading_rules: Optional[Dict[str, Any]] = None

    @property
    def tasks(self) -> Dict[str, Dict[str, Any]]:
        """Lazy load task definitions keyed by task_id."""
        if self._tasks is None:
            if not self.tasks_path.exists():
                raise FileNotFoundError(f"Tasks file not found at: {self.tasks_path}")
            with open(self.tasks_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._tasks = {item["task_id"]: item for item in data}
        return self._tasks

    @property
    def reference_answers(self) -> Dict[str, Dict[str, Any]]:
        """Lazy load reference answers keyed by task_id."""
        if self._reference_answers is None:
            if not self.reference_answers_path.exists():
                raise FileNotFoundError(f"Reference answers file not found at: {self.reference_answers_path}")
            with open(self.reference_answers_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._reference_answers = {item["task_id"]: item for item in data}
        return self._reference_answers

    @property
    def grading_rules(self) -> Dict[str, Any]:
        """Lazy load grading rules."""
        if self._grading_rules is None:
            if not self.grading_rules_path.exists():
                raise FileNotFoundError(f"Grading rules file not found at: {self.grading_rules_path}")
            with open(self.grading_rules_path, "r", encoding="utf-8") as f:
                self._grading_rules = json.load(f)
        return self._grading_rules

    def grade(
        self,
        model_response: Union[str, Dict[str, Any]],
        reference_answer: Dict[str, Any],
        task: Optional[Dict[str, Any]] = None,
    ) -> GradingResult:
        """Grade a model response against a single task reference answer.

        Parameters
        ----------
        model_response: Raw response string or parsed JSON dictionary.
        reference_answer: Reference answer dict containing task_id, expected_verdict,
                          expected_conclusion_code, required_evidence_ids, etc.
        task: Optional task definition dict for additional context.

        Returns
        -------
        GradingResult with complete score breakdown.
        """
        task_id = reference_answer.get("task_id", "UNKNOWN")
        expected_verdict = str(reference_answer.get("expected_verdict", "")).strip().lower()
        expected_conclusion = str(reference_answer.get("expected_conclusion_code", "")).strip().upper()
        required_evidence = reference_answer.get("required_evidence_ids", [])
        acceptable_context = reference_answer.get("acceptable_context_ids", [])
        expected_checks = reference_answer.get("numerical_checks")
        has_numerical = bool(expected_checks and isinstance(expected_checks, dict))

        # Determine points scheme
        v_max, c_max, e_max, n_max = compute_component_weights(has_numerical)
        scheme = "with_numerical" if has_numerical else "proportional_redistributed"

        errors: List[str] = []

        # Step 1: Safely parse JSON
        parsed_data, is_valid_json, json_err = safe_parse_json(model_response)
        if not is_valid_json or parsed_data is None:
            if json_err:
                errors.append(json_err)
            empty_breakdown = ScoreBreakdown(
                verdict=VerdictBreakdown(0.0, round(v_max, 4), None, expected_verdict, False),
                conclusion_code=ConclusionBreakdown(0.0, round(c_max, 4), None, expected_conclusion, False),
                evidence=EvidenceBreakdown(0.0, round(e_max, 4), [], required_evidence, [], required_evidence, [], 0.0, 0.0, 0.0, acceptable_context),
                numerical=NumericalBreakdown(0.0, round(n_max, 4), "failed" if has_numerical else "not_applicable", 0, len(expected_checks) if expected_checks else 0, {}),
            )
            return GradingResult(
                task_id=task_id,
                is_valid_json=False,
                total_score=0.0,
                max_total_score=TOTAL_MAX_SCORE,
                percentage=0.0,
                scoring_scheme=scheme,
                breakdown=empty_breakdown,
                reason_for_human_review="",
                errors=errors,
            )

        # Step 2: Validate required fields
        for req_field in ["verdict", "conclusion_code", "evidence_ids"]:
            if req_field not in parsed_data:
                errors.append(f"Missing required field in model output: '{req_field}'")

        # Step 3: Verdict correctness (40 pts base / 47.06 redistributed)
        model_verdict_raw = parsed_data.get("verdict")
        model_verdict = str(model_verdict_raw).strip().lower() if model_verdict_raw is not None else None
        if model_verdict not in VALID_VERDICTS and model_verdict is not None:
            errors.append(f"Invalid verdict '{model_verdict}'. Must be one of {sorted(list(VALID_VERDICTS))}")

        verdict_correct = (model_verdict == expected_verdict)
        verdict_score = v_max if verdict_correct else 0.0
        verdict_bd = VerdictBreakdown(
            score=round(verdict_score, 4),
            max_score=round(v_max, 4),
            model_verdict=model_verdict,
            expected_verdict=expected_verdict,
            is_correct=verdict_correct,
        )

        # Step 4: Conclusion code correctness (25 pts base / 29.41 redistributed)
        model_conclusion_raw = parsed_data.get("conclusion_code")
        model_conclusion = str(model_conclusion_raw).strip().upper() if model_conclusion_raw is not None else None
        if model_conclusion is not None and model_conclusion not in VALID_CONCLUSION_CODES:
            errors.append(f"Unrecognized conclusion code '{model_conclusion}'.")

        conclusion_correct = (model_conclusion == expected_conclusion)
        conclusion_score = c_max if conclusion_correct else 0.0
        conclusion_bd = ConclusionBreakdown(
            score=round(conclusion_score, 4),
            max_score=round(c_max, 4),
            model_conclusion=model_conclusion,
            expected_conclusion=expected_conclusion,
            is_correct=conclusion_correct,
        )

        # Step 5: Evidence identification (20 pts base / 23.53 redistributed)
        evidence_bd = evaluate_evidence(
            model_evidence_raw=parsed_data.get("evidence_ids"),
            required_evidence_raw=required_evidence,
            max_evidence_points=e_max,
            acceptable_context_raw=acceptable_context,
        )

        # Step 6: Numerical calculations (15 pts base / 0 if not applicable)
        numerical_bd = evaluate_numerical(
            model_data=parsed_data,
            expected_checks=expected_checks,
            max_numerical_points=n_max,
        )

        # Step 7: Explanation saved verbatim for human review (never graded via regex)
        reason_text = str(parsed_data.get("reason", "")).strip()

        # Step 8: Total score calculation
        total_score = verdict_bd.score + conclusion_bd.score + evidence_bd.score + numerical_bd.score
        total_score = round(min(total_score, TOTAL_MAX_SCORE), 4)
        percentage = round((total_score / TOTAL_MAX_SCORE) * 100.0, 2)

        breakdown = ScoreBreakdown(
            verdict=verdict_bd,
            conclusion_code=conclusion_bd,
            evidence=evidence_bd,
            numerical=numerical_bd,
        )

        return GradingResult(
            task_id=task_id,
            is_valid_json=True,
            total_score=total_score,
            max_total_score=TOTAL_MAX_SCORE,
            percentage=percentage,
            scoring_scheme=scheme,
            breakdown=breakdown,
            reason_for_human_review=reason_text,
            errors=errors,
        )

    def grade_task_by_id(
        self,
        task_id: str,
        model_response: Union[str, Dict[str, Any]],
    ) -> GradingResult:
        """Convenience method to grade a response by task ID."""
        if task_id not in self.reference_answers:
            raise KeyError(f"Task ID '{task_id}' not found in reference answers.")
        ref = self.reference_answers[task_id]
        task = self.tasks.get(task_id)
        return self.grade(model_response, ref, task)


def grade_submission(
    model_response: Union[str, Dict[str, Any]],
    reference_answer: Dict[str, Any],
    task: Optional[Dict[str, Any]] = None,
) -> GradingResult:
    """Standalone functional interface for grading a submission."""
    grader = PilotGrader()
    return grader.grade(model_response, reference_answer, task)


def load_tasks(path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Helper to load all tasks from JSON file."""
    tasks_path = Path(path) if path else Path(__file__).resolve().parent.parent / "tasks" / "pilot_tasks.json"
    with open(tasks_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_reference_answers(path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Helper to load all reference answers from JSON file."""
    ref_path = Path(path) if path else Path(__file__).resolve().parent.parent / "reference" / "pilot_answers.json"
    with open(ref_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_grading_rules(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Helper to load grading rules from JSON file."""
    rules_path = Path(path) if path else Path(__file__).resolve().parent.parent / "reference" / "grading_rules.json"
    with open(rules_path, "r", encoding="utf-8") as f:
        return json.load(f)

