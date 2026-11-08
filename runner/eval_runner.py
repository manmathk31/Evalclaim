"""EvalClaim Evaluation Runner and Aggregate Metrics Suite.

Executes and benchmarks model predictions against the EvalClaim benchmark tasks.
Computes comprehensive evaluation metrics:
- Overall mean, median, and std benchmark score (0-100)
- Verdict accuracy, per-class Precision/Recall/F1, Macro-F1, and Confusion Matrix
- Conclusion code exact match accuracy
- Evidence identification mean Precision, Recall, and F1
- Numerical calculation accuracy on applicable tasks
- Disaggregated performance breakdowns by task category and difficulty level
- Export to structured JSON and Markdown evaluation reports
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from graders.pilot_grader import (
    TOTAL_MAX_SCORE,
    VALID_VERDICTS,
    GradingResult,
    PilotGrader,
)


@dataclass
class PerClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class VerdictSummary:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: Dict[str, PerClassMetrics]
    confusion_matrix: Dict[str, Dict[str, int]]


@dataclass
class EvidenceSummary:
    mean_precision: float
    mean_recall: float
    mean_f1: float


@dataclass
class NumericalSummary:
    checks_passed: int
    checks_total: int
    accuracy: float
    applicable_tasks: int


@dataclass
class SegmentBreakdown:
    count: int
    mean_score: float
    verdict_accuracy: float
    conclusion_accuracy: float


@dataclass
class BenchmarkMetrics:
    total_tasks: int
    mean_score: float
    median_score: float
    std_score: float
    min_score: float
    max_score: float
    verdict_summary: VerdictSummary
    conclusion_code_accuracy: float
    evidence_summary: EvidenceSummary
    numerical_summary: NumericalSummary
    by_category: Dict[str, SegmentBreakdown]
    by_difficulty: Dict[str, SegmentBreakdown]
    individual_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize benchmark metrics to standard dict."""
        return asdict(self)


def compute_confusion_and_per_class(
    actuals: Sequence[str],
    predicteds: Sequence[str],
    classes: Sequence[str],
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, PerClassMetrics], float, float]:
    """Compute confusion matrix and per-class precision, recall, F1, and macro/weighted F1."""
    # Initialize confusion matrix: matrix[actual][predicted]
    conf_matrix: Dict[str, Dict[str, int]] = {
        act: {pred: 0 for pred in list(classes) + ["other"]}
        for act in classes
    }

    class_set = set(classes)
    for act, pred in zip(actuals, predicteds):
        pred_key = pred if pred in class_set else "other"
        if act in conf_matrix:
            conf_matrix[act][pred_key] += 1

    per_class: Dict[str, PerClassMetrics] = {}
    total_support = len(actuals)
    weighted_f1_accum = 0.0
    f1_list: List[float] = []

    for cls in classes:
        tp = conf_matrix[cls].get(cls, 0)
        # False positives: sum of cases where actual != cls but predicted == cls
        fp = sum(conf_matrix[a].get(cls, 0) for a in classes if a != cls)
        # False negatives: sum of cases where actual == cls but predicted != cls
        fn = sum(count for p, count in conf_matrix[cls].items() if p != cls)
        support = sum(conf_matrix[cls].values())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        per_class[cls] = PerClassMetrics(
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            support=support,
        )
        f1_list.append(f1)
        weighted_f1_accum += f1 * support

    macro_f1 = statistics.mean(f1_list) if f1_list else 0.0
    weighted_f1 = (weighted_f1_accum / total_support) if total_support > 0 else 0.0

    return (
        conf_matrix,
        per_class,
        round(macro_f1, 4),
        round(weighted_f1, 4),
    )


class EvaluationRunner:
    """Benchmark runner for EvalClaim tasks."""

    def __init__(
        self,
        tasks_path: Optional[Union[str, Path]] = None,
        reference_path: Optional[Union[str, Path]] = None,
        grading_rules_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.grader = PilotGrader(
            tasks_path=tasks_path,
            reference_answers_path=reference_path,
            grading_rules_path=grading_rules_path,
        )
        self.tasks = self.grader.tasks
        self.reference_answers = self.grader.reference_answers

    def run_on_model(
        self,
        model_fn: Callable[[Dict[str, Any]], Union[str, Dict[str, Any]]],
    ) -> BenchmarkMetrics:
        """Evaluate a callable model on all benchmark tasks.

        Parameters
        ----------
        model_fn: A callable accepting a task dictionary and returning a JSON string or dict.
        """
        predictions: Dict[str, Any] = {}
        for task_id, task in self.tasks.items():
            response = model_fn(task)
            predictions[task_id] = response
        return self.evaluate_predictions(predictions)

    def evaluate_predictions(
        self,
        predictions: Union[Dict[str, Any], List[Dict[str, Any]]],
    ) -> BenchmarkMetrics:
        """Evaluate precomputed model predictions against ground-truth reference answers.

        Parameters
        ----------
        predictions: Either a dict mapping task_id -> model_response, or a list of dicts
                     containing task_id and response fields.
        """
        # Normalize predictions into dict of task_id -> response
        norm_preds: Dict[str, Any] = {}
        if isinstance(predictions, list):
            for item in predictions:
                if isinstance(item, dict) and "task_id" in item:
                    norm_preds[item["task_id"]] = item
        elif isinstance(predictions, dict):
            norm_preds = predictions
        else:
            raise TypeError("predictions must be a dict or list of dicts")

        results: List[GradingResult] = []
        actual_verdicts: List[str] = []
        pred_verdicts: List[str] = []
        conclusion_matches = 0
        evidence_precisions: List[float] = []
        evidence_recalls: List[float] = []
        evidence_f1s: List[float] = []
        total_num_passed = 0
        total_num_checks = 0
        applicable_num_tasks = 0

        # Segment collections
        by_cat_data: Dict[str, Dict[str, Any]] = {}
        by_diff_data: Dict[str, Dict[str, Any]] = {}

        for task_id, ref in self.reference_answers.items():
            task = self.tasks.get(task_id, {})
            model_resp = norm_preds.get(task_id, {})
            result = self.grader.grade(model_resp, ref, task)
            results.append(result)

            exp_v = str(ref.get("expected_verdict", "")).strip().lower()
            model_v = (
                str(result.breakdown.verdict.model_verdict).strip().lower()
                if result.breakdown.verdict.model_verdict
                else "none"
            )
            actual_verdicts.append(exp_v)
            pred_verdicts.append(model_v)

            if result.breakdown.conclusion_code.is_correct:
                conclusion_matches += 1

            evidence_precisions.append(result.breakdown.evidence.precision)
            evidence_recalls.append(result.breakdown.evidence.recall)
            evidence_f1s.append(result.breakdown.evidence.f1_score)

            if result.breakdown.numerical.status in ("evaluated", "failed"):
                applicable_num_tasks += 1
                total_num_passed += result.breakdown.numerical.checks_passed
                total_num_checks += result.breakdown.numerical.checks_total

            # Category tracking
            cat = task.get("category", "unspecified")
            if cat not in by_cat_data:
                by_cat_data[cat] = {"scores": [], "v_correct": 0, "c_correct": 0}
            by_cat_data[cat]["scores"].append(result.total_score)
            if result.breakdown.verdict.is_correct:
                by_cat_data[cat]["v_correct"] += 1
            if result.breakdown.conclusion_code.is_correct:
                by_cat_data[cat]["c_correct"] += 1

            # Difficulty tracking
            diff = task.get("difficulty", "medium")
            if diff not in by_diff_data:
                by_diff_data[diff] = {"scores": [], "v_correct": 0, "c_correct": 0}
            by_diff_data[diff]["scores"].append(result.total_score)
            if result.breakdown.verdict.is_correct:
                by_diff_data[diff]["v_correct"] += 1
            if result.breakdown.conclusion_code.is_correct:
                by_diff_data[diff]["c_correct"] += 1

        total_tasks = len(results)
        scores = [r.total_score for r in results]
        mean_score = round(statistics.mean(scores), 4) if scores else 0.0
        median_score = round(statistics.median(scores), 4) if scores else 0.0
        std_score = round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0
        min_score = min(scores) if scores else 0.0
        max_score = max(scores) if scores else 0.0

        # Verdict analysis
        classes_order = sorted(list(VALID_VERDICTS))
        conf_matrix, per_class, macro_f1, weighted_f1 = compute_confusion_and_per_class(
            actual_verdicts, pred_verdicts, classes_order
        )
        v_correct_count = sum(
            1 for a, p in zip(actual_verdicts, pred_verdicts) if a == p
        )
        verdict_accuracy = round(v_correct_count / total_tasks, 4) if total_tasks else 0.0

        verdict_summary = VerdictSummary(
            accuracy=verdict_accuracy,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            per_class=per_class,
            confusion_matrix=conf_matrix,
        )

        conclusion_acc = round(conclusion_matches / total_tasks, 4) if total_tasks else 0.0

        evidence_summary = EvidenceSummary(
            mean_precision=round(statistics.mean(evidence_precisions), 4),
            mean_recall=round(statistics.mean(evidence_recalls), 4),
            mean_f1=round(statistics.mean(evidence_f1s), 4),
        )

        num_acc = (
            round(total_num_passed / total_num_checks, 4) if total_num_checks > 0 else 1.0
        )
        numerical_summary = NumericalSummary(
            checks_passed=total_num_passed,
            checks_total=total_num_checks,
            accuracy=num_acc,
            applicable_tasks=applicable_num_tasks,
        )

        # Segments
        by_category: Dict[str, SegmentBreakdown] = {}
        for cat, d in sorted(by_cat_data.items()):
            n = len(d["scores"])
            by_category[cat] = SegmentBreakdown(
                count=n,
                mean_score=round(statistics.mean(d["scores"]), 2),
                verdict_accuracy=round(d["v_correct"] / n, 4),
                conclusion_accuracy=round(d["c_correct"] / n, 4),
            )

        by_difficulty: Dict[str, SegmentBreakdown] = {}
        for diff, d in sorted(by_diff_data.items()):
            n = len(d["scores"])
            by_difficulty[diff] = SegmentBreakdown(
                count=n,
                mean_score=round(statistics.mean(d["scores"]), 2),
                verdict_accuracy=round(d["v_correct"] / n, 4),
                conclusion_accuracy=round(d["c_correct"] / n, 4),
            )

        return BenchmarkMetrics(
            total_tasks=total_tasks,
            mean_score=mean_score,
            median_score=median_score,
            std_score=std_score,
            min_score=min_score,
            max_score=max_score,
            verdict_summary=verdict_summary,
            conclusion_code_accuracy=conclusion_acc,
            evidence_summary=evidence_summary,
            numerical_summary=numerical_summary,
            by_category=by_category,
            by_difficulty=by_difficulty,
            individual_results=[r.to_dict() for r in results],
        )

    def generate_markdown_report(
        self,
        metrics: BenchmarkMetrics,
        model_name: str = "Evaluation Target",
    ) -> str:
        """Format benchmark metrics into a comprehensive GitHub-style markdown report."""
        lines: List[str] = []
        lines.append(f"# EvalClaim Benchmark Evaluation Report: {model_name}")
        lines.append("")
        lines.append(f"**Total Tasks Evaluated**: {metrics.total_tasks}")
        lines.append(f"**Overall Mean Score**: **{metrics.mean_score:.2f} / 100.0** (Std: {metrics.std_score:.2f}, Median: {metrics.median_score:.2f})")
        lines.append(f"**Score Range**: [{metrics.min_score:.1f}, {metrics.max_score:.1f}]")
        lines.append("")

        lines.append("## 1. High-Level Performance Summary")
        lines.append("")
        lines.append("| Metric | Value | Scale |")
        lines.append("|---|---|---|")
        lines.append(f"| **Verdict Accuracy** | {metrics.verdict_summary.accuracy * 100:.2f}% | 0 - 100% |")
        lines.append(f"| **Verdict Macro F1** | {metrics.verdict_summary.macro_f1:.4f} | 0.0 - 1.0 |")
        lines.append(f"| **Verdict Weighted F1** | {metrics.verdict_summary.weighted_f1:.4f} | 0.0 - 1.0 |")
        lines.append(f"| **Conclusion Code Accuracy** | {metrics.conclusion_code_accuracy * 100:.2f}% | 0 - 100% |")
        lines.append(f"| **Evidence Mean F1** | {metrics.evidence_summary.mean_f1:.4f} | 0.0 - 1.0 |")
        lines.append(f"| **Evidence Precision / Recall** | {metrics.evidence_summary.mean_precision:.4f} / {metrics.evidence_summary.mean_recall:.4f} | 0.0 - 1.0 |")
        lines.append(f"| **Numerical Accuracy** | {metrics.numerical_summary.accuracy * 100:.2f}% ({metrics.numerical_summary.checks_passed}/{metrics.numerical_summary.checks_total}) | Applicable tasks: {metrics.numerical_summary.applicable_tasks} |")
        lines.append("")

        lines.append("## 2. Per-Verdict Epistemic Breakdown")
        lines.append("")
        lines.append("| Verdict Class | Support | Precision | Recall | F1 Score |")
        lines.append("|---|---:|---:|---:|---:|")
        for cls, pcm in sorted(metrics.verdict_summary.per_class.items()):
            lines.append(f"| `{cls}` | {pcm.support} | {pcm.precision:.4f} | {pcm.recall:.4f} | {pcm.f1:.4f} |")
        lines.append("")

        lines.append("### Confusion Matrix (Actual vs Predicted)")
        lines.append("")
        verdict_cols = sorted(list(VALID_VERDICTS))
        headers = ["Actual \\ Pred"] + [f"`{c}`" for c in verdict_cols] + ["`other`"]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---:"] * len(headers)) + "|")
        for act in verdict_cols:
            row = [f"`{act}`"]
            for pred in verdict_cols + ["other"]:
                row.append(str(metrics.verdict_summary.confusion_matrix.get(act, {}).get(pred, 0)))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        lines.append("## 3. Breakdown by Task Category")
        lines.append("")
        lines.append("| Category | Count | Mean Score | Verdict Accuracy | Conclusion Accuracy |")
        lines.append("|---|---:|---:|---:|---:|")
        for cat, sb in sorted(metrics.by_category.items()):
            lines.append(f"| `{cat}` | {sb.count} | {sb.mean_score:.2f} | {sb.verdict_accuracy * 100:.1f}% | {sb.conclusion_accuracy * 100:.1f}% |")
        lines.append("")

        lines.append("## 4. Breakdown by Difficulty Level")
        lines.append("")
        lines.append("| Difficulty | Count | Mean Score | Verdict Accuracy | Conclusion Accuracy |")
        lines.append("|---|---:|---:|---:|---:|")
        for diff, sb in sorted(metrics.by_difficulty.items()):
            lines.append(f"| `{diff}` | {sb.count} | {sb.mean_score:.2f} | {sb.verdict_accuracy * 100:.1f}% | {sb.conclusion_accuracy * 100:.1f}% |")
        lines.append("")

        lines.append("## 5. Individual Task Results")
        lines.append("")
        lines.append("| Task ID | Verdict | Expected | Correct? | Score | Max | Matched Evidence | Spurious | Missing |")
        lines.append("|---|---|---|:---:|---:|---:|---|---|---|")
        for res in metrics.individual_results:
            tid = res["task_id"]
            bd = res["breakdown"]
            mv = bd["verdict"]["model_verdict"] or "MISSING"
            ev = bd["verdict"]["expected_verdict"]
            vc = "✅" if bd["verdict"]["is_correct"] else "❌"
            score = res["total_score"]
            m_score = res["max_total_score"]
            matched = ",".join(bd["evidence"]["matched_evidence"]) or "-"
            spurious = ",".join(bd["evidence"]["spurious_evidence"]) or "-"
            missing = ",".join(bd["evidence"]["missing_evidence"]) or "-"
            lines.append(f"| **{tid}** | `{mv}` | `{ev}` | {vc} | {score:.2f} | {m_score:.1f} | {matched} | {spurious} | {missing} |")

        return "\n".join(lines)


def run_evaluation(
    predictions_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    model_name: str = "Evaluated Model",
) -> BenchmarkMetrics:
    """Convenience helper to evaluate a JSON predictions file and save reports."""
    with open(predictions_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    runner = EvaluationRunner()
    metrics = runner.evaluate_predictions(preds)

    if output_dir:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        # JSON summary
        json_path = out_p / "eval_summary.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, indent=2)
        # Markdown summary
        md_path = out_p / "eval_report.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(runner.generate_markdown_report(metrics, model_name=model_name))

    return metrics

