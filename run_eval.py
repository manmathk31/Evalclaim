"""EvalClaim Model Evaluation Harness.

Command-line driver for running systematic model evaluations against the EvalClaim benchmark.
Integrates versioned prompts, the Gemini client, deterministic grading via PilotGrader,
and crash-resilient append-safe trial recording.

Usage Examples:
    # Dry run verification (no API calls)
    python run_eval.py --dry-run

    # Run on a subset of tasks
    python run_eval.py --provider gemini --model gemini-3.5-flash-lite --tasks EC-001,EC-008 --trials 1

    # Full benchmark evaluation (3 trials per task)
    python run_eval.py --provider gemini --model gemini-3.5-flash-lite --trials 3
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
import uuid

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graders.pilot_grader import PilotGrader, safe_parse_json
from model.gemini_client import GenerationConfig, GeminiClient, ModelResponse, load_dotenv
from model.prompt_loader import (
    DEFAULT_PROMPT_VERSION,
    PromptLoader,
    normalize_prompt_version,
)


class EvaluationHarness:
    """Orchestrates model benchmark evaluation runs."""

    def __init__(
        self,
        tasks_path: Optional[Union[str, Path]] = None,
        reference_path: Optional[Union[str, Path]] = None,
        grading_rules_path: Optional[Union[str, Path]] = None,
        prompts_dir: Optional[Union[str, Path]] = None,
        results_dir: Optional[Union[str, Path]] = None,
        transcripts_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.base_dir = PROJECT_ROOT
        self.grader = PilotGrader(
            tasks_path=tasks_path,
            reference_answers_path=reference_path,
            grading_rules_path=grading_rules_path,
        )
        self.prompt_loader = PromptLoader(prompts_dir=prompts_dir)
        self.results_dir = Path(results_dir) if results_dir else self.base_dir / "results"
        self.transcripts_dir = (
            Path(transcripts_dir) if transcripts_dir else self.base_dir / "transcripts"
        )

        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

    def run_experiment(
        self,
        client: GeminiClient,
        task_ids: Optional[Sequence[str]] = None,
        trials_per_task: int = 1,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        config: Optional[GenerationConfig] = None,
        experiment_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run an evaluation experiment sequentially across selected tasks and trials.

        Crash-resilient: each trial is flushed to JSONL immediately upon completion.
        """
        canonical_prompt_version = normalize_prompt_version(prompt_version)
        gen_cfg = config or client.default_config
        exp_id = experiment_id or f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        # Select tasks
        all_tasks = self.grader.tasks
        if task_ids:
            selected_task_ids = [t.strip().upper() for t in task_ids if t.strip().upper() in all_tasks]
            if not selected_task_ids:
                raise ValueError(f"None of the requested task IDs {task_ids} exist in {list(all_tasks.keys())}")
        else:
            selected_task_ids = sorted(list(all_tasks.keys()))

        # Paths for artifact recording
        config_file = self.results_dir / f"{exp_id}_config.json"
        trials_file = self.results_dir / f"{exp_id}_trials.jsonl"
        transcripts_file = self.transcripts_dir / f"{exp_id}_transcripts.jsonl"
        summary_file = self.results_dir / f"{exp_id}_summary.json"
        report_file = self.results_dir / f"{exp_id}_report.md"

        # Record experiment configuration
        exp_metadata = {
            "experiment_id": exp_id,
            "start_time_utc": datetime.now(timezone.utc).isoformat(),
            "model_provider": client.mock_handler and "mock" or "gemini",
            "exact_model_identifier": client.model_name,
            "prompt_version": canonical_prompt_version,
            "tasks_selected": selected_task_ids,
            "trials_per_task": trials_per_task,
            "total_planned_evaluations": len(selected_task_ids) * trials_per_task,
            "generation_config": gen_cfg.to_dict(),
            "note_on_determinism": "Hosted models are subject to backend cluster routing and may exhibit variance even with fixed seeds.",
        }
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(exp_metadata, f, indent=2)

        print(f"=== Starting Experiment: {exp_id} ===")
        print(f"Provider: {exp_metadata['model_provider']} | Model: {client.model_name}")
        print(f"Tasks: {len(selected_task_ids)} | Trials per task: {trials_per_task} | Total: {len(selected_task_ids) * trials_per_task}")
        print(f"Recording trials to: {trials_file}")
        print("-" * 60)

        trial_records: List[Dict[str, Any]] = []

        total_evals = len(selected_task_ids) * trials_per_task
        eval_counter = 0

        for trial_num in range(1, trials_per_task + 1):
            for task_id in selected_task_ids:
                eval_counter += 1
                task = all_tasks[task_id]
                ref = self.grader.reference_answers[task_id]

                # Format task prompt (strict isolation: NEVER includes reference answers)
                prompt_text = self.prompt_loader.format_task_prompt(task, version=canonical_prompt_version)

                # Execute model call
                print(f"[{eval_counter}/{total_evals}] Task {task_id} (Trial {trial_num}/{trials_per_task})...", end=" ", flush=True)
                model_resp: ModelResponse = client.generate(prompt_text, config=gen_cfg)

                timestamp_utc = datetime.now(timezone.utc).isoformat()

                # Evaluate response with deterministic grader
                if model_resp.is_api_error:
                    parsed_json = None
                    is_valid_json = False
                    # API failure: score 0 with error details
                    grader_result = self.grader.grade(
                        model_response="",
                        reference_answer=ref,
                        task=task,
                    )
                    grader_result.errors.append(f"API Error: {model_resp.api_error_details}")
                    print(f"API ERROR ({model_resp.api_error_details})")
                else:
                    parsed_json, is_valid_json, _ = safe_parse_json(model_resp.raw_text)
                    grader_result = self.grader.grade(
                        model_response=model_resp.raw_text,
                        reference_answer=ref,
                        task=task,
                    )
                    status_icon = "PASS" if grader_result.total_score == 100.0 else f"{grader_result.total_score:.1f}pts"
                    print(f"{status_icon} (Latency: {model_resp.latency_ms:.0f}ms)")

                # Build record
                record = {
                    "experiment_id": exp_id,
                    "task_id": task_id,
                    "trial_number": trial_num,
                    "model_provider": client.mock_handler and "mock" or "gemini",
                    "exact_model_identifier": client.model_name,
                    "prompt_version": canonical_prompt_version,
                    "temperature": gen_cfg.temperature,
                    "generation_settings": gen_cfg.to_dict(),
                    "timestamp_utc": timestamp_utc,
                    "raw_model_response": model_resp.raw_text,
                    "parsed_json_response": parsed_json,
                    "is_valid_json": is_valid_json,
                    "api_error_details": model_resp.api_error_details,
                    "latency_ms": model_resp.latency_ms,
                    "total_latency_ms": model_resp.total_latency_ms,
                    "attempts": model_resp.attempts,
                    "attempt_history": model_resp.attempt_history,
                    "prompt_token_count": model_resp.prompt_token_count,
                    "candidates_token_count": model_resp.candidates_token_count,
                    "grader_result": grader_result.to_dict(),
                    "grader_validation_errors": grader_result.errors,
                }
                trial_records.append(record)

                # Append-safe flush to JSONL immediately
                with open(trials_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                # Append to transcript
                transcript_entry = {
                    "experiment_id": exp_id,
                    "task_id": task_id,
                    "trial_number": trial_num,
                    "timestamp_utc": timestamp_utc,
                    "prompt": prompt_text,
                    "raw_response": model_resp.raw_text,
                    "api_error": model_resp.api_error_details,
                }
                with open(transcripts_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(transcript_entry) + "\n")

        # Generate summary metrics
        summary = self._compute_experiment_summary(trial_records, exp_metadata)
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Generate markdown report
        md_report = self._format_markdown_report(summary, exp_metadata)
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(md_report)

        print("-" * 60)
        print(f"Experiment {exp_id} Complete!")
        print(f"Mean Score: {summary['overall']['mean_score']:.2f} / 100.0 | Verdict Accuracy: {summary['overall']['verdict_accuracy'] * 100:.1f}%")
        print(f"Summary JSON: {summary_file}")
        print(f"Markdown Report: {report_file}")

        return summary

    def _compute_experiment_summary(
        self,
        trial_records: List[Dict[str, Any]],
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Aggregate trial records into summary statistics."""
        if not trial_records:
            return {"total_trials": 0, "overall": {"mean_score": 0.0}}

        scores = [r["grader_result"]["total_score"] for r in trial_records]
        verdict_matches = [
            1 if r["grader_result"]["breakdown"]["verdict"]["is_correct"] else 0
            for r in trial_records
        ]
        conclusion_matches = [
            1 if r["grader_result"]["breakdown"]["conclusion_code"]["is_correct"] else 0
            for r in trial_records
        ]
        latencies = [r["latency_ms"] for r in trial_records if r["latency_ms"] > 0]

        # Per-task aggregation
        per_task: Dict[str, List[float]] = {}
        for r in trial_records:
            tid = r["task_id"]
            if tid not in per_task:
                per_task[tid] = []
            per_task[tid].append(r["grader_result"]["total_score"])

        task_summaries = {}
        for tid, t_scores in sorted(per_task.items()):
            task_summaries[tid] = {
                "trials": len(t_scores),
                "mean_score": round(sum(t_scores) / len(t_scores), 2),
                "min_score": min(t_scores),
                "max_score": max(t_scores),
            }

        return {
            "metadata": metadata,
            "end_time_utc": datetime.now(timezone.utc).isoformat(),
            "total_trials_completed": len(trial_records),
            "overall": {
                "mean_score": round(sum(scores) / len(scores), 2),
                "min_score": min(scores),
                "max_score": max(scores),
                "verdict_accuracy": round(sum(verdict_matches) / len(verdict_matches), 4),
                "conclusion_accuracy": round(sum(conclusion_matches) / len(conclusion_matches), 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            },
            "task_summaries": task_summaries,
        }

    def _format_markdown_report(
        self,
        summary: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> str:
        """Format experiment summary into markdown."""
        lines = []
        lines.append(f"# EvalClaim Experiment Report: {metadata['experiment_id']}")
        lines.append("")
        lines.append(f"- **Model**: `{metadata['exact_model_identifier']}` ({metadata['model_provider']})")
        lines.append(f"- **Prompt Version**: `{metadata['prompt_version']}`")
        lines.append(f"- **Temperature**: `{metadata['generation_config']['temperature']}`")
        lines.append(f"- **Seed**: `{metadata['generation_config'].get('seed')}`")
        lines.append(f"- **Total Trials**: {summary['total_trials_completed']}")
        lines.append(f"- **Timestamp (UTC)**: {metadata['start_time_utc']}")
        lines.append("")
        lines.append("## Overall Performance")
        lines.append("")
        o = summary.get("overall", {})
        lines.append(f"- **Mean Score**: **{o.get('mean_score', 0.0):.2f} / 100.0**")
        lines.append(f"- **Score Range**: [{o.get('min_score', 0.0):.1f}, {o.get('max_score', 0.0):.1f}]")
        lines.append(f"- **Verdict Accuracy**: **{o.get('verdict_accuracy', 0.0) * 100:.2f}%**")
        lines.append(f"- **Conclusion Code Accuracy**: {o.get('conclusion_accuracy', 0.0) * 100:.2f}%")
        lines.append(f"- **Average Latency**: {o.get('mean_latency_ms', 0.0):.1f} ms")
        lines.append("")
        lines.append("## Task Summary")
        lines.append("")
        lines.append("| Task ID | Trials | Mean Score | Min | Max |")
        lines.append("|---|---:|---:|---:|---:|")
        for tid, td in summary.get("task_summaries", {}).items():
            lines.append(f"| **{tid}** | {td['trials']} | {td['mean_score']:.2f} | {td['min_score']:.1f} | {td['max_score']:.1f} |")
        lines.append("")
        return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EvalClaim Model Evaluation Harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="gemini",
        choices=["gemini", "mock"],
        help="Model API provider to evaluate.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Exact model identifier to evaluate.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="all",
        help="Comma-separated task IDs (e.g., 'EC-001,EC-008') or 'all'.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of trials / repetitions per task.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for deterministic evaluation).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional fixed random seed where supported by API.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retries for transient API failures.",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default=DEFAULT_PROMPT_VERSION,
        choices=["v1", "v2", "evalclaim_v1", "evalclaim_v2"],
        help="Prompt version identifier ('v1', 'v2', 'evalclaim_v1', 'evalclaim_v2'). Default: evalclaim_v1.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform a mock dry run without making live network API calls.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    # Determine tasks to run
    if args.tasks.lower() == "all":
        selected_tasks = None
    else:
        selected_tasks = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]

    # Setup config
    cfg = GenerationConfig(
        temperature=args.temperature,
        seed=args.seed,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
    )

    harness = EvaluationHarness()

    if args.dry_run or args.provider == "mock":
        print("=== DRY RUN MODE: Using Mock Provider (Zero API charges) ===")
        # Mock handler that produces illustrative answers
        def mock_dry_run_handler(prompt: str, config: GenerationConfig) -> ModelResponse:
            mock_payload = {
                "verdict": "supported",
                "conclusion_code": "A_BETTER",
                "evidence_ids": ["E1", "E2", "E3"],
                "reason": "Mock dry run response for pipeline verification.",
            }
            return ModelResponse(
                raw_text=json.dumps(mock_payload),
                is_api_error=False,
                latency_ms=15.0,
                prompt_token_count=120,
                candidates_token_count=45,
            )

        client = GeminiClient(
            model_name=args.model,
            mock_handler=mock_dry_run_handler,
        )
    else:
        # Live Gemini Client
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            print("ERROR: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
            print("To run live evaluations, copy .env.example to .env and set your API key.", file=sys.stderr)
            print("Or run with --dry-run to test the pipeline without an API key.", file=sys.stderr)
            sys.exit(1)

        client = GeminiClient(
            api_key=api_key,
            model_name=args.model,
            default_config=cfg,
        )

    harness.run_experiment(
        client=client,
        task_ids=selected_tasks,
        trials_per_task=args.trials,
        prompt_version=args.prompt_version,
        config=cfg,
    )


if __name__ == "__main__":
    main()

