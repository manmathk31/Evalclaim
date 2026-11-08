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
import hashlib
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
        benchmark_version: str = "v5",
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        config: Optional[GenerationConfig] = None,
        experiment_id: Optional[str] = None,
        min_request_interval: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run an evaluation experiment sequentially across selected tasks and trials.

        Crash-resilient: each trial is flushed to JSONL immediately upon completion.
        """
        canonical_prompt_version = normalize_prompt_version(prompt_version)
        gen_cfg = config or client.default_config
        exp_id = experiment_id or f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        # Rate limiting pacing interval (seconds)
        if min_request_interval is not None:
            interval = max(0.0, float(min_request_interval))
        else:
            # 10 RPM limit requires at least 6.0s; 6.5s provides safety margin against clock drift/bursts
            # Mock mode uses 0.0s for instantaneous testing
            interval = 0.0 if client.mock_handler is not None else 6.5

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

        # Artifact collision prevention: abort if experiment ID already exists
        for artifact_path in [config_file, trials_file, summary_file, report_file, transcripts_file]:
            if artifact_path.exists():
                raise FileExistsError(
                    f"Experiment artifact already exists at '{artifact_path}'. "
                    f"Aborting experiment '{exp_id}' to prevent collision."
                )

        def compute_file_sha256(filepath: Union[str, Path]) -> str:
            p = Path(filepath)
            if not p.is_file():
                return "FILE_NOT_FOUND"
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()

        prompt_file = self.prompt_loader.prompts_dir / f"{canonical_prompt_version}.txt"
        task_path = self.grader.tasks_path
        ref_path = self.grader.reference_answers_path

        # Record experiment configuration
        exp_metadata = {
            "experiment_id": exp_id,
            "start_time_utc": datetime.now(timezone.utc).isoformat(),
            "model_provider": "mock" if client.mock_handler else "gemini",
            "is_mock_evaluation": bool(client.mock_handler),
            "exact_model_identifier": client.model_name,
            "benchmark_version": benchmark_version,
            "prompt_version": canonical_prompt_version,
            "min_request_interval_seconds": interval,
            "task_file": str(task_path.relative_to(PROJECT_ROOT) if task_path.is_relative_to(PROJECT_ROOT) else task_path),
            "task_file_sha256": compute_file_sha256(task_path),
            "reference_file": str(ref_path.relative_to(PROJECT_ROOT) if ref_path.is_relative_to(PROJECT_ROOT) else ref_path),
            "reference_file_sha256": compute_file_sha256(ref_path),
            "prompt_file": f"prompts/{canonical_prompt_version}.txt",
            "prompt_file_sha256": compute_file_sha256(prompt_file),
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
        print(f"Rate Limiting: {interval:.1f}s min interval between requests")
        print(f"Recording trials to: {trials_file}")
        print("-" * 60)

        trial_records: List[Dict[str, Any]] = []

        total_evals = len(selected_task_ids) * trials_per_task
        eval_counter = 0
        last_request_start = 0.0

        for trial_num in range(1, trials_per_task + 1):
            for task_id in selected_task_ids:
                eval_counter += 1
                task = all_tasks[task_id]
                ref = self.grader.reference_answers[task_id]

                # Format task prompt (strict isolation: NEVER includes reference answers)
                prompt_text = self.prompt_loader.format_task_prompt(task, version=canonical_prompt_version)

                # Rate limiting pacing: ensure we never exceed provider RPM limit (e.g. 15 RPM)
                if interval > 0.0 and last_request_start > 0.0:
                    elapsed = time.perf_counter() - last_request_start
                    if elapsed < interval:
                        time.sleep(interval - elapsed)

                last_request_start = time.perf_counter()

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
        if metadata.get("is_mock_evaluation"):
            lines.append("> [!WARNING]")
            lines.append("> **MOCK EVALUATION**: This run was executed using a synthetic mock provider. Results do NOT reflect actual LLM performance.")
            lines.append("")
        lines.append(f"- **Benchmark Version**: `{metadata.get('benchmark_version', 'unknown')}`")
        lines.append(f"- **Model**: `{metadata['exact_model_identifier']}` ({metadata['model_provider']})")
        lines.append(f"- **Prompt Version**: `{metadata['prompt_version']}`")
        lines.append(f"- **Temperature**: `{metadata['generation_config']['temperature']}`")
        lines.append(f"- **Seed**: `{metadata['generation_config'].get('seed')}`")
        lines.append(f"- **Total Trials**: {summary['total_trials_completed']}")
        lines.append(f"- **Timestamp (UTC)**: {metadata['start_time_utc']}")
        lines.append(f"- **Task File**: `{metadata.get('task_file')}` (SHA-256: `{metadata.get('task_file_sha256', '')[:16]}...`)")
        lines.append(f"- **Reference File**: `{metadata.get('reference_file')}` (SHA-256: `{metadata.get('reference_file_sha256', '')[:16]}...`)")
        lines.append(f"- **Prompt File**: `{metadata.get('prompt_file')}` (SHA-256: `{metadata.get('prompt_file_sha256', '')[:16]}...`)")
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
        default="mock",
        choices=["mock", "gemini"],
        help="Model provider to evaluate ('mock' for zero-cost offline validation, 'gemini' for live API calls).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite"),
        help="Exact model identifier to evaluate.",
    )
    parser.add_argument(
        "--benchmark-version",
        type=str,
        default="v5",
        choices=["pilot", "v3", "v4", "v5"],
        help="Benchmark suite version ('pilot' for 9-task baseline, 'v3' for 18-task expanded suite, 'v4' for 18-task evolution suite, 'v5' for 14-task real-paper suite).",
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
        help="Number of trials / repetitions per task (must be >= 1).",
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
        help="Maximum total API attempts (initial attempt + transient retries; default: 3).",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default=None,
        choices=["v1", "v2", "v3", "v4", "v4_neutral", "v5", "evalclaim_v1", "evalclaim_v2", "evalclaim_v3", "evalclaim_v4", "evalclaim_v4_neutral", "evalclaim_v5"],
        help="Prompt contract version. Defaults dynamically to 'v5' for benchmark v5, 'v4' for v4, 'v3' for v3, and 'v2' for pilot.",
    )
    parser.add_argument(
        "--min-request-interval",
        type=float,
        default=None,
        help="Minimum seconds between consecutive live API requests to respect provider rate limits (default: 6.5s for live Gemini to respect 10 RPM limit; 0s for mock).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform a mock dry run without making live network API calls (alias for --provider mock).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    # Validate trials count
    if args.trials <= 0:
        sys.stderr.write(f"ERROR: --trials must be an integer >= 1 (received {args.trials}).\n")
        sys.exit(1)

    # Resolve benchmark dataset paths and default prompt version
    if args.benchmark_version == "v5":
        tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v5_tasks.json"
        reference_path = PROJECT_ROOT / "reference" / "evalclaim_v5_answers.json"
        default_prompt = "evalclaim_v5"
    elif args.benchmark_version == "v4":
        tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v4_tasks.json"
        reference_path = PROJECT_ROOT / "reference" / "evalclaim_v4_answers.json"
        default_prompt = "evalclaim_v4"
    elif args.benchmark_version == "v3":
        tasks_path = PROJECT_ROOT / "tasks" / "evalclaim_v3_tasks.json"
        reference_path = PROJECT_ROOT / "reference" / "evalclaim_v3_answers.json"
        default_prompt = "evalclaim_v3"
    elif args.benchmark_version == "pilot":
        tasks_path = PROJECT_ROOT / "tasks" / "pilot_tasks.json"
        reference_path = PROJECT_ROOT / "reference" / "pilot_answers.json"
        default_prompt = "evalclaim_v2"
    else:
        sys.stderr.write(f"ERROR: Unsupported benchmark version '{args.benchmark_version}'.\n")
        sys.exit(1)

    # Resolve and validate prompt version
    if args.prompt_version is None:
        resolved_prompt = default_prompt
    else:
        resolved_prompt = normalize_prompt_version(args.prompt_version)

    # Incompatibility checks between benchmark suite and prompt version
    if args.benchmark_version == "pilot" and resolved_prompt not in ["evalclaim_v1", "evalclaim_v2"]:
        sys.stderr.write(
            f"ERROR: Incompatible configuration: benchmark 'pilot' (9 tasks) cannot be paired with "
            f"prompt '{resolved_prompt}'. Use prompt 'v2' or 'v1' for pilot.\n"
        )
        sys.exit(1)
    if args.benchmark_version == "v3" and resolved_prompt != "evalclaim_v3":
        sys.stderr.write(
            f"ERROR: Incompatible configuration: expanded benchmark 'v3' (18 tasks) cannot be paired with "
            f"prompt '{resolved_prompt}'. Use prompt 'v3' for benchmark v3.\n"
        )
        sys.exit(1)
    if args.benchmark_version == "v4" and resolved_prompt not in ["evalclaim_v4", "evalclaim_v4_neutral"]:
        sys.stderr.write(
            f"ERROR: Incompatible configuration: evolution benchmark 'v4' (18 tasks) cannot be paired with "
            f"prompt '{resolved_prompt}'. Use prompt 'v4' or 'v4_neutral' for benchmark v4.\n"
        )
        sys.exit(1)
    if args.benchmark_version == "v5" and resolved_prompt != "evalclaim_v5":
        sys.stderr.write(
            f"ERROR: Incompatible configuration: benchmark 'v5' (14 tasks) cannot be paired with "
            f"prompt '{resolved_prompt}'. Use prompt 'v5' for benchmark v5.\n"
        )
        sys.exit(1)

    # Initialize evaluation harness with resolved paths
    harness = EvaluationHarness(tasks_path=tasks_path, reference_path=reference_path)
    available_tasks = harness.grader.tasks

    # Determine and validate task selection strictly
    if args.tasks.strip().lower() == "all":
        selected_tasks = sorted(list(available_tasks.keys()))
    else:
        raw_tokens = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]
        if not raw_tokens:
            sys.stderr.write("ERROR: --tasks argument was provided but contained no valid task IDs.\n")
            sys.exit(1)

        # Check for duplicates
        seen_tasks = set()
        duplicates = []
        for t in raw_tokens:
            if t in seen_tasks:
                duplicates.append(t)
            seen_tasks.add(t)
        if duplicates:
            sys.stderr.write(f"ERROR: Duplicate task IDs specified in --tasks: {duplicates}\n")
            sys.exit(1)

        # Check for unknown task IDs
        unknown_tasks = [t for t in raw_tokens if t not in available_tasks]
        if unknown_tasks:
            sys.stderr.write(
                f"ERROR: Unknown task IDs: {unknown_tasks}. "
                f"Available tasks in benchmark '{args.benchmark_version}': {sorted(list(available_tasks.keys()))}\n"
            )
            sys.exit(1)
        selected_tasks = raw_tokens

    # Setup GenerationConfig
    cfg = GenerationConfig(
        temperature=args.temperature,
        seed=args.seed,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
    )

    is_mock = args.dry_run or (args.provider == "mock")

    # Announcement banner
    print("=" * 60)
    print("EvalClaim Evaluation Plan")
    print("=" * 60)
    print(f"Benchmark Version: {args.benchmark_version} ({len(available_tasks)} tasks in dataset)")
    print(f"Prompt Version   : {resolved_prompt}")
    print(f"Provider         : {'mock' if is_mock else 'gemini'}")
    print(f"Model Identifier : {args.model}")
    print(f"Selected Tasks   : {len(selected_tasks)} tasks -> {selected_tasks}")
    print(f"Trials Per Task  : {args.trials}")
    print(f"Planned Calls    : {len(selected_tasks) * args.trials}")
    print("=" * 60)

    if is_mock:
        print(">>> MOCK RUN: Using synthetic mock provider (Zero network/API calls) <<<")
        if resolved_prompt == "evalclaim_v5":
            mock_conclusion = "CLAIM_CONFIRMED_BY_REPORTED_RESULTS"
        elif resolved_prompt in ["evalclaim_v3", "evalclaim_v4", "evalclaim_v4_neutral"]:
            mock_conclusion = "MODEL_A_STATISTICALLY_SUPERIOR"
        else:
            mock_conclusion = "A_BETTER"

        def mock_dry_run_handler(prompt: str, config: GenerationConfig) -> ModelResponse:
            mock_payload = {
                "verdict": "supported",
                "conclusion_code": mock_conclusion,
                "evidence_ids": ["E1", "E2"],
                "reason": "Synthetic mock response for harness verification.",
            }
            return ModelResponse(
                raw_text=json.dumps(mock_payload),
                is_api_error=False,
                latency_ms=10.0,
                prompt_token_count=120,
                candidates_token_count=40,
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
            print("Or run with --provider mock (default) or --dry-run to test without an API key.", file=sys.stderr)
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
        benchmark_version=args.benchmark_version,
        prompt_version=resolved_prompt,
        config=cfg,
        min_request_interval=args.min_request_interval,
    )


if __name__ == "__main__":
    main()

