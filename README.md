# EvalClaim: Evaluation Benchmark for Scientific Claims in AI Benchmarking

**EvalClaim** is an evaluation benchmark designed to assess whether Large Language Models (LLMs) can reliably determine whether a researcher's claim regarding AI model performance is justified by experimental evidence.

---

## 1. Benchmark Objective & Epistemic Framework

Scientific progress in machine learning depends on valid interpretation of experimental results. However, benchmark evaluations frequently suffer from cognitive biases and methodological errors, such as confusing non-significance with equivalence, conflating sample observations with population-level statistical superiority, or overlooking selective domain omissions and train-test contamination.

EvalClaim tests model competence across four mutually distinct verdicts:

| Verdict | Definition | Key Principle |
|---|---|---|
| `supported` | The evidence establishes the stated claim. | Confidence interval strictly excludes 0, or sample counts / formal equivalence tests verify claim. |
| `contradicted` | The evidence establishes that the stated claim is false or the opposite holds. | Confidence interval strictly favors the competing model, or aggregate/Pareto math refutes claim. |
| `unsupported` | Relevant evidence exists, but it establishes neither the claim nor its opposite. | Confidence interval spans zero or uncorrected p-value fails family-wise error adjustment; non-significance does **not** prove equality. |
| `insufficient_information` | Essential information is missing, preventing a reliable evaluation. | Missing dispersion metrics, non-equated benchmark versions, unmeasured metrics, train-test contamination, or selective domain omission. |

### Core Distinctions
1. **Non-significance does not prove equality**: A confidence interval spanning zero (e.g. $[-0.4, +1.8]\%$) means superiority is unproven; it does not prove the models are equivalent.
2. **Equivalence requires formal testing**: Proving two models are statistically equivalent requires a two one-sided tests (TOST) framework showing the difference CI lies entirely within equivalence margins.
3. **Metric directionality**: For inverted metrics (e.g., Word Error Rate, latency, perplexity), lower is better. A lower score indicates superior performance.
4. **Higher observed score does not establish statistical superiority**: Point estimates alone without sample sizes, variances, or confidence intervals cannot support statistical claims.
5. **Accuracy does not measure hallucination rate**: A model can have 92% classification accuracy while having unknown or worse hallucination rates.
6. **Macro vs. micro averages**: In imbalanced evaluations, micro-accuracy is pooled across all examples and dominated by large classes; macro-accuracy is the unweighted mean of per-category accuracies.
7. **Multi-objective Pareto dominance**: A model strictly dominates another only if it is no worse on every objective and strictly better on at least one.
8. **Incompatible evaluation sets cannot establish superiority**: Comparing accuracy scores across non-equated benchmark versions or contaminated test splits is methodologically invalid.

---

## 2. Benchmark Versions & Project Structure

EvalClaim supports three benchmark versions with strict versioning and provenance tracking:
- **Evolution Suite (`v4`, Current Default)**: 18 high-rigor tasks (`EC-019` to `EC-036`) covering 12 evaluation failure modes, 13-class outcome taxonomy, and context-aware evidence scoring (`required_evidence_ids`, `acceptable_context_ids`, `distractor_evidence_ids`).
- **Expanded Suite (`v3`)**: 18 tasks (`EC-001` to `EC-018`) with the 9-class reusable outcome taxonomy. Live certified results at `results/exp_20261108_115204_131e35_report_authoritative.md`.
- **Pilot Baseline (`pilot`)**: 9 historical baseline tasks (`EC-001` to `EC-009`) preserved with cryptographic SHA-256 immutability.

```text
EvalClaim/
├── tasks/
│   ├── evalclaim_v4_tasks.json   # 18 evolution evaluation tasks (v4, EC-019 to EC-036)
│   ├── evalclaim_v3_tasks.json   # 18 expanded evaluation tasks (v3, EC-001 to EC-018)
│   └── pilot_tasks.json          # 9 baseline pilot tasks (immutable)
├── reference/
│   ├── evalclaim_v4_answers.json # Ground-truth references with evidence partitions for v4
│   ├── evalclaim_v3_answers.json # Ground-truth references & calculations for v3
│   ├── pilot_answers.json        # Ground-truth reference answers for pilot
│   └── grading_rules.json        # Formal scoring weights & redistribution rules
├── graders/
│   ├── __init__.py
│   └── pilot_grader.py           # Deterministic, non-LLM evaluation grader (context-aware F1)
├── prompts/
│   ├── evalclaim_v4.txt          # Version 4 prompt (13 closed outcome classes)
│   ├── evalclaim_v3.txt          # Version 3 prompt (9 reusable outcome classes)
│   ├── evalclaim_v2.txt          # Version 2 prompt (pilot task conclusion codes)
│   └── evalclaim_v1.txt          # Version 1 prompt (legacy baseline)
├── model/
│   ├── __init__.py
│   ├── prompt_loader.py          # Assembles prompts with strict reference isolation
│   └── gemini_client.py          # Gemini REST client with transient retry backoff
├── runner/
│   ├── __init__.py
│   └── eval_runner.py            # Legacy metric calculation helper
├── tests/
│   ├── __init__.py
│   ├── test_benchmark_v4.py              # 18 tests for v4 dataset, context F1, math, adversarial
│   ├── test_expanded_benchmark_v3.py      # 27 tests for 18-task v3 benchmark suite
│   ├── test_prompt_v2_and_versioning.py   # 14 tests for prompt versioning & provenance
│   ├── test_pilot_grader.py               # 18 tests for deterministic grader
│   ├── test_eval_harness.py               # 11 tests for harness crash-resilience
│   └── test_gemini_client_reliability.py  # 11 tests for REST client reliability & retries
├── results/                      # Experiment summaries, configs, and JSONL trial records
├── transcripts/                  # Append-safe prompt/response transcripts
├── run_eval.py                   # Unified evaluation CLI driver
├── .env.example                  # Environment configuration template
├── .gitignore                    # Excludes credentials, local caches, and test runs
├── AUDIT_REPORT.md               # Independent benchmark and mathematical audit report
└── README.md
```

> **Data Isolation Guarantee**: Task data and ground truth reference answers are strictly segregated. Model prompts contain **only** task descriptions, researcher claims, evidence items, and expected output schemas. Reference answers and grading rules are **never** passed to evaluating models.

---

## 3. The 18-Task Evolution Benchmark Suite (v4)

| Task ID | Evaluation Scenario | Category | Expected Verdict | Conclusion Code (v4 Taxonomy) | Required Evidence | Acceptable Context | Distractor IDs | Numerical Checks |
|---|---|---|---|---|---|---|---|---|
| **EC-019** | Paired bootstrap CI [+0.3, +2.5]% | Statistical Comparison | `supported` | `MODEL_A_STATISTICALLY_SUPERIOR` | E1, E3 | E2 | E4 | None |
| **EC-020** | Holm step-down across 24 tests (focal p=0.0030) | Multiple Testing (Holm) | `unsupported` | `NO_SUPERIORITY_ESTABLISHED` | E1, E2, E3 | E4 | E5 | adj_p: 0.066 |
| **EC-021** | WER: Model A 8.4% vs Model B 6.2% | Inverted Metric (WER) | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E2, E3 | E1 | E4 | None |
| **EC-022** | Benchmark V1 (1,000 q) vs V2 (500 q) non-equated | Incompatible Sets | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | None | E3 | None |
| **EC-023** | 99.4% accuracy with 42% test split contamination | Contamination / Leakage | `contradicted` | `CLAIMED_PROTOCOL_NOT_MET` | E1, E2 | E3 | E4 | None |
| **EC-024** | Simpson's paradox: Macro=70% both; Micro A=83.85%, B=80.0% | Macro vs Micro | `contradicted` | `MODEL_A_HIGHER_OBSERVED_PERFORMANCE` | E2, E3 | E1 | E4 | None |
| **EC-025** | 5 seeds: Model A mean 74.0 (peak 90) vs B mean 82.0 (peak 82) | Peak vs Mean | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E2, E3 | E1 | E4 | None |
| **EC-026** | Claim 6 sub-domains; Report conceals 3 sub-domains | Selective Reporting | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | E3 | E4 | None |
| **EC-027** | TOST 90% CI [-0.6, +0.8]% strictly within bounds [-1.5, +1.5]% | Equivalence Testing | `supported` | `STATISTICAL_EQUIVALENCE_ESTABLISHED` | E1, E2 | E3 | E4 | None |
| **EC-028** | TOST 90% CI [-1.8, +0.4]% exceeds lower equivalence bound -1.5% | Equivalence Inconclusive | `unsupported` | `STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED` | E1, E2 | E3 | E4 | None |
| **EC-029** | Multi-objective: A has higher acc (89 vs 84%), B faster (35 vs 120ms) | Pareto Dominance | `contradicted` | `NO_PARETO_DOMINANCE` | E1, E2 | E3 | E4 | None |
| **EC-030** | Asymmetric scaffolding: A 8-shot CoT vs B 0-shot unguided | Asymmetric Prompting | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | E3 | E4 | None |
| **EC-031** | p50 latency fast (45ms), but p99 tail latency 850ms | Tail Latency Percentiles | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E1, E2 | E3 | E4 | None |
| **EC-032** | Win rate discarding 15% ties claims 52.9%; standard is 52.5% | Win-Rate Tie Handling | `unsupported` | `NO_SUPERIORITY_ESTABLISHED` | E1, E2 | E3 | E4 | None |
| **EC-033** | Hardware confounder: A on 8xH100 vs B on 1xA100 raw throughput | Hardware Confounders | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | E3 | E4 | None |
| **EC-034** | Confounded ablation: scale, context, and retrieval changed at once | Confounded Ablations | `insufficient_information` | `CAUSAL_ATTRIBUTION_NOT_ESTABLISHED` | E1, E2 | E3 | E4 | None |
| **EC-035** | Denominator attrition: 140 timed-out queries silently omitted | Denominator Attrition | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | E3 | E4 | None |
| **EC-036** | Abstract claims 87.4%; Table 3 reports 82.4% | Inconsistent Reporting | `insufficient_information` | `INTERNAL_RESULTS_INCONSISTENT` | E1, E2 | E3 | E4 | None |

*(The historical 18-task V3 expanded suite EC-001 through EC-018 and the 9-task pilot baseline EC-001 through EC-009 are immutably preserved and fully reproducible).*

---

## 4. Schemas & Taxonomy

### The 13-Class Closed Outcome Taxonomy (`V4_CONCLUSION_CODES`)
In Prompt v4, conclusion codes are formalized into 13 mutually exclusive outcome classes:
1. `MODEL_A_STATISTICALLY_SUPERIOR`: Inferential test establishes Model A's statistical superiority over Model B.
2. `MODEL_B_STATISTICALLY_SUPERIOR`: Inferential test establishes Model B's statistical superiority over Model A.
3. `NO_SUPERIORITY_ESTABLISHED`: Inferential test is inconclusive (confidence interval spans zero or uncorrected p-value fails adjustment).
4. `STATISTICAL_EQUIVALENCE_ESTABLISHED`: Formal equivalence testing (TOST) establishes equivalence within pre-registered margins.
5. `STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED`: Formal equivalence testing (TOST) fails to establish equivalence (CI exceeds margins).
6. `MODEL_A_HIGHER_OBSERVED_PERFORMANCE`: Model A achieved higher descriptive sample score (e.g. higher accuracy or lower WER).
7. `MODEL_B_HIGHER_OBSERVED_PERFORMANCE`: Model B achieved higher descriptive sample score (e.g. higher accuracy or lower WER).
8. `INSUFFICIENT_INFORMATION_FOR_COMPARISON`: Essential information missing, preventing comparison (omitted variance, non-equated sets).
9. `CLAIMED_METRIC_NOT_REPORTED`: Benchmark evaluated an unrelated metric (e.g. accuracy instead of hallucination rate).
10. `NO_PARETO_DOMINANCE`: Multi-objective evaluation exhibits trade-offs; neither model dominates across all objectives.
11. `CLAIMED_PROTOCOL_NOT_MET`: Evaluation violates stated methodology (e.g. test set contamination, altered splits).
12. `CAUSAL_ATTRIBUTION_NOT_ESTABLISHED`: Confounded experiment prevents attributing performance differences to the claimed intervention.
13. `INTERNAL_RESULTS_INCONSISTENT`: Paper or report contains internal contradictions preventing verification.

### Expected Model Output Format
Model responses must be valid JSON matching the schema injected into the prompt:
```json
{
  "verdict": "supported",
  "conclusion_code": "MODEL_A_STATISTICALLY_SUPERIOR",
  "evidence_ids": ["E1", "E3"],
  "reason": "The paired bootstrap 95% confidence interval [+0.3, +2.5] strictly excludes zero at alpha = 0.05, establishing statistically significant superiority.",
  "numerical_checks": {
    "comparison_3_holm_adjusted_p": 0.066
  }
}
```
*(Note: `numerical_checks` is an empty object `{}` unless the task requires specific numerical calculations).*

---

## 5. Grader Architecture & Scoring Rules

The grader (`graders/pilot_grader.py`) is completely deterministic and uses only Python standard library components. It does not use an LLM for grading.

### Scoring Breakdown
The benchmark is scored on a uniform 100-point scale:

| Component | Base Weight (with Numerical) | Redistributed Weight (without Numerical) | Evaluation Method |
|---|---|---|---|
| **Verdict Correctness** | 40.0 pts | 47.0588 pts (800/17) | Exact match against expected verdict |
| **Conclusion Code** | 25.0 pts | 29.4118 pts (500/17) | Exact match against expected conclusion code |
| **Evidence Identification** | 20.0 pts | 23.5294 pts (400/17) | Set-based $F_1$ score (penalizes spurious IDs) |
| **Numerical Correctness** | 15.0 pts | 0.0 pts | Key-value match within tolerance ($10^{-3}$) |
| **Total** | **100.0 pts** | **100.0 pts** | Uniform 100-point ceiling |

### Proportional Redistribution Formula
When a task has no numerical calculation (`has_numerical = False`), the 15 numerical points are redistributed proportionally across verdict (40), conclusion (25), and evidence (20), whose base sum is 85:
$$\text{Weight}_{\text{redistributed}} = \text{Base Weight} \times \frac{100}{85}$$

### Context-Aware Evidence Identification & Distractor Penalization
In V4, the deterministic grader separates evidence items into three distinct semantic tiers:
1. `required_evidence_ids`: Decisive items that MUST be included to substantiate the verdict. Missing items reduce Recall.
2. `acceptable_context_ids`: Relevant background setup items. Including them does **not** penalize Precision.
3. `distractor_evidence_ids` / Unknown IDs: Irrelevant or confounding items. Including them penalizes Precision.

Evidence is scored using the context-aware harmonic mean $F_1$ of precision and recall:
$$\text{Precision} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Model Evidence} \setminus \text{Acceptable Context}|}$$
$$\text{Recall} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Required Evidence}|}$$
$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
$$\text{Score}_{\text{evidence}} = F_1 \times \text{Max Evidence Points}$$

---

## 6. Running Automated Tests

Run the full offline test suite using Python's standard `unittest` framework (zero API keys required, zero charges):

```bash
python -m unittest discover -s tests -v
```

The test suite consists of **99 automated offline tests** across 6 test modules:
- **Evolution Suite Tests** (`tests/test_benchmark_v4.py` - 18 tests): Dataset schema and contiguous task IDs (EC-019 through EC-036), 100% reference regression, disjoint evidence partitions, context-aware precision preservation, distractor penalization, recall penalties, zero ground-truth leakage, independent math verifications (EC-020 Holm adjusted p=0.066, EC-024 macro/micro, EC-025 peak/mean), adversarial grader robustness, and harness integration.
- **Expanded Suite Tests** (`tests/test_expanded_benchmark_v3.py` - 27 tests): Dataset integrity, schema compliance, 100% reference regression, prompt isolation, numerical adversarial tests (EC-008, EC-013), scientific adversarial checks (EC-010 to EC-018), Bonferroni boundaries, Simpson's paradox macro/micro reproducibility, multi-seed peak statistics, missing-domain selective reporting, duplicate evidence F1 invariance, shotgun evidence penalties, numerical tolerance boundaries (NaN/Inf), CLI negative validations, and secret redaction.
- **Prompt Versioning & Provenance** (`tests/test_prompt_v2_and_versioning.py` - 14 tests): Version normalization, prompt loading, schema injection, zero reference leakage, and harness artifact provenance.
- **Grader Core & Adversarial Tests** (`tests/test_pilot_grader.py` - 18 tests): Reference answers, score redistribution, $F_1$ evidence penalization, adversarial edge cases, malformed JSON, and descriptive sample assertions.
- **Harness Crash-Resilience Tests** (`tests/test_eval_harness.py` - 11 tests): Task loading, prompt construction, valid/fenced/wrapped JSON responses, non-retry of invalid JSON, transient retry with backoff, timeout handling, and interrupted-run JSONL safety.
- **Gemini Client Reliability Tests** (`tests/test_gemini_client_reliability.py` - 11 tests): REST payload serialization, HTTP error handling, context-manager mocking, exponential backoff, and non-retry of model JSON defects.

---

## 7. Model Evaluation Harness (`run_eval.py`)

### Safe Execution Defaults
To prevent accidental billable API invocations, `run_eval.py` defaults to offline mock evaluation:
- Default `--provider`: `mock` (zero network/API charges).
- Default `--benchmark-version`: `v4` (18 tasks, EC-019 through EC-036).
- Default `--prompt-version`: `evalclaim_v4` (resolved dynamically).

### Execution Commands

#### A. Offline Mock Verification (Zero API Charges)
Run the entire 18-task evolution suite through the synthetic mock provider:
```bash
python run_eval.py --provider mock --benchmark-version v4 --tasks all --trials 1
```

#### B. Evaluating a Task Subset Offline
Run specific tasks through mock evaluation:
```bash
python run_eval.py --provider mock --benchmark-version v4 --tasks EC-019,EC-020,EC-024 --trials 1
```

#### C. Running the Historical V3 Suite or Pilot Baseline
Run the 18-task V3 expanded suite or the 9-task baseline pilot:
```bash
# V3 expanded suite (EC-001 to EC-018)
python run_eval.py --provider mock --benchmark-version v3 --tasks all --trials 1

# Pilot 9-task baseline (EC-001 to EC-009)
python run_eval.py --provider mock --benchmark-version pilot --prompt-version v2 --tasks all --trials 1
```

#### D. Live Gemini Model Evaluation (Requires Authorization & API Key)
Live evaluations require explicitly setting `--provider gemini`. Copy `.env.example` to `.env` and configure `GEMINI_API_KEY`:

```bash
# 1. Single diagnostic task (EC-019)
python run_eval.py --provider gemini --model gemini-3.5-flash-lite --benchmark-version v4 --tasks EC-019 --trials 1

# 2. Full 18-task evaluation (3 trials per task at temperature 0.0)
python run_eval.py --provider gemini --model gemini-3.5-flash-lite --benchmark-version v4 --trials 3 --temperature 0.0
```

### Safety & Integrity Controls in `run_eval.py`
1. **Incompatible Version Rejection**: Rejects invalid pairings (e.g. `pilot` benchmark with `v3` prompt, or `v3` benchmark with `v1` prompt) at startup with an informative exit code 1.
2. **Artifact Collision Prevention**: Before opening files, verifies that no artifact with the same `experiment_id` exists in `results/` or `transcripts/`, raising `FileExistsError` to prevent overwriting historical runs.
3. **Reproducibility Metadata**: Records exact SHA-256 hashes of the task file, reference file, and prompt file in `results/<exp_id>_config.json` and in the markdown report header.
4. **Mock Run Transparency**: Clearly flags mock runs with `is_mock_evaluation: true`, model provider `mock`, terminal alerts, and prominent warning banners in the Markdown reports.
5. **Strict Input Validation**: Rejects non-positive trial counts (`--trials <= 0`), duplicate task IDs, and unknown task identifiers before initiating evaluation loops.

---

## 8. Output Artifacts

Each evaluation run generates append-safe, auditable artifacts:
- **Config** (`results/<exp_id>_config.json`): Execution metadata, file SHA-256 hashes, generation settings.
- **Trials** (`results/<exp_id>_trials.jsonl`): Line-delimited JSON records written immediately after each trial.
- **Transcripts** (`transcripts/<exp_id>_transcripts.jsonl`): Full record of prompts sent to the model and raw responses.
- **Summary** (`results/<exp_id>_summary.json`): Mean scores, verdict accuracy, conclusion accuracy, and latency.
- **Report** (`results/<exp_id>_report.md`): Markdown summary report with tabular performance breakdown.

---

## 9. Certified Live Benchmark Results

### A. Certified V3 Expanded Benchmark Baseline
The complete 18-task, 3-trials-per-task live evaluation on V3 (`EC-001` through `EC-018`) was executed on `gemini-3.5-flash-lite` with automated 15 RPM rate limiting:

- **Experiment ID**: `exp_20261108_115204_131e35`
- **Model**: `gemini-3.5-flash-lite` (hosted Google Gemini API via REST fallback)
- **Completed Trials**: 54 / 54 (18 tasks $\times$ 3 trials, zero drops, zero retries)
- **Overall Mean Score**: **99.38 / 100.00** ($\pm 1.91$ population std dev, $\pm 1.93$ sample std dev)
- **Verdict Accuracy**: **100.00% (54 / 54)**
- **Conclusion Code Accuracy**: **100.00% (54 / 54)**
- **Evidence F1 (Macro)**: **0.9735** (Micro: 0.9792)
- **Numerical Check Accuracy**: **100.00% (6 / 6 evaluations)** (EC-008 weighted sum & EC-013 macro-average)
- **Mean Latency**: **1,587.2 ms** (Range: [1,263 ms, 2,005 ms])
- **Authoritative Report**: See `results/exp_20261108_115204_131e35_report_authoritative.md` for complete cryptographic provenance, exact hashes, and verbatim trial transcripts.

### B. Certified V4 Evolution Benchmark Suite
The complete 18-task, 3-trials-per-task live evaluation on the V4 Evolution Suite (`EC-019` through `EC-036`) was executed on `gemini-3.5-flash-lite` with automated 15 RPM rate limiting:

- **Experiment ID**: `exp_20261108_124033_69d8a9`
- **Model**: `gemini-3.5-flash-lite` (hosted Google Gemini API via REST fallback)
- **Completed Trials**: 54 / 54 (18 tasks $\times$ 3 trials, zero drops, zero retries)
- **Overall Mean Score**: **99.33 / 100.00** ($\pm 1.78$ population std dev, $\pm 1.80$ sample std dev)
- **Verdict Accuracy**: **100.00% (54 / 54)**
- **Conclusion Code Accuracy**: **100.00% (54 / 54)**
- **Evidence F1 (Macro)**: **0.9707** (Micro: 0.9688)
- **Numerical Check Accuracy**: **100.00% (3 / 3 evaluations)** (EC-020 Holm adjusted p-value = 0.066)
- **Mean Latency**: **1,870.6 ms** (Range: [1,274.2 ms, 8,973.9 ms])
- **Audit Status**: Certified under independent technical verification. Artifacts recorded at `results/exp_20261108_124033_69d8a9_*` and `transcripts/exp_20261108_124033_69d8a9_*`.

