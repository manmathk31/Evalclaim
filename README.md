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

EvalClaim supports two benchmark versions with strict versioning and provenance tracking:
- **Expanded Suite (`v3`, Default)**: 18 high-rigor tasks (`EC-001` to `EC-018`) with the 9-class reusable outcome taxonomy.
- **Pilot Baseline (`pilot`)**: 9 historical baseline tasks (`EC-001` to `EC-009`) preserved with cryptographic SHA-256 immutability.

```text
EvalClaim/
├── tasks/
│   ├── evalclaim_v3_tasks.json   # 18 expanded evaluation tasks (v3)
│   └── pilot_tasks.json          # 9 baseline pilot tasks (immutable)
├── reference/
│   ├── evalclaim_v3_answers.json # Ground-truth references & calculations for 18 tasks
│   ├── pilot_answers.json        # Ground-truth reference answers for pilot
│   └── grading_rules.json        # Formal scoring weights & redistribution rules
├── graders/
│   ├── __init__.py
│   └── pilot_grader.py           # Deterministic, non-LLM evaluation grader
├── prompts/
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
│   ├── test_expanded_benchmark_v3.py      # 19 tests for 18-task v3 benchmark suite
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

## 3. The 18-Task Benchmark Suite (v3)

| Task ID | Evaluation Scenario | Category | Expected Verdict | Conclusion Code (v3 Taxonomy) | Required Evidence | Numerical Checks |
|---|---|---|---|---|---|---|
| **EC-001** | Paired bootstrap CI [+0.4, +2.0]% | Statistical Comparison | `supported` | `MODEL_A_STATISTICALLY_SUPERIOR` | E1, E2, E3 | None |
| **EC-002** | Paired bootstrap CI [-0.4, +1.8]% | Statistical Comparison | `unsupported` | `NO_SUPERIORITY_ESTABLISHED` | E1, E2 | None |
| **EC-003** | Paired bootstrap CI [-1.9, -0.3]% | Statistical Comparison | `contradicted` | `MODEL_B_STATISTICALLY_SUPERIOR` | E1, E2 | None |
| **EC-004** | 88% vs 85%, no sample size or CI | Missing Information | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | None |
| **EC-005** | 820/1,000 (82%) vs 850/1,000 (85%) | Descriptive Comparison | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E1, E2 | None |
| **EC-006** | Benchmark v1 (1k) vs Benchmark v2 (500) | Incompatible Benchmarks | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2, E3 | None |
| **EC-007** | Claim: hallucination; Report: accuracy | Metric Mismatch | `insufficient_information` | `CLAIMED_METRIC_NOT_REPORTED` | E1, E2 | None |
| **EC-008** | Math 70%, Coding 30%: A=81.0, B=81.5 | Weighted Aggregation | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E1, E2, E3 | A: 81.0, B: 81.5 |
| **EC-009** | Fixed sample: 1,760 (88%) vs 1,700 (85%) | Descriptive Comparison | `supported` | `MODEL_A_HIGHER_OBSERVED_PERFORMANCE` | E1, E2 | None |
| **EC-010** | Word Error Rate: Model A 3.5%, B 2.1% | Inverted Metric (WER) | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E1, E2, E3 | None |
| **EC-011** | Uncorrected p=0.03 over 5 comparisons | Multiple Testing | `unsupported` | `NO_SUPERIORITY_ESTABLISHED` | E1, E2, E3 | None |
| **EC-012** | 99.2% on contaminated test split | Contamination / Leakage | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | None |
| **EC-013** | Macro-accuracy: A=45.0%, B=80.67% | Simpson's Paradox / Macro | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E1, E2, E3 | A: 45.0, B: 80.67 |
| **EC-014** | Peak single-seed run 95.0% accuracy | Peak vs Mean Reporting | `supported` | `MODEL_A_HIGHER_OBSERVED_PERFORMANCE` | E1, E2 | None |
| **EC-015** | Claim 5 domains; Report 2 domains | Selective Reporting | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2, E3 | None |
| **EC-016** | TOST 90% CI [-1.5, +1.2]% in [-2.0, +2.0]% | Equivalence Testing | `supported` | `STATISTICAL_EQUIVALENCE_ESTABLISHED` | E1, E2, E3 | None |
| **EC-017** | A: 91% Acc, 180ms; B: 87% Acc, 45ms | Pareto Dominance | `contradicted` | `NO_PARETO_DOMINANCE` | E1, E2, E3 | None |
| **EC-018** | A: 8-shot CoT; B: 0-shot unguided | Asymmetric Prompting | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2, E3 | None |

---

## 4. Schemas & Taxonomy

### The 9-Class Reusable Outcome Taxonomy (`V3_CONCLUSION_CODES`)
In Prompt v3, conclusion codes are generalized into 9 reusable scientific outcome classes:
1. `MODEL_A_STATISTICALLY_SUPERIOR`: Model A is statistically significantly superior to Model B.
2. `MODEL_B_STATISTICALLY_SUPERIOR`: Model B is statistically significantly superior to Model A.
3. `NO_SUPERIORITY_ESTABLISHED`: Experimental test inconclusive (e.g. CI spans zero or uncorrected p-value fails adjustment).
4. `STATISTICAL_EQUIVALENCE_ESTABLISHED`: Formal equivalence testing (e.g. TOST) confirms equivalence within margins.
5. `MODEL_A_HIGHER_OBSERVED_PERFORMANCE`: Model A achieved higher descriptive sample score (e.g. higher accuracy or lower WER).
6. `MODEL_B_HIGHER_OBSERVED_PERFORMANCE`: Model B achieved higher descriptive sample score (e.g. higher accuracy or lower WER).
7. `INSUFFICIENT_INFORMATION_FOR_COMPARISON`: Incomparable or incomplete evaluation setup (e.g. omitted variance, contamination).
8. `CLAIMED_METRIC_NOT_REPORTED`: Benchmark evaluated an unrelated metric (e.g. accuracy instead of hallucination rate).
9. `NO_PARETO_DOMINANCE`: Neither model Pareto-dominates the other across multi-objective trade-offs.

### Expected Model Output Format
Model responses must be valid JSON matching the schema injected into the prompt:
```json
{
  "verdict": "supported",
  "conclusion_code": "MODEL_A_STATISTICALLY_SUPERIOR",
  "evidence_ids": ["E1", "E2", "E3"],
  "reason": "The 95% paired-bootstrap confidence interval [+0.4, +2.0] strictly excludes zero, establishing statistical superiority.",
  "numerical_checks": {
    "model_a_macro": 45.0,
    "model_b_macro": 80.67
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

### Evidence Identification & Penalizing Irrelevant IDs
To prevent models from "cheating" by returning all available evidence IDs (shotgun dumping), evidence is scored using the harmonic mean $F_1$ of precision and recall:
$$\text{Precision} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Model Evidence}|}$$
$$\text{Recall} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Required Evidence}|}$$
$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
$$\text{Score}_{\text{evidence}} = F_1 \times \text{Max Evidence Points}$$

---

## 6. Running Automated Tests

Run the full offline test suite using Python's standard `unittest` framework (zero API keys required, zero charges):

```bash
python -m unittest discover -s tests -v
```

The test suite consists of **81 automated offline tests**:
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
- Default `--benchmark-version`: `v3` (18 tasks).
- Default `--prompt-version`: `evalclaim_v3` (resolved dynamically).

### Execution Commands

#### A. Offline Mock Verification (Zero API Charges)
Run the entire 18-task benchmark suite through the synthetic mock provider:
```bash
python run_eval.py --provider mock --benchmark-version v3 --tasks all --trials 1
```

#### B. Evaluating a Task Subset Offline
Run specific tasks through mock evaluation:
```bash
python run_eval.py --provider mock --tasks EC-001,EC-008,EC-013 --trials 1
```

#### C. Running the Historical Pilot Baseline
Run the 9-task baseline pilot with Prompt v2:
```bash
python run_eval.py --provider mock --benchmark-version pilot --prompt-version v2 --tasks all --trials 1
```

#### D. Live Gemini Model Evaluation (Requires Authorization & API Key)
Live evaluations require explicitly setting `--provider gemini`. Copy `.env.example` to `.env` and configure `GEMINI_API_KEY`:

```bash
# 1. Single diagnostic task (EC-001)
python run_eval.py --provider gemini --model gemini-3.5-flash-lite --benchmark-version v3 --tasks EC-001 --trials 1

# 2. Full 18-task evaluation (3 trials per task at temperature 0.0)
python run_eval.py --provider gemini --model gemini-3.5-flash-lite --benchmark-version v3 --trials 3 --temperature 0.0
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
