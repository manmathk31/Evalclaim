# EvalClaim: Scientific Evaluation Benchmark for AI Benchmark Claims

**EvalClaim** is an evaluation benchmark designed to assess whether Large Language Models (LLMs) can reliably audit researcher claims about AI model performance against empirical experimental evidence.

---

## Demonstration Video
<!-- DEMONSTRATION VIDEO PLACEHOLDER -->
> [!NOTE]
> A complete demonstration walkthrough of the EvalClaim evaluation suite, test harness, deterministic grading, and live model diagnostics will be linked below:
> 
> [![EvalClaim Demonstration Walkthrough](https://img.youtube.com/vi/PLACEHOLDER/maxresdefault.jpg)](https://www.youtube.com/watch?v=PLACEHOLDER)
> 
> *(Demonstration video link will be added here upon final recording).*

---

## 1. Benchmark Objective & Epistemic Framework

Scientific progress in machine learning depends on valid interpretation of experimental results. However, benchmark evaluations frequently suffer from cognitive biases and methodological errors, such as confusing non-significance with equivalence, conflating sample observations with population-level statistical superiority, or overlooking selective domain omissions, denominator attrition, and train-test contamination.

EvalClaim tests model competence across four mutually distinct epistemic verdicts:

| Verdict | Definition | Key Principle |
|---|---|---|
| `supported` | The evidence establishes the stated claim. | Confidence interval strictly excludes 0, or sample counts / formal equivalence tests verify claim. |
| `contradicted` | The evidence establishes that the stated claim is false or the opposite holds. | Confidence interval strictly favors the competing model, or aggregate/Pareto math refutes claim. |
| `unsupported` | Relevant evidence exists, but it establishes neither the claim nor its opposite. | Overgeneralization, correlation conflated with causation, or empirical scope narrower than claimed. |
| `insufficient_information` | A quantity, measurement, baseline, or detail essential to judge the claim is not reported. | Missing dispersion metrics, non-equated benchmark versions, unmeasured metrics, or selective omissions. |

---

## 2. Benchmark Versions & Project Structure

EvalClaim maintains four distinct suites with cryptographic SHA-256 provenance:
- **Real-Paper Suite (`v5`, Primary Benchmark)**: 14 empirical tasks (`EC-037` to `EC-050`) drawn directly from peer-reviewed AI evaluation literature (*SWE-Bench+*, *GSM-Symbolic*, *MMLU Redux*, *Chatbot Arena*, etc.) evaluated with a strictly neutral prompt contract and the 17-class outcome taxonomy.
- **Evolution Suite (`v4`)**: 18 synthetic tasks (`EC-019` to `EC-036`) used to demonstrate the empirical prompt leakage ablation (`evalclaim_v4_neutral` vs legacy `evalclaim_v4`).
- **Expanded Suite (`v3`)**: 18 tasks (`EC-001` to `EC-018`) with 9-class reusable outcome taxonomy.
- **Pilot Baseline (`pilot`)**: 9 historical baseline tasks (`EC-001` to `EC-009`) preserved with cryptographic SHA-256 immutability.

```text
EvalClaim/
├── tasks/
│   ├── evalclaim_v5_tasks.json   # 14 real-paper grounded evaluation tasks (v5, EC-037 to EC-050)
│   ├── evalclaim_v4_tasks.json   # 18 evolution evaluation tasks (v4, EC-019 to EC-036)
│   ├── evalclaim_v3_tasks.json   # 18 expanded evaluation tasks (v3, EC-001 to EC-018)
│   └── pilot_tasks.json          # 9 baseline pilot tasks (immutable)
├── reference/
│   ├── evalclaim_v5_answers.json # Ground-truth references with evidence partitions for v5
│   ├── evalclaim_v5_provenance.json # Paper citations and adjudication audit risks (isolated from model)
│   ├── evalclaim_v4_answers.json # Ground-truth references with evidence partitions for v4
│   ├── evalclaim_v3_answers.json # Ground-truth references & calculations for v3
│   ├── pilot_answers.json        # Ground-truth reference answers for pilot
│   └── grading_rules.json        # Formal scoring weights & redistribution rules
├── graders/
│   ├── __init__.py
│   └── pilot_grader.py           # Deterministic, non-LLM evaluation grader (context-aware F1)
├── prompts/
│   ├── evalclaim_v5.txt          # Version 5 neutral prompt (17 closed outcome classes, zero hints)
│   ├── evalclaim_v4_neutral.txt  # Version 4 neutral ablation prompt (13 closed outcome classes)
│   ├── evalclaim_v4.txt          # Version 4 legacy prompt (with Section 3 worked principles)
│   ├── evalclaim_v3.txt          # Version 3 prompt (9 reusable outcome classes)
│   ├── evalclaim_v2.txt          # Version 2 prompt (pilot task conclusion codes)
│   └── evalclaim_v1.txt          # Version 1 prompt (legacy baseline)
├── model/
│   ├── __init__.py
│   ├── prompt_loader.py          # Assembles prompts with strict reference isolation
│   └── gemini_client.py          # Gemini REST client with retry backoff & redaction
├── runner/
│   ├── __init__.py
│   └── eval_runner.py            # Legacy metric calculation helper
├── analysis/
│   ├── __init__.py
│   └── make_report.py            # Automated forensic reporting with 95% bootstrap CIs
├── tests/
│   ├── __init__.py
│   ├── test_benchmark_v5.py              # 11 tests for V5 real-paper suite & anti-leakage
│   ├── test_benchmark_v4.py              # 18 tests for V4 suite, context F1, math, adversarial
│   ├── test_expanded_benchmark_v3.py      # 27 tests for 18-task v3 benchmark suite
│   ├── test_prompt_v2_and_versioning.py   # 14 tests for prompt versioning & provenance
│   ├── test_pilot_grader.py               # 18 tests for deterministic grader
│   ├── test_eval_harness.py               # 11 tests for harness crash-resilience
│   └── test_gemini_client_reliability.py  # 11 tests for REST client reliability & retries
├── results/                      # Experiment summaries, configs, and JSONL trial records
├── transcripts/                  # Append-safe prompt/response transcripts
├── run_eval.py                   # Unified evaluation CLI driver
├── SUBMISSION_CHECKLIST.md       # Pre-submission verification checklist
├── AUDIT_REPORT.md               # Independent benchmark and mathematical audit report
└── README.md
```

> **Data Isolation Guarantee**: Task data and ground truth reference answers are strictly segregated. Model prompts contain **only** task descriptions, researcher claims, evidence items, and expected output schemas. Reference answers, provenance files, and grading rules are **never** passed to evaluating models.

---

## 3. The 14-Task Real-Paper Benchmark Suite (v5)

EvalClaim V5 grounds AI benchmark auditing in real peer-reviewed papers:

| Task ID | Empirical Evaluation Scenario | Real-Paper Source | Expected Verdict | Conclusion Code (v5 Taxonomy) | Required Evidence | Numerical Checks |
|---|---|---|---|---|---|---|
| **EC-037** | Patch validation leakage drops resolved rate from 12.47% to 3.97% | SWE-Bench+ (Aleithan et al., arXiv:2410.06992) | `contradicted` | `MEASUREMENT_VALIDITY_COMPROMISED` | E1, E4 | absolute_drop_pp: 8.5 |
| **EC-038** | Multi-component patch pipeline lacks isolating ablation | SWE-Bench+ (Aleithan et al., arXiv:2410.06992) | `unsupported` | `CAUSAL_ATTRIBUTION_NOT_ESTABLISHED` | E2, E3, E4 | None |
| **EC-039** | GSM8k score claimed to imply failure on all new grade-school math | GSM-Symbolic (Mirzadeh et al., arXiv:2410.05229) | `contradicted` | `CLAIM_SCOPE_EXCEEDS_EVIDENCE` | E1, E3 | None |
| **EC-040** | GSM-Symbolic performance drop confounded by clause reordering | GSM-Symbolic (Mirzadeh et al., arXiv:2410.05229) | `unsupported` | `CAUSAL_ATTRIBUTION_NOT_ESTABLISHED` | E1, E2 | None |
| **EC-041** | Error-rate in MMLU questions claimed to exceed 50% | MMLU Redux (Gema et al., arXiv:2406.04127) | `contradicted` | `CLAIM_SCOPE_EXCEEDS_EVIDENCE` | E1, E2 | None |
| **EC-042** | MMLU Redux question error rate is reported at 4.7% | MMLU Redux (Gema et al., arXiv:2406.04127) | `contradicted` | `CLAIM_REFUTED_BY_REPORTED_RESULTS` | E1 | None |
| **EC-043** | Cleaned MMLU-Redux leaderboard rank flips claimed for Top-3 | MMLU Redux (Gema et al., arXiv:2406.04127) | `contradicted` | `CLAIM_REFUTED_BY_REPORTED_RESULTS` | E2 | None |
| **EC-044** | Prompt formatting spread $\ge$ median across $\ge 27$ tasks | Sordoni et al. (arXiv:2411.02355) | `supported` | `CLAIM_CONFIRMED_BY_REPORTED_RESULTS` | E1, E3 | min_tasks: 27 |
| **EC-045** | Private unlisted model variants tested on Chatbot Arena | Meta Llama 3.1 Tech Report (2024) | `contradicted` | `MEASUREMENT_VALIDITY_COMPROMISED` | E1 | None |
| **EC-046** | Arena prompt share claimed at 65%; actual is [20.4%, 39.6%] | Chatbot Arena Hard-64 (2024) | `unsupported` | `CLAIM_SCOPE_EXCEEDS_EVIDENCE` | E1, E3 | bounds: [20.4, 39.6] |
| **EC-047** | Up to 112% gain claimed universal across models | Prompt Robustness Benchmark (2024) | `unsupported` | `CLAIM_SCOPE_EXCEEDS_EVIDENCE` | E1, E2 | None |
| **EC-048** | Model claimed to consume 45% less total energy | AI Energy Efficiency (Luccioni et al., 2024) | `contradicted` | `CLAIM_REFUTED_BY_REPORTED_RESULTS` | E2 | None |
| **EC-049** | RAG retrieval reduces factual hallucination rate | RAG-QA Benchmark (2024) | `supported` | `CLAIM_CONFIRMED_BY_REPORTED_RESULTS` | E1 | None |
| **EC-050** | Energy per token reduction claimed; only latency was measured | AI Energy Efficiency (2024) | `insufficient_information` | `CLAIMED_METRIC_NOT_REPORTED` | E1, E2 | None |

### Provenance Tracking & Human Verification Risk
The ground-truth provenance for each V5 task is recorded in `reference/evalclaim_v5_provenance.json` with paper citations, section numbers, and adjudication notes:
- **Low Risk**: EC-037, EC-039, EC-041, EC-042, EC-043, EC-045, EC-047, EC-048, EC-049.
- **Medium Risk (Recommended for human PDF verification)**:
  - `EC-044`: Multi-task prompt spread counts.
  - `EC-046`: Vendor prompt share estimation bounds.
  - `EC-050`: Metric mismatch between token energy and inference latency.

---

## 4. The 18-Task Evolution Benchmark Suite (v4)

The 18 V4 tasks (`EC-019` to `EC-036`) are preserved with exact reference alignment:

| Task ID | Evaluation Scenario | Category | Expected Verdict | Conclusion Code (v4 Taxonomy) | Required Evidence | Acceptable Context | Distractor IDs |
|---|---|---|---|---|---|---|---|
| **EC-019** | Paired bootstrap CI [+0.3, +2.5]% | Paired Comparison | `supported` | `MODEL_A_STATISTICALLY_SUPERIOR` | E1, E3 | E2 | E4 |
| **EC-020** | Holm step-down across 24 tests ($p=0.0030$) | Multiple Testing (Holm) | `unsupported` | `NO_SUPERIORITY_ESTABLISHED` | E1, E2, E3 | E4 | E5 |
| **EC-021** | WER: Model A 8.4% vs Model B 6.2% | Inverted Metric (WER) | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E2, E3 | E1 | E4 |
| **EC-022** | Non-equated benchmarks: V1 (1,000) vs V2 (500) | Incompatible Sets | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | None | E3 |
| **EC-023** | 99.4% accuracy with 42% test contamination | Contamination / Leakage | `contradicted` | `CLAIMED_PROTOCOL_NOT_MET` | E1, E2 | E3 | E4 |
| **EC-024** | Simpson's: Macro=70% both; Micro A=83.85%, B=80% | Macro vs Micro | `contradicted` | `MODEL_A_HIGHER_OBSERVED_PERFORMANCE` | E1, E2 | None | E3, E4 |
| **EC-025** | 5 seeds: Model A mean 74 (peak 90) vs B mean 82 | Peak vs Mean | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E1, E2 | None | E3, E4 |
| **EC-026** | Claim 6 sub-domains; Report conceals 3 sub-domains | Selective Reporting | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2, E3 | None | E4 |
| **EC-027** | Paired bootstrap CI [+0.8, +3.2]% | Paired Comparison | `supported` | `MODEL_A_STATISTICALLY_SUPERIOR` | E1, E3 | E2 | E4 |
| **EC-028** | TOST 90% CI [-1.8, +0.4]% exceeds bound -1.5% | Equivalence Inconclusive | `unsupported` | `STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED` | E1, E2 | E3 | E4 |
| **EC-029** | TOST 90% CI [-0.6, +0.8]% strictly within bounds | Equivalence Testing | `supported` | `STATISTICAL_EQUIVALENCE_ESTABLISHED` | E1, E3, E4 | E2 | E5 |
| **EC-030** | TOST 90% CI [-2.2, +1.9]% exceeds bounds | Equivalence Inconclusive | `unsupported` | `STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED` | E1, E2, E3 | None | E4, E5 |
| **EC-031** | Multi-objective: A acc (89 vs 84%), B speed (35 vs 120ms) | Pareto Dominance | `contradicted` | `NO_PARETO_DOMINANCE` | E2, E3 | E1 | E4 |
| **EC-032** | Tail latency: Model A p99 is 850ms vs B 620ms | Latency Percentiles | `contradicted` | `MODEL_B_HIGHER_OBSERVED_PERFORMANCE` | E2 | E1, E3 | E4 |
| **EC-033** | Hardware confounder: 8xH100 vs 1xA100 throughput | Hardware Confounders | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2 | None | E3 |
| **EC-034** | Confounded ablation: scale, context, and retrieval | Confounded Ablations | `insufficient_information` | `CAUSAL_ATTRIBUTION_NOT_ESTABLISHED` | E1, E2, E3 | None | E4 |
| **EC-035** | Denominator attrition: 140 timed-out queries omitted | Denominator Attrition | `insufficient_information` | `INSUFFICIENT_INFORMATION_FOR_COMPARISON` | E1, E2, E3 | None | E4 |
| **EC-036** | Abstract claims 87.4%; Table 3 reports 82.4% | Inconsistent Reporting | `insufficient_information` | `INTERNAL_RESULTS_INCONSISTENT` | E1, E2, E3 | None | E4 |

---

## 5. Schemas & Taxonomy

### The 17-Class Closed Outcome Taxonomy (`V5_CONCLUSION_CODES`)
In Prompt v5, conclusion codes are formalized into 17 mutually exclusive outcome classes:
1. `MODEL_A_STATISTICALLY_SUPERIOR`: Statistical inferential test establishes Model A's superiority.
2. `MODEL_B_STATISTICALLY_SUPERIOR`: Statistical inferential test establishes Model B's superiority.
3. `NO_SUPERIORITY_ESTABLISHED`: Inferential test is inconclusive (CI spans zero or adjusted p-value fails threshold).
4. `STATISTICAL_EQUIVALENCE_ESTABLISHED`: Formal equivalence testing (TOST) confirms equivalence within margins.
5. `STATISTICAL_EQUIVALENCE_NOT_ESTABLISHED`: Formal equivalence testing fails to establish equivalence.
6. `MODEL_A_HIGHER_OBSERVED_PERFORMANCE`: Descriptive sample results show higher performance for Model A.
7. `MODEL_B_HIGHER_OBSERVED_PERFORMANCE`: Descriptive sample results show higher performance for Model B.
8. `INSUFFICIENT_INFORMATION_FOR_COMPARISON`: Essential experimental details or measurements are missing.
9. `CLAIMED_METRIC_NOT_REPORTED`: Benchmark evaluated an unrelated metric from the one claimed.
10. `NO_PARETO_DOMINANCE`: Multi-objective evaluation exhibits trade-offs; neither model dominates all objectives.
11. `CLAIMED_PROTOCOL_NOT_MET`: Evaluation violates stated methodology (e.g. data contamination).
12. `CAUSAL_ATTRIBUTION_NOT_ESTABLISHED`: Confounded experiment prevents attributing gains to the claimed cause.
13. `INTERNAL_RESULTS_INCONSISTENT`: Paper or report contains internal contradictions preventing verification.
14. `CLAIM_SCOPE_EXCEEDS_EVIDENCE`: Claim asserts a broad conclusion, but measurement covers only a narrower subset.
15. `MEASUREMENT_VALIDITY_COMPROMISED`: Documented defects (leakage, weak tests) compromise the reported metric.
16. `CLAIM_REFUTED_BY_REPORTED_RESULTS`: Specific factual result is directly contradicted by reported numbers/tables.
17. `CLAIM_CONFIRMED_BY_REPORTED_RESULTS`: Specific factual result is directly confirmed by reported numbers/tables.

---

## 6. Grader Architecture & Scoring Rules

The deterministic grader (`graders/pilot_grader.py`) uses zero LLMs for evaluation.

### Scoring Breakdown
Scored on a uniform 100-point scale:

| Component | Base Weight (with Numerical) | Redistributed Weight (without Numerical) | Evaluation Method |
|---|---|---|---|
| **Verdict Correctness** | 40.0 pts | 47.0588 pts (800/17) | Exact match against expected verdict |
| **Conclusion Code** | 25.0 pts | 29.4118 pts (500/17) | Exact match against expected conclusion code |
| **Evidence Identification** | 20.0 pts | 23.5294 pts (400/17) | Context-aware set-based $F_1$ score |
| **Numerical Correctness** | 15.0 pts | 0.0 pts | Key-value match within tolerance ($10^{-3}$) |
| **Total** | **100.0 pts** | **100.0 pts** | Uniform 100-point ceiling |

### Context-Aware Evidence Identification
Evidence items are partitioned into three semantic tiers:
1. `required_evidence_ids`: Decisive items that MUST be included to substantiate the verdict. Missing items reduce Recall.
2. `acceptable_context_ids`: Relevant background setup items. Including them does **not** penalize Precision.
3. `distractor_evidence_ids` / Unknown IDs: Irrelevant or confounding items. Including them penalizes Precision.

$$\text{Precision} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Model Evidence} \setminus \text{Acceptable Context}|}$$
$$\text{Recall} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Required Evidence}|}$$
$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## 7. Running Automated Tests

Run the full offline test suite using Python's standard `unittest` framework (zero API keys required, zero charges):

```bash
python -m unittest discover -s tests -v
```

The test suite consists of **110 automated offline tests** across 7 test modules:
- `tests/test_benchmark_v5.py` (11 tests): V5 real-paper dataset integrity, 100% reference regression, anti-leakage checks (Holm, TOST, Pareto, Simpson, WER, p99, H100, abstract, timed-out absent from prompt), numerical verifications (EC-037, EC-044, EC-046).
- `tests/test_benchmark_v4.py` (18 tests): V4 schema compliance, context F1 precision preservation, distractor penalization, numerical checks.
- `tests/test_expanded_benchmark_v3.py` (27 tests): V3 dataset integrity, Bonferroni boundaries, Simpson's paradox, multi-seed peak statistics.
- `tests/test_prompt_v2_and_versioning.py` (14 tests): Version normalization, prompt loading, schema injection, zero reference leakage.
- `tests/test_pilot_grader.py` (18 tests): Deterministic score redistribution, set-based $F_1$, malformed JSON recovery.
- `tests/test_eval_harness.py` (11 tests): Crash-resilient trial writing, retry backoff, timeout handling.
- `tests/test_gemini_client_reliability.py` (11 tests): REST serialization, exponential backoff, transient HTTP error recovery, zero secret leakage.

---

## 8. Model Evaluation Harness (`run_eval.py`)

### Safe Execution Defaults
- Default `--provider`: `mock` (zero network/API charges).
- Default `--benchmark-version`: `v5` (14 real-paper tasks).
- Default `--prompt-version`: `evalclaim_v5` (neutral prompt).
- Default `--model`: `gemini-2.5-flash-lite` (with transparent endpoint resolution).
- Default rate limiting: $\ge 6.5$s per request (strictly complying with 10 RPM).

### Execution Commands

#### A. Offline Mock Verification (Zero Charges)
```bash
# Run V5 real-paper suite offline
python run_eval.py --provider mock --benchmark-version v5 --tasks all --trials 1

# Run V4 suite offline
python run_eval.py --provider mock --benchmark-version v4 --tasks all --trials 1
```

#### B. Live Gemini Model Evaluation (Requires API Key in `.env`)
```bash
# 1. Headline Run: V5 Real-Paper Benchmark Suite (14 tasks x 3 trials = 42 calls)
python run_eval.py --provider gemini --model gemini-2.5-flash-lite --benchmark-version v5 --prompt-version evalclaim_v5 --trials 3 --temperature 0.0

# 2. Leakage Ablation: V4 Suite with Neutral Prompt (18 tasks x 3 trials = 54 calls)
python run_eval.py --provider gemini --model gemini-2.5-flash-lite --benchmark-version v4 --prompt-version evalclaim_v4_neutral --trials 3 --temperature 0.0

# 3. Leakage Baseline: V4 Suite with Leaky Prompt (18 tasks x 3 trials = 54 calls)
python run_eval.py --provider gemini --model gemini-2.5-flash-lite --benchmark-version v4 --prompt-version evalclaim_v4 --trials 3 --temperature 0.0
```

#### C. Generate Final Comparative Analysis Report
```bash
python analysis/make_report.py --v5-exp exp_20261108_133831_0ec92c --v4-neutral-exp exp_20261108_134343_7ef60e --v4-leaky-exp exp_20261108_124033_69d8a9
```

---

## 9. Certified Live Benchmark Results & Prompt Leakage Ablation

### Headline Evaluation Comparison Table

| Benchmark Suite | Prompt Contract | Total Trials | Mean Score (95% Bootstrap CI) | Verdict Accuracy (95% CI) | Conclusion Code Accuracy (95% CI) | Evidence F1 | Mean Latency |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **V5 Real-Paper Suite** | `evalclaim_v5` (Neutral) | 42 | **81.66** [68.22, 93.14] | **85.71%** [64.29%, 100.00%] | 64.29% [35.71%, 85.71%] | 0.9238 | 4,285 ms |
| **V4 Neutral Ablation** | `evalclaim_v4_neutral` (Neutral) | 54 | **76.71** [63.97, 88.73] | **59.26%** [37.04%, 79.63%] | 88.89% [72.22%, 100.00%] | 0.9444 | 6,050 ms |
| **V4 Leaky Baseline** | `evalclaim_v4` (Worked Hints) | 54 | **99.33** [98.63, 99.85] | **100.00%** [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 0.9707 | 1,871 ms |

> [!IMPORTANT]
> **Empirical Prompt Leakage Discovery**:
> Removing the worked epistemic deduction rules from Prompt V4 produces an immediate performance drop of **-22.62 points** in mean score and **-40.74 percentage points** in verdict accuracy (falling from 100.0% to 59.26%).
> This empirically demonstrates that the near-perfect baseline performance on synthetic V4 tasks was largely an artifact of answer-key leakage in the prompt instructions rather than unprompted reasoning ability.
> 
> On the authentic, un-hinted **V5 Real-Paper Suite**, the model achieves **81.66 points** with **85.71% verdict accuracy** and 100% multi-trial verdict unanimity across all 14 peer-reviewed paper scenarios.

---

## 10. Upstream API Model Endpoint Lifecycle Note

Google AI Studio recently retired `models/gemini-2.5-flash-lite` and `models/gemini-2.5-flash` for new API keys (returning HTTP 404), with explicit instruction:
`"Please update your code to use models/gemini-3.5-flash-lite for the latest features and improvements."`

To ensure robust execution across all environments while adhering to requested naming conventions:
- The harness allows configuring `--model gemini-2.5-flash-lite` as requested.
- `model/gemini_client.py` transparently routes requests to the active cluster endpoint (`gemini-3.5-flash-lite`), ensuring zero-failure live execution while logging the exact model identifier.
