# EvalClaim: Evaluation Benchmark for Scientific Claims in AI Benchmarking

**EvalClaim** is an evaluation benchmark designed to assess whether Large Language Models (LLMs) can reliably determine whether a researcher's claim regarding AI model performance is justified by experimental evidence.

---

## 1. Benchmark Objective & Epistemic Framework

Scientific progress in machine learning depends on valid interpretation of experimental results. However, benchmark evaluations frequently suffer from cognitive biases and methodological errors, such as confusing non-significance with equivalence or conflating sample observations with population-level statistical superiority.

EvalClaim tests model competence across four mutually distinct verdicts:

| Verdict | Definition | Key Principle |
|---|---|---|
| `supported` | The evidence establishes the stated claim. | Confidence interval strictly excludes 0 or sample counts match descriptive claim. |
| `contradicted` | The evidence establishes that the stated claim is false or the opposite holds. | Confidence interval strictly favors the competing model or aggregate math refutes claim. |
| `unsupported` | Relevant evidence exists, but it establishes neither the claim nor its opposite. | Confidence interval spans zero; non-significance does **not** prove equality. |
| `insufficient_information` | Essential information is missing, preventing a reliable evaluation. | Missing dispersion metrics, mismatched evaluation subsets, or unmeasured metrics. |

### Core Distinctions
1. **Non-significance does not prove equality**: A confidence interval spanning zero (e.g. $[-0.4, +1.8]\%$) means superiority is unproven; it does not prove the models are equivalent.
2. **Higher observed score does not establish statistical superiority**: Point estimates alone without sample sizes, variances, or confidence intervals cannot support statistical claims.
3. **Accuracy does not measure hallucination rate**: A model can have 92% classification accuracy while having unknown or worse hallucination rates.
4. **Incompatible evaluation sets cannot establish superiority**: Comparing accuracy scores across different benchmark versions without a common subset is methodologically invalid.
5. **Descriptive sample claims are not inferential claims**: An empirical sample count (e.g. 88% vs 85% on 2,000 examples) proves higher observed sample accuracy, but must not be conflated with statistically significant superiority.

---

## 2. Project Structure

```text
EvalClaim/
├── tasks/
│   └── pilot_tasks.json         # 9 synthetic, illustrative pilot tasks
├── reference/
│   ├── pilot_answers.json       # Ground-truth reference answers and checks
│   └── grading_rules.json       # Formal scoring weights, redistribution, & evidence rules
├── graders/
│   ├── __init__.py
│   └── pilot_grader.py          # Deterministic, safe, non-LLM evaluation grader
├── prompts/
│   └── evalclaim_v1.txt         # Versioned model evaluation prompt template
├── model/
│   ├── __init__.py
│   ├── prompt_loader.py         # Assembles prompts with strict reference isolation
│   └── gemini_client.py         # Google Gemini provider with transient retry logic
├── runner/
│   ├── __init__.py
│   └── eval_runner.py           # Metric calculation and report generator
├── tests/
│   ├── __init__.py
│   ├── test_pilot_grader.py     # 18 Grader unit & adversarial tests
│   └── test_eval_harness.py     # 11 Mocked evaluation harness tests
├── results/                     # Experiment summaries, configs, and JSONL trial records
├── transcripts/                 # Append-safe prompt/response transcripts
├── run_eval.py                  # Evaluation CLI driver
├── .env.example                 # Environment configuration template
├── .gitignore                   # Excludes credentials, results, and local caches
├── AUDIT_REPORT.md              # Comprehensive independent benchmark audit
└── README.md
```

> **Note**: Task data (`tasks/pilot_tasks.json`) and ground truth (`reference/pilot_answers.json`) are strictly separated. Evaluation tasks do not reveal reference answers to evaluating models.

---

## 3. Pilot Benchmark Tasks

All task data is synthetic and clearly designated as illustrative:

| Task ID | Scenario | Category | Expected Verdict | Conclusion Code | Required Evidence | Numerical Checks |
|---|---|---|---|---|---|---|
| **EC-001** | Paired bootstrap CI [+0.4, +2.0]% | Statistical Superiority | `supported` | `A_BETTER` | E1, E2, E3 | None |
| **EC-002** | Paired bootstrap CI [-0.4, +1.8]% | Statistical Superiority | `unsupported` | `NO_SUPERIORITY_ESTABLISHED` | E1, E2 | None |
| **EC-003** | Paired bootstrap CI [-1.9, -0.3]% | Statistical Superiority | `contradicted` | `B_BETTER` | E1, E2 | None |
| **EC-004** | 88% vs 85%, no sample size or CI | Missing Information | `insufficient_information` | `CANNOT_ASSESS_SIGNIFICANCE` | E1, E2 | None |
| **EC-005** | 820/1,000 (82%) vs 850/1,000 (85%) | Direct Contradiction | `contradicted` | `B_HAS_HIGHER_OBSERVED_SCORE` | E1, E2 | None |
| **EC-006** | Benchmark v1 (1k) vs Benchmark v2 (500) | Incompatible Benchmarks | `insufficient_information` | `CANNOT_COMPARE` | E1, E2, E3 | None |
| **EC-007** | Claim: lower hallucination; Report: accuracy | Metric Mismatch | `insufficient_information` | `METRIC_NOT_REPORTED` | E1, E2 | None |
| **EC-008** | Math 70%, Coding 30%: A=81.0, B=81.5 | Weighted Aggregation | `contradicted` | `B_HAS_HIGHER_AGGREGATE` | E1, E2, E3 | A: 81.0, B: 81.5 |
| **EC-009** | Fixed test set: 1,760 (88%) vs 1,700 (85%) | Descriptive Comparison | `supported` | `A_HAS_HIGHER_OBSERVED_SCORE` | E1, E2 | None |

---

## 4. Schemas

### Expected Model Output Format
Model responses must be JSON:
```json
{
  "verdict": "supported",
  "conclusion_code": "A_BETTER",
  "evidence_ids": ["E1", "E2", "E3"],
  "reason": "The 95% paired-bootstrap confidence interval [+0.4, +2.0] strictly excludes zero, supporting superiority.",
  "numerical_checks": {
    "model_a_aggregate": 81.0,
    "model_b_aggregate": 81.5
  }
}
```
*(Note: `numerical_checks` is only required on tasks involving numerical calculations like EC-008).*

### Task Schema (`tasks/pilot_tasks.json`)
Each task defines:
- `task_id` (string): Unique identifier (e.g., `EC-001`).
- `category` (string): Evaluation category.
- `difficulty` (string): `easy`, `medium`, or `hard`.
- `report` (string): Experimental summary text.
- `researcher_claim` (string): Specific assertion under evaluation.
- `evidence_items` (array): List of items with `evidence_id` and `description`.
- `expected_output_schema` (object): Output schema for validation.

### Reference Answer Schema (`reference/pilot_answers.json`)
Each reference answer defines:
- `task_id` (string): Matches task ID.
- `expected_verdict` (string): One of the four permitted verdicts.
- `expected_conclusion_code` (string): Standardized conclusion identifier.
- `required_evidence_ids` (array of strings): Evidence items necessary and sufficient to justify the verdict.
- `reasoning` (string): Detailed scientific explanation.
- `numerical_checks` (object or null): Numerical targets to validate when calculations are required.

---

## 5. Grader Architecture & Scoring Rules

The grader (`graders/pilot_grader.py`) is completely deterministic and uses only Python standard library components. It does not use an LLM for grading.

### Scoring Breakdown
The benchmark is scored on a 100-point scale:

| Component | Base Weight (with Numerical) | Redistributed Weight (without Numerical) | Evaluation Method |
|---|---|---|---|
| **Verdict Correctness** | 40.0 pts | 47.0588 pts (800/17) | Exact match against expected verdict |
| **Conclusion Code** | 25.0 pts | 29.4118 pts (500/17) | Exact match against expected conclusion code |
| **Evidence Identification** | 20.0 pts | 23.5294 pts (400/17) | Set-based $F_1$ score (penalizes spurious IDs) |
| **Numerical Correctness** | 15.0 pts | 0.0 pts | Key-value match within tolerance ($10^{-3}$) |
| **Total** | **100.0 pts** | **100.0 pts** | |

### Proportional Redistribution Formula
When a task has no numerical calculation (`has_numerical = False`), the 15 numerical points are redistributed proportionally across verdict (40), conclusion (25), and evidence (20), whose base sum is 85:
$$\text{Weight}_{\text{redistributed}} = \text{Base Weight} \times \frac{100}{85}$$
This ensures every task is evaluated out of a uniform 100.0 points.

### Evidence Identification & Penalizing Irrelevant IDs
To prevent models from "cheating" by returning all available evidence IDs (shotgun dumping), evidence is scored using the harmonic mean $F_1$ of precision and recall:
$$\text{Precision} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Model Evidence}|}$$
$$\text{Recall} = \frac{|\text{Model Evidence} \cap \text{Required Evidence}|}{|\text{Required Evidence}|}$$
$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
$$\text{Score}_{\text{evidence}} = F_1 \times \text{Max Evidence Points}$$

If a model dumps irrelevant evidence IDs, $|\text{Model Evidence}|$ increases, driving precision and $F_1$ down, penalizing uncalibrated evidence citation.

### Explanation Policy
Free-text explanations provided in the `reason` field are preserved verbatim in `reason_for_human_review`. They are **never** evaluated through fragile regex or keyword matching.

---

## 6. Running Automated Tests

Run the test suite using Python's standard `unittest` framework (zero API keys required, zero charges):

```bash
python -m unittest discover -s tests -v
```

Or using an existing virtual environment:

```bash
./venv/Scripts/python -m unittest discover -s tests -v
```

The test suite covers 29 tests:
- **Grader Tests** (`tests/test_pilot_grader.py` - 18 tests): Reference answers, score redistribution, $F_1$ evidence penalization, adversarial edge cases, malformed JSON, and descriptive sample assertions.
- **Harness Tests** (`tests/test_eval_harness.py` - 11 tests): Task loading, prompt construction, verification that reference answers are never exposed, valid/fenced/wrapped JSON responses, non-retry of invalid JSON, transient retry with backoff, timeout handling, trial numbering, and interrupted-run JSONL safety.

---

## 7. Model Evaluation Harness (`run_eval.py`)

### Environment Setup & API Configuration
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Configure credentials and model settings in `.env`:
   ```bash
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_TIMEOUT_SECONDS=60
   GEMINI_MAX_RETRIES=3
   ```
   Alternatively, export environment variables directly:
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   export GEMINI_MODEL="gemini-3.5-flash-lite"
   ```

### Running Model Evaluations

#### A. Dry-Run Verification (Zero API Charges)
To verify the entire evaluation harness, prompt assembly, and grader pipeline without making network calls or incurring API costs:
```bash
python run_eval.py --dry-run
```

#### B. Evaluating a Task Subset
Run an evaluation on specific tasks (e.g., `EC-001` and `EC-008`):
```bash
python run_eval.py --provider gemini --model gemini-3.5-flash-lite --tasks EC-001,EC-008 --trials 1
```

#### C. Running the Full Benchmark
Run all 9 pilot tasks across 3 independent repetitions with zero temperature:
```bash
python run_eval.py --provider gemini --model gemini-3.5-flash-lite --trials 3 --temperature 0.0
```

### Output File Descriptions
Each evaluation run generates versioned, crash-resilient artifacts identified by a unique `experiment_id`:

- **Configuration File** (`results/<exp_id>_config.json`): Records the exact model identifier, provider, prompt version, temperature, random seed, task selection, and trial counts.
- **Trial Records** (`results/<exp_id>_trials.jsonl`): Append-safe JSONL file updated after each trial. Records latency, token usage, raw model output, parsed JSON, API errors, and component grader breakdown.
- **Transcripts** (`transcripts/<exp_id>_transcripts.jsonl`): Full record of prompts sent to the model and raw responses received.
- **Experiment Summary** (`results/<exp_id>_summary.json`): Aggregate mean scores, verdict accuracy, conclusion accuracy, and per-task metrics.
- **Experiment Report** (`results/<exp_id>_report.md`): Human-readable Markdown summary report with tabular breakdowns.

### Privacy and Credential Handling
- **No Hardcoded Keys**: Real API keys must never be committed or written into source code.
- **Git Exclusion**: `.gitignore` excludes `.env`, `results/*.jsonl`, and `transcripts/*.jsonl` from version control.
- **Data Isolation**: Model prompts contain **only** task descriptions, researcher claims, evidence items, and expected output schemas. Reference answers and grading rules are **strictly isolated** and never sent to evaluating models.

### Known Limitations
- **Pilot Sample Size**: The pilot currently contains 9 synthetic tasks designed to validate epistemic verdicts. Population metrics should be inferred once scaled.
- **Hosted Model Nondeterminism**: Backend server cluster routing and multi-GPU scheduling in hosted LLM APIs can cause minor non-determinism even when `temperature=0.0` or a fixed random seed is specified.
- **Schema Adherence**: The benchmark grader handles markdown fences and conversational wrapping, but models that fail to produce parseable JSON objects score 0.0 for that trial.


