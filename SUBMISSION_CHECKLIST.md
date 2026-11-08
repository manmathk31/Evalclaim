# EvalClaim Final Submission Checklist

- [x] **Baselines Preserved & Cryptographically Locked**
  - [x] Pilot tasks (`tasks/pilot_tasks.json`): SHA-256 `e0713a32bf153dc35d84ab43ac335b542de4248b990fc0c200de01781266e405` (Bitwise identical)
  - [x] Pilot answers (`reference/pilot_answers.json`): SHA-256 `2528165d17a7ad347cfc5366e5b67e94aeaa66bcca5ef262c6e42072c00802b9` (Bitwise identical)
  - [x] Pilot prompt V1 (`prompts/evalclaim_v1.txt`): SHA-256 `704f7b710ae858731ba8765662874bb42a4e41ab05e348737c767f68f21051a9` (Bitwise identical)
  - [x] Pilot prompt V2 (`prompts/evalclaim_v2.txt`): SHA-256 `d3cb0a6ab2a3504f58ef30416c2ab949097ed1beaf5ec55d273a1256eae74d84` (Bitwise identical)
  - [x] V3 tasks (`tasks/evalclaim_v3_tasks.json`): SHA-256 `76dcb81edd225c7e044aed10f87e06bd5d0193e3ff81e14c2ec6e48826dc1722` (Bitwise identical)
  - [x] V3 answers (`reference/evalclaim_v3_answers.json`): SHA-256 `d3c9791ed25e91e35c0477b106e7cf9dcb5b5f070463e1bd5caff79566d41f72` (Bitwise identical)
  - [x] V3 prompt (`prompts/evalclaim_v3.txt`): SHA-256 `a294e981d04737b0d325a4a8f610b664d3487771d7bdb27ca1ab18b89791d919` (Bitwise identical)

- [x] **V5 Real-Paper Benchmark Suite**
  - [x] V5 tasks (`tasks/evalclaim_v5_tasks.json`): 14 real-paper grounded tasks (`EC-037` to `EC-050`)
  - [x] V5 answers (`reference/evalclaim_v5_answers.json`): Ground-truth references with required/context/distractor partitions
  - [x] V5 provenance (`reference/evalclaim_v5_provenance.json`): Source papers, locations, adjudication risk (strictly isolated, never sent to model)
  - [x] V5 neutral prompt (`prompts/evalclaim_v5.txt`): Zero worked principles, zero scenario hints (Holm, TOST, Pareto, Simpson, WER, p99, H100, abstract, timed-out absent)
  - [x] 17-class closed outcome taxonomy (`V5_CONCLUSION_CODES`)

- [x] **Automated Tests**
  - [x] 110 offline automated tests passing in ~2.5s across 7 modules
  - [x] 100% reference regression on Pilot, V3, V4, and V5
  - [x] Prompt neutrality, anti-leakage, and provenance isolation tests
  - [x] Context-aware F1 evidence grading tests
  - [x] Independent mathematical and numerical checks (EC-020, EC-024, EC-025, EC-037, EC-044, EC-046)

- [x] **Results & Empirical Records**
  - [x] Authoritative V3 baseline report (`results/exp_20261108_115204_131e35_report_authoritative.md`)
  - [x] Certified V4 live execution artifacts (`results/exp_20261108_124033_69d8a9_*`)
  - [x] Certified V5 headline live execution artifacts
  - [x] Empirical prompt leakage ablation artifacts
  - [x] Final analysis report (`results/FINAL_REPORT.md`) and summary data (`results/final_results.csv`)

- [x] **Security & Secret Redaction**
  - [x] `.env` excluded by `.gitignore` and not tracked by git
  - [x] Zero API credentials in codebase, prompt files, reports, or test fixtures
  - [x] Client error sanitization redacting keys in URL and exception messages

- [x] **Submission Archive**
  - [x] Final submission archive: `evalclaim_submission_final.zip`
  - [x] Package size < 50 MB
  - [x] Excludes `.env`, `.git/`, `__pycache__/`, `.pytest_cache/`, `*.pyc`
  - [x] Verified by unpacking in temporary directory and running test suite

