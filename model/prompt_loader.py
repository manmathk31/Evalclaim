"""Prompt loading and task formatting for model evaluation.

Responsible for assembling model prompts that combine versioned evaluation guidelines
with individual task data. Ensures that ground truth reference answers and grading rules
are NEVER exposed to the evaluating model.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

DEFAULT_PROMPT_VERSION = "evalclaim_v1"
PROMPT_VERSION_V1 = "evalclaim_v1"
PROMPT_VERSION_V2 = "evalclaim_v2"
PROMPT_VERSION_V3 = "evalclaim_v3"
PROMPT_VERSION_V4 = "evalclaim_v4"
PROMPT_VERSION_V4_NEUTRAL = "evalclaim_v4_neutral"
PROMPT_VERSION_V5 = "evalclaim_v5"

SUPPORTED_PROMPT_VERSIONS: Dict[str, str] = {
    "v1": PROMPT_VERSION_V1,
    "evalclaim_v1": PROMPT_VERSION_V1,
    "v2": PROMPT_VERSION_V2,
    "evalclaim_v2": PROMPT_VERSION_V2,
    "v3": PROMPT_VERSION_V3,
    "evalclaim_v3": PROMPT_VERSION_V3,
    "v4": PROMPT_VERSION_V4,
    "evalclaim_v4": PROMPT_VERSION_V4,
    "v4_neutral": PROMPT_VERSION_V4_NEUTRAL,
    "evalclaim_v4_neutral": PROMPT_VERSION_V4_NEUTRAL,
    "v5": PROMPT_VERSION_V5,
    "evalclaim_v5": PROMPT_VERSION_V5,
}

# The canonical 9-member conclusion code vocabulary for EvalClaim Pilot v2
V2_CONCLUSION_CODES: List[str] = [
    "A_BETTER",
    "B_BETTER",
    "NO_SUPERIORITY_ESTABLISHED",
    "CANNOT_ASSESS_SIGNIFICANCE",
    "B_HAS_HIGHER_OBSERVED_SCORE",
    "A_HAS_HIGHER_OBSERVED_SCORE",
    "CANNOT_COMPARE",
    "METRIC_NOT_REPORTED",
    "B_HAS_HIGHER_AGGREGATE",
]

# The reusable 9-member outcome taxonomy for EvalClaim v3
V3_CONCLUSION_CODES: List[str] = [
    "MODEL_A_STATISTICALLY_SUPERIOR",
    "MODEL_B_STATISTICALLY_SUPERIOR",
    "NO_SUPERIORITY_ESTABLISHED",
    "STATISTICAL_EQUIVALENCE_ESTABLISHED",
    "MODEL_A_HIGHER_OBSERVED_PERFORMANCE",
    "MODEL_B_HIGHER_OBSERVED_PERFORMANCE",
    "INSUFFICIENT_INFORMATION_FOR_COMPARISON",
    "CLAIMED_METRIC_NOT_REPORTED",
    "NO_PARETO_DOMINANCE",
]

# The 13-member outcome taxonomy for EvalClaim v4
V4_CONCLUSION_CODES: List[str] = [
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
]

# The 17-member outcome taxonomy for EvalClaim v5
V5_CONCLUSION_CODES: List[str] = [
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
]


def normalize_prompt_version(version: str) -> str:
    """Normalize user-supplied version strings or aliases to canonical names.

    Supported aliases:
        - 'v1', 'evalclaim_v1' -> 'evalclaim_v1'
        - 'v2', 'evalclaim_v2' -> 'evalclaim_v2'

    Raises:
        ValueError: If the version is not recognized.
    """
    if not isinstance(version, str):
        raise ValueError(
            f"Prompt version must be a string, got {type(version).__name__}: {version}"
        )
    key = version.strip().lower()
    if key in SUPPORTED_PROMPT_VERSIONS:
        return SUPPORTED_PROMPT_VERSIONS[key]

    supported_list = sorted(list(set(SUPPORTED_PROMPT_VERSIONS.keys())))
    raise ValueError(
        f"Unsupported prompt version: '{version}'. "
        f"Supported versions and aliases are: {supported_list}"
    )


class PromptLoader:
    """Manages versioned evaluation prompts and task formatting."""

    def __init__(self, prompts_dir: Optional[Union[str, Path]] = None) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.prompts_dir = (
            Path(prompts_dir) if prompts_dir else self.base_dir / "prompts"
        )
        self._cached_prompts: Dict[str, str] = {}

    def get_prompt_text(self, version: str = DEFAULT_PROMPT_VERSION) -> str:
        """Load prompt instructions by version name or alias."""
        canonical_version = normalize_prompt_version(version)
        if canonical_version not in self._cached_prompts:
            filename = f"{canonical_version}.txt"
            prompt_file = self.prompts_dir / filename
            if not prompt_file.exists():
                raise FileNotFoundError(
                    f"Prompt version file not found: {prompt_file}. "
                    f"Available versions in {self.prompts_dir}: "
                    f"{[f.stem for f in self.prompts_dir.glob('*.txt')]}"
                )
            with open(prompt_file, "r", encoding="utf-8") as f:
                self._cached_prompts[canonical_version] = f.read().strip()
        return self._cached_prompts[canonical_version]

    def format_task_prompt(
        self,
        task: Dict[str, Any],
        version: str = DEFAULT_PROMPT_VERSION,
    ) -> str:
        """Construct the prompt sent to the model for a specific task.

        Only contains:
        1. Common evaluation guidelines (from versioned prompt file).
        2. Task ID, category, and difficulty.
        3. Experimental report.
        4. Researcher claim.
        5. Itemized evidence items (evidence_id and description).
        6. Expected output schema (enhanced with conclusion_code enum for v2).

        NEVER includes reference answers, ground truth verdicts, or grading rules.
        """
        canonical_version = normalize_prompt_version(version)
        guidelines = self.get_prompt_text(canonical_version)

        task_id = task.get("task_id", "UNKNOWN")
        report = task.get("report", "").strip()
        claim = task.get("researcher_claim", "").strip()
        evidence_items: List[Dict[str, str]] = task.get("evidence_items", [])

        # Schema construction: v1 preserves exact raw schema; v2/v3/v4/v5 inject conclusion enum
        if canonical_version == PROMPT_VERSION_V5:
            output_schema = copy.deepcopy(task.get("expected_output_schema", {}))
            properties = output_schema.get("properties")
            if isinstance(properties, dict):
                if "conclusion_code" in properties and isinstance(properties["conclusion_code"], dict):
                    properties["conclusion_code"]["type"] = "string"
                    properties["conclusion_code"]["enum"] = list(V5_CONCLUSION_CODES)
                if "numerical_checks" not in properties:
                    properties["numerical_checks"] = {
                        "type": "object",
                        "description": "Optional numerical calculation checks if required by task; empty object otherwise.",
                    }
        elif canonical_version in [PROMPT_VERSION_V4, PROMPT_VERSION_V4_NEUTRAL]:
            output_schema = copy.deepcopy(task.get("expected_output_schema", {}))
            properties = output_schema.get("properties")
            if isinstance(properties, dict):
                if "conclusion_code" in properties and isinstance(properties["conclusion_code"], dict):
                    properties["conclusion_code"]["type"] = "string"
                    properties["conclusion_code"]["enum"] = list(V4_CONCLUSION_CODES)
                if "numerical_checks" not in properties:
                    properties["numerical_checks"] = {
                        "type": "object",
                        "description": "Optional numerical calculation checks if required by task; empty object otherwise.",
                    }
        elif canonical_version == PROMPT_VERSION_V3:
            output_schema = copy.deepcopy(task.get("expected_output_schema", {}))
            properties = output_schema.get("properties")
            if isinstance(properties, dict):
                if "conclusion_code" in properties and isinstance(properties["conclusion_code"], dict):
                    properties["conclusion_code"]["type"] = "string"
                    properties["conclusion_code"]["enum"] = list(V3_CONCLUSION_CODES)
                if "numerical_checks" not in properties:
                    properties["numerical_checks"] = {
                        "type": "object",
                        "description": "Optional numerical calculation checks if required by task; empty object otherwise.",
                    }
        elif canonical_version == PROMPT_VERSION_V2:
            output_schema = copy.deepcopy(task.get("expected_output_schema", {}))
            properties = output_schema.get("properties")
            if isinstance(properties, dict):
                if "conclusion_code" in properties and isinstance(properties["conclusion_code"], dict):
                    properties["conclusion_code"]["type"] = "string"
                    properties["conclusion_code"]["enum"] = list(V2_CONCLUSION_CODES)
                if "numerical_checks" not in properties:
                    properties["numerical_checks"] = {
                        "type": "object",
                        "description": "Optional numerical calculation checks if required by task; empty object otherwise.",
                    }
        else:
            output_schema = task.get("expected_output_schema", {})

        # Format evidence items
        evidence_lines = []
        for item in evidence_items:
            eid = item.get("evidence_id", "")
            desc = item.get("description", "")
            evidence_lines.append(f"- [{eid}]: {desc}")
        evidence_text = "\n".join(evidence_lines)

        schema_text = json.dumps(output_schema, indent=2)

        prompt = f"""{guidelines}

---
## TASK UNDER EVALUATION: {task_id}

### Experimental Report:
{report}

### Researcher's Claim:
"{claim}"

### Available Evidence Items:
{evidence_text}

### Required JSON Output Schema:
```json
{schema_text}
```

Now evaluate the claim based strictly on the experimental report and evidence items above. Output ONLY the JSON object.
"""
        return prompt.strip()


def format_task_prompt(
    task: Dict[str, Any],
    version: str = DEFAULT_PROMPT_VERSION,
    prompts_dir: Optional[Union[str, Path]] = None,
) -> str:
    """Convenience helper to format a task prompt."""
    loader = PromptLoader(prompts_dir=prompts_dir)
    return loader.format_task_prompt(task, version=version)

