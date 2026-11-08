"""Prompt loading and task formatting for model evaluation.

Responsible for assembling model prompts that combine versioned evaluation guidelines
with individual task data. Ensures that ground truth reference answers and grading rules
are NEVER exposed to the evaluating model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

DEFAULT_PROMPT_VERSION = "evalclaim_v1"


class PromptLoader:
    """Manages versioned evaluation prompts and task formatting."""

    def __init__(self, prompts_dir: Optional[Union[str, Path]] = None) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.prompts_dir = (
            Path(prompts_dir) if prompts_dir else self.base_dir / "prompts"
        )
        self._cached_prompts: Dict[str, str] = {}

    def get_prompt_text(self, version: str = DEFAULT_PROMPT_VERSION) -> str:
        """Load prompt instructions by version name."""
        if version not in self._cached_prompts:
            filename = f"{version}.txt"
            prompt_file = self.prompts_dir / filename
            if not prompt_file.exists():
                raise FileNotFoundError(
                    f"Prompt version file not found: {prompt_file}. "
                    f"Available versions in {self.prompts_dir}: "
                    f"{[f.stem for f in self.prompts_dir.glob('*.txt')]}"
                )
            with open(prompt_file, "r", encoding="utf-8") as f:
                self._cached_prompts[version] = f.read().strip()
        return self._cached_prompts[version]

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
        6. Expected output schema.

        NEVER includes reference answers, ground truth verdicts, or grading rules.
        """
        guidelines = self.get_prompt_text(version)

        task_id = task.get("task_id", "UNKNOWN")
        report = task.get("report", "").strip()
        claim = task.get("researcher_claim", "").strip()
        evidence_items: List[Dict[str, str]] = task.get("evidence_items", [])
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

