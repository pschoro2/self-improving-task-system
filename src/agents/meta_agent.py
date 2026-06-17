"""
Meta-Agent

Creates the initial target_agent.py for generation 1.

The meta-agent receives:
  - Task manifest (splits, evaluator roles, output format)
  - Sample data from train_public
  - Task description and constraints
  - Reference implementation pattern

It produces:
  - target_agent.py that obeys the execution contract
  - initial_agent_context.md with rationale

The meta-agent must NOT:
  - Access dev_public labels in a way that leaks into hidden splits
  - Know about final_hidden
  - Write code that bypasses the evaluator contract
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.agents.llm_client import LLMClient
from src.task.manifest import TaskManifest


SYSTEM_PROMPT = """\
You are a meta-agent that designs task-solving code for a bounded
self-improving AI system. You write target agents that obey a strict
execution contract.

Your output is always a complete, runnable Python script that:
1. Accepts --dataset_dir and --working_dir command-line arguments
2. Reads ONLY from allowed data splits (listed in context)
3. Writes submission.csv to working_dir
4. Writes agent_execution.json to working_dir with a trace of decisions
5. Never accesses forbidden files or directories

You must follow the output format exactly. You must implement the task
as described. You should be efficient and produce clean, working code.

When you are ready, output ONLY the target_agent.py code (no markdown
fences, no preamble, no trailing explanation).
"""


class MetaAgent:
    """Creates the initial target_agent.py for generation 1."""

    def __init__(self, llm: LLMClient, task_manifest: TaskManifest,
                 llm_base_url: str, llm_model: str, llm_api_key: str):
        self.llm = llm
        self.manifest = task_manifest
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.llm_api_key = llm_api_key

    def create_initial_agent(
        self,
        working_dir: Path,
        sample_data: Optional[dict] = None,
    ) -> Path:
        """
        Generate the first target_agent.py.

        Returns the path to the generated agent file.
        """
        working_dir = Path(working_dir)
        working_dir.mkdir(parents=True, exist_ok=True)

        # Build the meta-agent prompt from task context
        prompt = self._build_prompt(sample_data)

        response = self.llm.complete(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=8192,
            temperature=0.2,
        )

        # Extract the code from the response
        code = self._extract_code(response.content)

        # Validate it looks like Python code
        if not self._is_valid_python(code):
            raise RuntimeError(
                f"Meta-agent did not produce valid Python code. "
                f"Response preview: {response.content[:300]}"
            )

        # Write the target agent
        agent_path = working_dir / "target_agent.py"
        agent_path.write_text(code)

        # Write the agent context document
        self._write_context(working_dir, prompt, response)

        return agent_path

    def _build_prompt(self, sample_data: Optional[dict]) -> str:
        """Construct the meta-agent prompt from task context."""
        parts = []

        parts.append("# Task Definition\n")
        parts.append(f"**Task ID**: {self.manifest.task_id}")
        parts.append(f"**Type**: {self.manifest.task_type.value}")
        parts.append(f"**Objective**: {self.manifest.objective}")
        if self.manifest.description:
            parts.append(f"**Description**: {self.manifest.description}")
        parts.append("")

        parts.append("# Output Format\n")
        parts.append(f"**Format**: {self.manifest.output_format}")
        if self.manifest.submission_schema:
            parts.append(f"**Schema**: {json.dumps(self.manifest.submission_schema, indent=2)}")
        parts.append("")

        parts.append("# Allowed Data Splits\n")
        allowed = [name for name, split in self.manifest.splits.items()
                   if split.usable_for_training or split.usable_for_model_selection]
        for name in allowed:
            split = self.manifest.splits[name]
            parts.append(f"- {name}: data/{split.path}")
            parts.append(f"  - labels_visible: {split.labels_visible}")
            parts.append(f"  - usable_for_training: {split.usable_for_training}")
        parts.append("")
        parts.append("All data paths are relative to the --dataset_dir you receive as a command-line argument.")
        parts.append("For example, if --dataset_dir=/path/to/examples/law_classification, then train_public is at /path/to/examples/law_classification/data/train_public.csv")
        parts.append("")

        parts.append("# Constraints\n")
        for c in self.manifest.constraints:
            parts.append(f"- {c}")
        parts.append("")

        parts.append("# Evaluator Contract\n")
        parts.append("Your submission.csv will be evaluated by: "
                     f"{list(self.manifest.evaluators.keys())}")
        parts.append("The evaluator expects specific column names and formats.")
        parts.append("")

        if sample_data:
            parts.append("# Sample Data (first 3 examples from train_public)\n")
            parts.append("```")
            for i, example in enumerate(sample_data.get("examples", [])[:3]):
                parts.append(f"Example {i + 1}: {json.dumps(example, indent=2)}")
            parts.append("```")
            parts.append("")

        parts.append("# Your Task\n")
        parts.append("Write a complete Python script named target_agent.py that:")
        parts.append("1. Parses --dataset_dir, --working_dir, and optionally --split_name from sys.argv")
        parts.append("   - If --split_name is provided, read data/<split_name>.csv from dataset_dir")
        parts.append("   - Otherwise, default split_name to 'dev_public' and read data/dev_public.csv")
        parts.append("   - IMPORTANT: all CSV files live under <dataset_dir>/data/ subdirectory")
        parts.append("2. Reads allowed data from dataset_dir")
        parts.append("3. Solves the task using the model via OpenAI-compatible API: "
                     f"The OpenAI client must be configured with "
                     f"base_url='{self.llm_base_url}', "
                     f"api_key='{self.llm_api_key}', "
                     f"model='{self.llm_model}'. "
                     f"These are the ONLY values to use — do NOT hardcode localhost:8000 or qwen3.6.")
        parts.append("4. Writes submission.csv to working_dir with columns: id,prediction")
        parts.append("   - One row per example in the input CSV")
        parts.append("   - IDs must match exactly from the input")
        parts.append("5. Writes agent_execution.json to working_dir with full trace")
        parts.append("")
        parts.append("Use openai library. Use pandas for data loading. "
                     "Be efficient and produce working code.")
        parts.append("")
        parts.append("CRITICAL: When constructing the OpenAI client in generated code:\n"
                     f"    client = OpenAI(base_url=\"{self.llm_base_url}\", api_key=\"{self.llm_api_key}\")\n"
                     f"    model_name = \"{self.llm_model}\"\n")
        parts.append("")
        parts.append("Output ONLY the Python code. No markdown fences. No explanation.")

        return "\n".join(parts)

    def _extract_code(self, response: str) -> str:
        """
        Extract Python code from the LLM response.
        Handles cases where the model wraps output in code fences.
        """
        response = response.strip()

        # Strip markdown fences if present
        if response.startswith("```"):
            lines = response.split("\n")
            # Find the end of the code block
            start = 1  # skip opening fence line
            end = len(lines)
            for i in range(1, len(lines)):
                if lines[i].strip() == "```":
                    end = i
                    break
            response = "\n".join(lines[start:end])

        return response

    def _is_valid_python(self, code: str) -> bool:
        """Basic sanity check that the code looks like Python."""
        if not code.strip():
            return False
        # Must have imports and function/class definitions
        has_import = "import " in code or "from " in code
        has_function = "def " in code or "class " in code
        return has_import and has_function

    def _write_context(self, working_dir: Path, prompt: str, response) -> None:
        """Write meta-agent context doc for audit."""
        context = {
            "agent_type": "meta_agent",
            "generation": 1,
            "prompt_preview": prompt[:1000],
            "response_preview": response.content[:1000],
            "prompt_hash": response.prompt_hash,
            "model": response.model,
            "latency_ms": response.latency_ms,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
        (working_dir / "meta_agent_context.json").write_text(json.dumps(context, indent=2))
