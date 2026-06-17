"""
Feedback Agent

Improves the target agent after each generation by proposing exactly ONE
bounded harness change. The feedback agent receives:

  - Current generation's target_agent.py
  - Execution trace and stdout/stderr
  - Dev evaluator results
  - Previous generation summaries
  - Task constraints

And returns an improved target_agent.py for the next generation.

The feedback agent must NOT:
  - Access final_hidden labels or scores
  - Modify evaluator code
  - See final evaluation results
  - Propose more than one change at a time
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from src.agents.llm_client import LLMClient
from src.task.manifest import TaskManifest


SYSTEM_PROMPT = """\
You are the feedback agent in a bounded self-improving task system.

Your job: Given the current target agent, its execution trace, and dev
evaluation results, propose EXACTLY ONE bounded harness change and
produce an improved target_agent.py.

A "bounded harness change" is one of:
  - Improve the prompt template
  - Add better parsing or output validation
  - Add retry logic for failures
  - Improve data preprocessing or postprocessing
  - Use examples more effectively (few-shot)
  - Add self-consistency / majority voting
  - Fix a parsing bug seen in the failures
  - Strengthen the output format enforcement

You must NOT:
  - Change the task objective
  - Modify the model (weights are fixed in harness mode)
  - Access or mention final_hidden data
  - Propose more than one major change
  - Rewrite the agent from scratch if a smaller fix would work

Your response must be:

{
  "proposed_change": "Short description of the one change",
  "reasoning": "Why this change should help based on the failures observed",
  "expected_improvement": "Which metric you expect to improve and by how much",
  "risk": "What could go wrong with this change",
  "code": "<full Python source of improved target_agent.py>"
}

The code field must contain the FULL Python source (not a diff).
Do not include markdown fences or preamble in the code field.
"""


class FeedbackAgent:
    """
    Proposes one bounded harness change per generation based on
    execution traces and dev evaluation results.
    """

    def __init__(self, llm: LLMClient, task_manifest: TaskManifest,
                 llm_base_url: str = "http://localhost:8000/v1",
                 llm_model: str = "qwen3.6",
                 llm_api_key: str = "EMPTY"):
        self.llm = llm
        self.manifest = task_manifest
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.llm_api_key = llm_api_key

    def propose_improvement(
        self,
        current_agent_code: str,
        execution_trace: dict[str, Any],
        dev_results: dict[str, Any],
        previous_generations: list[dict[str, Any]],
        gen_dir: Path,
    ) -> dict[str, Any]:
        """
        Analyze failures and propose one bounded harness change.

        Returns a dict with:
          proposed_change: str
          reasoning: str
          expected_improvement: str
          risk: str
          code: str (full Python source of new target_agent.py)
        """
        gen_dir = Path(gen_dir)
        gen_dir.mkdir(parents=True, exist_ok=True)

        prompt = self._build_feedback_prompt(
            current_agent_code=current_agent_code,
            execution_trace=execution_trace,
            dev_results=dev_results,
            previous_generations=previous_generations,
        )

        response = self.llm.complete(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=12000,
            temperature=0.3,
        )

        # Parse the JSON response
        try:
            decision = json.loads(response.content)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            decision = self._extract_json(response.content)

        if not decision or "code" not in decision:
            raise RuntimeError(
                f"Feedback agent did not produce structured decision. "
                f"Response preview: {response.content[:500]}"
            )

        # Write the feedback context and decision for audit
        self._write_feedback_record(gen_dir, decision, response, prompt)

        return decision

    def _build_feedback_prompt(
        self,
        current_agent_code: str,
        execution_trace: dict[str, Any],
        dev_results: dict[str, Any],
        previous_generations: list[dict[str, Any]],
    ) -> str:
        """Build the prompt for the feedback agent."""
        parts = []

        parts.append("# Current Target Agent Code\n")
        parts.append("```python")
        parts.append(current_agent_code)
        parts.append("```\n")

        parts.append("# Dev Evaluation Results\n")
        parts.append(f"- Score: {dev_results.get('score', 'N/A')}")
        parts.append(f"- Primary metric: {dev_results.get('primary_metric', 'N/A')}")
        parts.append(f"- Total examples: {dev_results.get('n_total', 'N/A')}")
        parts.append(f"- Correct examples: {dev_results.get('n_correct', 'N/A')}")

        if dev_results.get("failure_summary"):
            parts.append(f"\n## Failure Summary\n")
            failure_summary = dev_results["failure_summary"]
            if isinstance(failure_summary, dict):
                for k, v in failure_summary.items():
                    parts.append(f"- {k}: {v}")
            else:
                parts.append(f"```\n{failure_summary}\n```")
        parts.append("")

        parts.append("# Execution Trace\n")
        # Include relevant parts of the trace, truncated
        trace_summary = self._summarize_trace(execution_trace)
        parts.append(f"```\n{trace_summary}\n```\n")

        if previous_generations:
            parts.append("# Previous Generations History\n")
            for i, gen in enumerate(previous_generations, 1):
                parts.append(f"## Generation {i}")
                parts.append(f"- Decision: {gen.get('decision', 'unknown')}")
                parts.append(
                    f"- Score: {gen.get('score', 'N/A')} "
                    f"(metric: {gen.get('metric', 'unknown')})"
                )
                if gen.get("proposed_change"):
                    parts.append(f"- Change attempted: {gen['proposed_change']}")
                if gen.get("reasoning"):
                    parts.append(f"- Reasoning: {gen['reasoning'][:200]}")
            parts.append("")
        else:
            parts.append("# No Previous Generations\n")
            parts.append("This is generation 2 — the first feedback cycle.\n")

        parts.append("# Your Task\n")
        parts.append("Propose EXACTLY ONE bounded harness change. Respond with JSON:\n")
        parts.append('{')
        parts.append('  "proposed_change": "...",')
        parts.append('  "reasoning": "...",')
        parts.append('  "expected_improvement": "...",')
        parts.append('  "risk": "...",')
        parts.append('  "code": "<full Python source>"')
        parts.append('}')

        parts.append("")
        parts.append("# CRITICAL — Runtime LLM Configuration\n")
        parts.append(f"The target agent MUST use this exact OpenAI config (do NOT change):\n"
                     f"    OpenAI(base_url=\"{self.llm_base_url}\", api_key=\"{self.llm_api_key}\")\n"
                     f"    model = \"{self.llm_model}\"\n")

        parts.append("# CRITICAL — Split Handling\n")
        parts.append("The target agent MUST accept --split_name argument and read from "
                     "<dataset_dir>/data/<split_name>.csv. Default to dev_public.csv "
                     "if not provided. "
                     "IMPORTANT: all CSV files live under the <dataset_dir>/data/ subdirectory.\n")

        return "\n".join(parts)

    def _summarize_trace(self, execution_trace: dict) -> str:
        """Summarize the execution trace for the feedback prompt."""
        if not execution_trace:
            return "(no execution trace)"

        summary_parts = []

        # Overall status
        summary_parts.append(f"Status: {execution_trace.get('status', 'unknown')}")

        # Number of LLM calls
        calls = execution_trace.get("llm_calls", [])
        summary_parts.append(f"LLM calls: {len(calls)}")

        # Errors
        errors = execution_trace.get("errors", [])
        if errors:
            summary_parts.append(f"Errors ({len(errors)}):")
            for err in errors[:5]:
                if isinstance(err, dict):
                    summary_parts.append(f"  - {err.get('message', str(err))[:200]}")
                else:
                    summary_parts.append(f"  - {str(err)[:200]}")

        # Retries
        retries = execution_trace.get("retries", [])
        if retries:
            summary_parts.append(f"Retries: {len(retries)}")

        # Sample traces (first few)
        intermediate = execution_trace.get("intermediate_decisions", [])
        if intermediate:
            summary_parts.append(f"Intermediate decisions: {len(intermediate)}")
            for dec in intermediate[:3]:
                summary_parts.append(f"  - {str(dec)[:150]}")

        return "\n".join(summary_parts)

    def _extract_json(self, content: str) -> Optional[dict]:
        """Try to extract JSON from a response that contains it."""
        # Try to find JSON block in markdown fences
        if "```json" in content:
            start = content.find("```json") + 7
            end = content.find("```", start)
            if end != -1:
                try:
                    return json.loads(content[start:end].strip())
                except json.JSONDecodeError:
                    pass

        if "```" in content:
            # Try code block without language spec
            parts = content.split("```")
            if len(parts) >= 3:
                try:
                    return json.loads(parts[1].strip())
                except json.JSONDecodeError:
                    pass

        return None

    def _write_feedback_record(
        self,
        gen_dir: Path,
        decision: dict,
        response,
        prompt: str,
    ) -> None:
        """Write the feedback record for audit."""
        record = {
            "agent_type": "feedback_agent",
            "prompt_hash": response.prompt_hash,
            "model": response.model,
            "latency_ms": response.latency_ms,
            "tokens": response.completion_tokens,
            "decision": {
                "proposed_change": decision.get("proposed_change", ""),
                "reasoning": decision.get("reasoning", ""),
                "expected_improvement": decision.get("expected_improvement", ""),
                "risk": decision.get("risk", ""),
            },
        }
        (gen_dir / "feedback_record.json").write_text(json.dumps(record, indent=2))

        # Write the improvement.md narrative
        md = f"# Generation Improvement\n\n"
        md += f"**Proposed Change**: {decision.get('proposed_change', 'N/A')}\n\n"
        md += f"**Reasoning**: {decision.get('reasoning', 'N/A')}\n\n"
        md += f"**Expected Improvement**: {decision.get('expected_improvement', 'N/A')}\n\n"
        md += f"**Risk**: {decision.get('risk', 'N/A')}\n\n"
        (gen_dir / "improvement.md").write_text(md)
