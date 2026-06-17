"""
Experiment Judge

After each generation's dev evaluation, decides whether to:
  - keep: the change improved dev metric and passed regression gates
  - revert: the change regressed performance
  - revise: the result is ambiguous / noisy

This is the scientific experiment loop decision-maker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


class ExperimentJudge:
    """Decides keep/revert/revise for each generation candidate."""

    def __init__(
        self,
        primary_metric: str,
        min_improvement: float = 0.01,
        max_decrease: float = 0.005,
        require_valid_format_rate: float = 0.95,
    ):
        self.primary_metric = primary_metric
        self.min_improvement = min_improvement
        self.max_decrease = max_decrease
        self.require_valid_format_rate = require_valid_format_rate

    def judge(
        self,
        candidate_results: dict[str, Any],
        previous_results: Optional[dict[str, Any]],
        proposed_change: str = "",
    ) -> dict[str, Any]:
        """
        Compare candidate against previous best.
        Returns a decision record.
        """
        candidate_score = candidate_results.get("score", 0.0)
        previous_score = (
            previous_results.get("score", 0.0) if previous_results else None
        )

        # Check format validity regression
        coverage = candidate_results.get("secondary_metrics", {}).get("coverage", 1.0)
        format_ok = coverage >= self.require_valid_format_rate

        decision_record: dict[str, Any] = {
            "decision": "pending",
            "proposed_change": proposed_change,
            "primary_metric": self.primary_metric,
            "previous_value": previous_score,
            "candidate_value": candidate_score,
            "delta": (
                candidate_score - previous_score
                if previous_score is not None
                else None
            ),
            "min_required_improvement": self.min_improvement,
            "regression_gates": {
                "valid_format_rate": "pass" if format_ok else "fail",
            },
            "reason": "",
        }

        # If no previous generation exists, keep by default (it's gen_1)
        if previous_score is None:
            decision_record["decision"] = "keep"
            decision_record["reason"] = "First generation; keeping as baseline."
            return decision_record

        # Compute delta
        delta = candidate_score - previous_score

        # Regression gate
        if not format_ok:
            decision_record["decision"] = "revert"
            decision_record["reason"] = (
                f"Format regression: coverage={coverage:.3f} below "
                f"threshold {self.require_valid_format_rate}"
            )
            return decision_record

        # Improvement check
        if delta >= self.min_improvement:
            decision_record["decision"] = "keep"
            decision_record["reason"] = (
                f"Improved {self.primary_metric} by {delta:.4f} "
                f"(>= min improvement {self.min_improvement})"
            )
            return decision_record

        if delta < -self.max_decrease:
            decision_record["decision"] = "revert"
            decision_record["reason"] = (
                f"Regressed {self.primary_metric} by {abs(delta):.4f} "
                f"(> max decrease {self.max_decrease})"
            )
            return decision_record

        # Ambiguous zone
        decision_record["decision"] = "revise"
        decision_record["reason"] = (
            f"Change in {self.primary_metric} is {delta:.4f}, "
            f"which is ambiguous (between -{self.max_decrease} and "
            f"+{self.min_improvement}). Consider a different change."
        )
        return decision_record

    def write_decision(self, gen_dir: Path, decision: dict[str, Any]) -> None:
        """Write the experiment decision record to gen_dir."""
        (Path(gen_dir) / "experiment_decision.json").write_text(
            json.dumps(decision, indent=2)
        )
