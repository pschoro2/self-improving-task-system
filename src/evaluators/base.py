"""
Evaluator Base and Development Evaluator

Evaluators must obey a strict contract:
  Input: --gen-dir, --working-dir, --dataset-dir
  Output: results.json in gen-dir

Results format:
{
  "score": float,
  "primary_metric": str,
  "n_total": int,
  "n_correct": int,
  "secondary_metrics": dict,
  "failure_summary": dict,
  "evaluator_version": str
}

The evaluator must NOT modify agent or training files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Protocol

from src.task.manifest import TaskManifest


class EvaluatorResults:
    """Standard results structure for all evaluators."""

    def __init__(
        self,
        score: float,
        primary_metric: str,
        n_total: int,
        n_correct: int = 0,
        secondary_metrics: dict | None = None,
        failure_summary: dict | None = None,
        evaluator_version: str = "1.0.0",
    ):
        self.score = score
        self.primary_metric = primary_metric
        self.n_total = n_total
        self.n_correct = n_correct
        self.secondary_metrics = secondary_metrics or {}
        self.failure_summary = failure_summary or {}
        self.evaluator_version = evaluator_version

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "primary_metric": self.primary_metric,
            "n_total": self.n_total,
            "n_correct": self.n_correct,
            "secondary_metrics": self.secondary_metrics,
            "failure_summary": self.failure_summary,
            "evaluator_version": self.evaluator_version,
        }

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))


class Evaluator(Protocol):
    """Protocol all evaluators must implement."""

    def evaluate(
        self,
        gen_dir: Path,
        working_dir: Path,
        dataset_dir: Path,
    ) -> EvaluatorResults:
        ...


class DevEvaluator:
    """
    Development evaluator for the MVP.

    Evaluates the target agent's submission against dev_public labels.
    Produces standard results.json for feedback and experiment judging.
    """

    def __init__(self, task_manifest: TaskManifest):
        self.manifest = task_manifest

    def evaluate(
        self,
        gen_dir: Path,
        working_dir: Path,
        dataset_dir: Path,
    ) -> EvaluatorResults:
        """
        Run development evaluation:
        - Read submission.csv from working_dir
        - Read dev_public labels
        - Compare and compute primary metric
        """
        gen_dir = Path(gen_dir)
        working_dir = Path(working_dir)
        dataset_dir = Path(dataset_dir)

        submission_path = working_dir / "submission.csv"
        if not submission_path.exists():
            raise FileNotFoundError(f"Submission not found: {submission_path}")

        # Load dev_public labels
        dev_split = self.manifest.splits.get("dev_public")
        if not dev_split:
            raise ValueError("Task manifest missing dev_public split")
        if not dev_split.labels_visible:
            raise ValueError("dev_public labels not visible (governance violation)")

        dev_path = dataset_dir / dev_split.path
        if not dev_path.exists():
            raise FileNotFoundError(f"Dev data not found: {dev_path}")

        # Load gold labels
        gold = self._load_labels(dev_path)

        # Load predictions
        predictions = self._load_submission(submission_path)

        # Validate
        if len(predictions) == 0:
            return EvaluatorResults(
                score=0.0,
                primary_metric=self.manifest.primary_metric,
                n_total=len(gold),
                n_correct=0,
                failure_summary={"error": "empty_submission"},
            )

        # Determine metric
        metric = self.manifest.primary_metric
        if metric == "accuracy":
            score, n_correct, failures = self._compute_accuracy(gold, predictions)
        elif metric == "exact_match":
            score, n_correct, failures = self._compute_exact_match(gold, predictions)
        else:
            raise ValueError(f"Unsupported primary metric: {metric}")

        results = EvaluatorResults(
            score=score,
            primary_metric=metric,
            n_total=len(gold),
            n_correct=n_correct,
            secondary_metrics={
                "n_predictions": len(predictions),
                "coverage": len(predictions) / len(gold) if gold else 0.0,
            },
            failure_summary={"first_10_failures": failures[:10]},
        )

        # Write results.json to gen_dir
        results.write(gen_dir / "results.json")

        return results

    def _load_labels(self, path: Path) -> dict[str, str]:
        """Load gold labels from dev_public CSV. Returns {id: label}."""
        labels = {}
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Assume columns: 'id' (or 'example_id'), 'label' (or 'target')
                id_col = "id" if "id" in row else "example_id"
                label_col = "label" if "label" in row else "target"
                if id_col in row and label_col in row:
                    labels[row[id_col]] = str(row[label_col]).strip()
        return labels

    def _load_submission(self, path: Path) -> dict[str, str]:
        """Load submission CSV. Returns {id: prediction}."""
        predictions = {}
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                id_col = "id" if "id" in row else "example_id"
                pred_col = "prediction" if "prediction" in row else "label"
                if id_col in row and pred_col in row:
                    predictions[row[id_col]] = str(row[pred_col]).strip()
        return predictions

    def _compute_accuracy(
        self, gold: dict[str, str], predictions: dict[str, str]
    ) -> tuple[float, int, list[dict]]:
        """Compute accuracy score. Returns (score, n_correct, failure_list)."""
        n_total = len(gold)
        n_correct = 0
        failures = []

        for example_id, expected in gold.items():
            if example_id not in predictions:
                failures.append({
                    "id": example_id,
                    "expected": expected,
                    "got": "<missing>",
                })
                continue

            predicted = predictions[example_id]
            if predicted == expected:
                n_correct += 1
            else:
                failures.append({
                    "id": example_id,
                    "expected": expected,
                    "got": predicted,
                })

        score = n_correct / n_total if n_total > 0 else 0.0
        return score, n_correct, failures

    def _compute_exact_match(
        self, gold: dict[str, str], predictions: dict[str, str]
    ) -> tuple[float, int, list[dict]]:
        """
        Exact match with case normalization and whitespace stripping.
        """
        n_total = len(gold)
        n_correct = 0
        failures = []

        def normalize(s: str) -> str:
            return s.strip().lower()

        for example_id, expected in gold.items():
            if example_id not in predictions:
                failures.append({
                    "id": example_id,
                    "expected": expected,
                    "got": "<missing>",
                })
                continue

            predicted = predictions[example_id]
            if normalize(predicted) == normalize(expected):
                n_correct += 1
            else:
                failures.append({
                    "id": example_id,
                    "expected": expected,
                    "got": predicted,
                })

        score = n_correct / n_total if n_total > 0 else 0.0
        return score, n_correct, failures
