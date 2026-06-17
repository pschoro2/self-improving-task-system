#!/usr/bin/env python3
"""
Development Evaluator for Law Classification Task.

Computes aggregate accuracy on dev_public. Used by the experiment judge
to make keep/revert/revise decisions during the improvement loop.

Contract:
  python dev_evaluate.py --gen-dir <path> --working-dir <path> --dataset-dir <path>

  Writes: {gen-dir}/results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


VALID_LABELS = {"Contract", "Tort", "Criminal", "Property"}


def load_gold_labels(dataset_dir: Path, split: str) -> dict[str, str]:
    """Load gold labels for a split."""
    csv_path = dataset_dir / "data" / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split file not found: {csv_path}")

    labels = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "id" in row and "label" in row:
                labels[row["id"].strip()] = row["label"].strip()
    return labels


def load_submission(working_dir: Path) -> dict[str, str]:
    """Load predictions from submission.csv."""
    submission_path = working_dir / "submission.csv"
    if not submission_path.exists():
        raise FileNotFoundError(f"Submission not found: {submission_path}")

    predictions = {}
    with open(submission_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            id_col = "id" if "id" in row else "example_id"
            pred_col = "prediction" if "prediction" in row else "label"
            if id_col in row and pred_col in row:
                predictions[row[id_col].strip()] = row[pred_col].strip()
    return predictions


def compute_accuracy(gold: dict[str, str], predictions: dict[str, str]) -> dict:
    """Compute accuracy with detailed failure tracking."""
    n_total = len(gold)
    n_correct = 0
    invalid_format = 0
    failures = []

    for example_id, expected in gold.items():
        if example_id not in predictions:
            failures.append({
                "id": example_id,
                "expected": expected,
                "got": "<missing>",
                "category": "missing",
            })
            continue

        predicted = predictions[example_id]
        if predicted not in VALID_LABELS:
            invalid_format += 1
            failures.append({
                "id": example_id,
                "expected": expected,
                "got": predicted,
                "category": "invalid_format",
            })
            continue

        if predicted == expected:
            n_correct += 1
        else:
            failures.append({
                "id": example_id,
                "expected": expected,
                "got": predicted,
                "category": "wrong_label",
            })

    # Per-label accuracy
    per_label = {}
    for label in VALID_LABELS:
        total = sum(1 for v in gold.values() if v == label)
        correct = sum(
            1 for ex_id, v in gold.items()
            if v == label and predictions.get(ex_id) == v
        )
        per_label[label] = correct / total if total > 0 else 0.0

    score = n_correct / n_total if n_total > 0 else 0.0
    coverage = len(predictions) / n_total if n_total > 0 else 0.0
    valid_format_rate = (n_total - invalid_format - (n_total - len(predictions))) / n_total if n_total > 0 else 0.0

    return {
        "score": score,
        "primary_metric": "accuracy",
        "n_total": n_total,
        "n_correct": n_correct,
        "n_predicted": len(predictions),
        "n_missing": n_total - len(set(predictions.keys()) & set(gold.keys())),
        "n_invalid_format": invalid_format,
        "valid_format_rate": max(0.0, valid_format_rate),
        "coverage": coverage,
        "per_label_accuracy": per_label,
        "failure_summary": {
            "first_10_failures": failures[:10],
            "by_category": {
                "missing": sum(1 for f in failures if f["category"] == "missing"),
                "invalid_format": sum(1 for f in failures if f["category"] == "invalid_format"),
                "wrong_label": sum(1 for f in failures if f["category"] == "wrong_label"),
            },
        },
        "evaluator_version": "1.0.0",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Development evaluator")
    parser.add_argument("--gen-dir", required=True, help="Generation directory")
    parser.add_argument("--working-dir", required=True, help="Working directory with submission.csv")
    parser.add_argument("--dataset-dir", required=True, help="Task dataset directory")
    args = parser.parse_args()

    gen_dir = Path(args.gen_dir)
    working_dir = Path(args.working_dir)
    dataset_dir = Path(args.dataset_dir)

    try:
        gold = load_gold_labels(dataset_dir, "dev_public")
        predictions = load_submission(working_dir)
        results = compute_accuracy(gold, predictions)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    # Write results.json to gen_dir
    results_path = gen_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))

    # Print summary
    print(f"Dev Evaluation Complete:")
    print(f"  Score: {results['score']:.4f}")
    print(f"  Correct: {results['n_correct']}/{results['n_total']}")
    print(f"  Per-label: {results['per_label_accuracy']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
