#!/usr/bin/env python3
"""
Reward Evaluator for Law Classification Task.

Computes per-example accuracy reward for rollouts on train_public or dev_public.
This evaluator NEVER accesses feedback_hidden or final_hidden labels.

Contract:
  python reward.py --example-id <id> --split <split_name> \
                    --prediction <label> --dataset-dir <dir>

  Prints: reward (float), e.g. 1.0 or 0.0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


SUPPORTED_SPLITS = {"train_public", "dev_public"}
VALID_LABELS = {"Contract", "Tort", "Criminal", "Property"}


def load_labels(dataset_dir: Path, split: str) -> dict[str, str]:
    """Load gold labels for a split. Raises if split is forbidden."""
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Reward evaluator may not access split: {split}")

    csv_path = dataset_dir / "data" / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split file not found: {csv_path}")

    labels = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            id_col = "id"
            label_col = "label"
            if id_col in row and label_col in row:
                labels[row[id_col]] = row[label_col].strip()
    return labels


def compute_reward(prediction: str, expected: str) -> float:
    """Return 1.0 if prediction == expected, else 0.0."""
    return 1.0 if prediction.strip() == expected.strip() else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-example reward evaluator")
    parser.add_argument("--example-id", required=True, help="ID of the example")
    parser.add_argument("--split", required=True, help="Split name (train_public or dev_public)")
    parser.add_argument("--prediction", required=True, help="Model prediction")
    parser.add_argument("--dataset-dir", required=True, help="Path to task dataset directory")
    parser.add_argument("--output-json", help="Optional: write result to this JSON path")
    args = parser.parse_args()

    # Load labels for this split
    try:
        labels = load_labels(Path(args.dataset_dir), args.split)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    # Validate prediction
    if args.prediction.strip() not in VALID_LABELS:
        reward = 0.0
    elif args.example_id not in labels:
        print(f"ERROR: example {args.example_id} not found in {args.split}", file=sys.stderr)
        return 1
    else:
        reward = compute_reward(args.prediction, labels[args.example_id])

    # Output
    if args.output_json:
        result = {
            "example_id": args.example_id,
            "split": args.split,
            "prediction": args.prediction,
            "expected": labels.get(args.example_id, "N/A"),
            "reward": reward,
            "reward_function": "task_accuracy_reward@1.0.0",
        }
        Path(args.output_json).write_text(json.dumps(result, indent=2))
    else:
        print(reward)

    return 0


if __name__ == "__main__":
    sys.exit(main())
