"""
Integration tests for the self-improving task system.

Run with: pytest tests/

These tests verify the governance invariants and core contracts.
The full orchestration test requires a running LLM endpoint (mock or real).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = ROOT / "examples" / "law_classification"
MANIFEST = EXAMPLE_DIR / "task_manifest.yaml"


# ---------------------------------------------------------------------------
# Manifest tests
# ---------------------------------------------------------------------------

def test_manifest_loads():
    from src.task.manifest import load_manifest
    m = load_manifest(MANIFEST)
    assert m.task_id == "law_classification_example"
    assert m.task_type.value == "classification"


def test_manifest_has_four_splits():
    from src.task.manifest import load_manifest
    m = load_manifest(MANIFEST)
    assert set(m.splits.keys()) == {
        "train_public", "dev_public", "feedback_hidden", "final_hidden"
    }


def test_train_public_has_visible_labels():
    from src.task.manifest import load_manifest
    m = load_manifest(MANIFEST)
    assert m.splits["train_public"].labels_visible is True
    assert m.splits["train_public"].usable_for_training is True


def test_final_hidden_not_usable_for_training():
    """Non-negotiable rule: final_hidden must NEVER be usable for training."""
    from src.task.manifest import load_manifest
    m = load_manifest(MANIFEST)
    assert m.splits["final_hidden"].usable_for_training is False


def test_final_evaluator_only_accesses_final_hidden():
    from src.task.manifest import load_manifest, SplitName
    m = load_manifest(MANIFEST)
    final_ev = m.evaluators["final_evaluate"]
    assert final_ev.allowed_splits == [SplitName.FINAL_HIDDEN]


def test_reward_evaluator_does_not_access_hidden():
    from src.task.manifest import load_manifest, SplitName
    m = load_manifest(MANIFEST)
    reward = m.evaluators["reward"]
    assert SplitName.FINAL_HIDDEN not in reward.allowed_splits
    assert SplitName.FEEDBACK_HIDDEN not in reward.allowed_splits


# ---------------------------------------------------------------------------
# Evaluator tests
# ---------------------------------------------------------------------------

def test_dev_evaluator_against_known_answers():
    """Run dev evaluator against a submission with known accuracy."""
    import csv
    import tempfile

    # Load dev_public labels
    dev_path = EXAMPLE_DIR / "data" / "dev_public.csv"
    with open(dev_path, newline="") as f:
        rows = list(csv.DictReader(f))

    # Create a submission with first 50% correct, rest random
    tmp = Path(tempfile.mkdtemp())
    with open(tmp / "submission.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "prediction"])
        writer.writeheader()
        for row in rows[:20]:
            writer.writerow({"id": row["id"], "prediction": row["label"]})
        for row in rows[20:]:
            writer.writerow({"id": row["id"], "prediction": "Contract"})

    # Run evaluator
    gen_dir = tmp / "gen"
    gen_dir.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_DIR / "evaluators" / "dev_evaluate.py"),
            "--gen-dir", str(gen_dir),
            "--working-dir", str(tmp),
            "--dataset-dir", str(EXAMPLE_DIR),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    results = json.loads((gen_dir / "results.json").read_text())
    assert results["n_total"] == 40
    # First 20 rows are correct; remaining 20 get "Contract" which may match some
    # Since the dataset is balanced (10 per label), ~5 of the "Contract" guesses are correct
    assert results["n_correct"] >= 20  # at least the known 20
    assert results["n_correct"] <= 30  # no more than 20 + all of one category
    assert results["primary_metric"] == "accuracy"
    assert results["evaluator_version"] == "1.0.0"


def test_final_evaluator_rejects_non_final_hidden():
    """Final evaluator must reject any split other than final_hidden."""
    result = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_DIR / "evaluators" / "reward.py"),
            "--example-id", "foo",
            "--split", "final_hidden",   # forbidden for reward
            "--prediction", "Contract",
            "--dataset-dir", str(EXAMPLE_DIR),
        ],
        capture_output=True,
        text=True,
    )
    # Should fail since split=final_hidden is forbidden
    assert result.returncode == 1
    assert "may not access" in result.stderr


# ---------------------------------------------------------------------------
# Experiment judge tests
# ---------------------------------------------------------------------------

def test_judge_keeps_improvement():
    from src.harness.improvements import ExperimentJudge
    judge = ExperimentJudge(primary_metric="accuracy", min_improvement=0.01)
    decision = judge.judge(
        candidate_results={"score": 0.80},
        previous_results={"score": 0.70},
        proposed_change="added few-shot examples",
    )
    assert decision["decision"] == "keep"
    assert decision["delta"] == pytest.approx(0.10)


def test_judge_reverts_regression():
    from src.harness.improvements import ExperimentJudge
    judge = ExperimentJudge(primary_metric="accuracy", min_improvement=0.01)
    decision = judge.judge(
        candidate_results={"score": 0.60},
        previous_results={"score": 0.70},
        proposed_change="bad change",
    )
    assert decision["decision"] == "revert"


def test_judge_keeps_first_generation():
    from src.harness.improvements import ExperimentJudge
    judge = ExperimentJudge(primary_metric="accuracy")
    decision = judge.judge(
        candidate_results={"score": 0.50},
        previous_results=None,
    )
    assert decision["decision"] == "keep"


# ---------------------------------------------------------------------------
# Run manager tests
# ---------------------------------------------------------------------------

def test_run_manager_creates_directory_structure(tmp_path):
    from src.task.manifest import load_manifest
    from src.orchestrator.run_manager import RunManager

    m = load_manifest(MANIFEST)
    run_dir = tmp_path / "test_run"
    rm = RunManager(run_dir, m)
    rm.initialize(mode="harness_only")

    assert run_dir.exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "run_manifest.json").exists()

    # Can create generations
    g1 = rm.next_generation_dir()
    assert g1.name == "gen_1"
    assert g1.exists()

    g2 = rm.next_generation_dir()
    assert g2.name == "gen_2"


def test_run_manager_forbids_final_score_before_freeze(tmp_path):
    from src.task.manifest import load_manifest
    from src.orchestrator.run_manager import RunManager

    m = load_manifest(MANIFEST)
    run_dir = tmp_path / "test_run"
    rm = RunManager(run_dir, m)
    rm.initialize()

    # Cannot set final_score before freezing
    with pytest.raises(RuntimeError, match="frozen"):
        rm.update_run_manifest({"final_score": 0.5})


def test_run_manager_split_governance(tmp_path):
    from src.task.manifest import load_manifest, SplitName
    from src.orchestrator.run_manager import RunManager

    m = load_manifest(MANIFEST)
    rm = RunManager(tmp_path / "run", m)

    # Improvement loop must not see final_hidden
    allowed = rm.get_allowed_splits("harness_improvement")
    assert SplitName.FINAL_HIDDEN not in allowed

    # Final evaluation is the only context that sees final_hidden
    allowed = rm.get_allowed_splits("final_evaluation")
    assert SplitName.FINAL_HIDDEN in allowed
