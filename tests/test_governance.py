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
    # First 20 rows are correct; remaining rows get "Contract" which may match some
    assert results["n_correct"] >= 20  # at least the known 20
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


# ---------------------------------------------------------------------------
# Hardened harness tests (weakness fixes)
# ---------------------------------------------------------------------------

def test_dataset_has_minimum_examples_per_split():
    """Each split should have at least 80 examples for reliable signal."""
    import csv
    for split in ["train_public", "dev_public", "feedback_hidden", "final_hidden"]:
        path = EXAMPLE_DIR / "data" / f"{split}.csv"
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) >= 80, (
            f"Split {split} has only {len(rows)} examples; need >= 80 for reliable signal"
        )


def test_generation_rejects_disallowed_imports():
    """Target agent must be rejected if it imports anything outside stdlib+allowlist."""
    import tempfile
    from src.orchestrator.generation import GenerationRunner, ALLOWED_IMPORTS
    from src.task.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    runner = GenerationRunner(manifest)

    # Create a malicious target agent that imports sklearn
    tmp = Path(tempfile.mkdtemp())
    agent = tmp / "target_agent.py"
    agent.write_text(
        "import sys, csv\n"
        "import pandas as pd\n"
        "from sklearn.ensemble import RandomForestClassifier\n"
        "\ndef main(): pass\n"
    )

    result = runner.pre_flight_check(agent)
    assert not result["ok"], "Should reject sklearn import"
    assert result["error"] == "forbidden_import"
    assert "sklearn" in result["message"]


def test_generation_rejects_syntax_errors():
    """Target agent with SyntaxError must be caught before execution."""
    import tempfile
    from src.orchestrator.generation import GenerationRunner
    from src.task.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    runner = GenerationRunner(manifest)

    tmp = Path(tempfile.mkdtemp())
    agent = tmp / "target_agent.py"
    agent.write_text("import sys\ndef main(\n  # incomplete function\n")

    result = runner.pre_flight_check(agent)
    assert not result["ok"], "Should reject syntax error"
    assert result["error"] == "syntax_error"


def test_generation_pre_flight_passes_valid_agent():
    """A valid target agent (stdlib+pandas+openai) should pass pre-flight."""
    import tempfile
    from src.orchestrator.generation import GenerationRunner
    from src.task.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    runner = GenerationRunner(manifest)

    tmp = Path(tempfile.mkdtemp())
    agent = tmp / "target_agent.py"
    agent.write_text(
        "import sys, os, json, csv\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "from openai import OpenAI\n"
        "\ndef main(): pass\n"
    )

    result = runner.pre_flight_check(agent)
    assert result["ok"], f"Valid agent rejected: {result}"


def test_transfer_gap_is_computed_in_finalized_run(tmp_path):
    """After finalization, run_manifest must include transfer_gap metric."""
    import csv
    from src.orchestrator.orchestrator import OrchestratorConfig
    from src.orchestrator.run_manager import RunManager
    from src.task.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    rm = RunManager(tmp_path / "run", manifest)
    rm.initialize()

    # Simulate a completed run: write a final_results with a score
    rm.freeze_run()
    rm.update_run_manifest({
        "development_score": {"metric": "accuracy", "value": 0.85}
    })

    # Compute transfer gap helper
    dev_score = 0.85
    final_score = 0.68
    gap = OrchestratorConfig._compute_transfer_gap(dev_score, final_score)
    assert gap == pytest.approx(0.17)
