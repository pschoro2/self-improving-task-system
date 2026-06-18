"""
Freeze & Final Evaluation

After the improvement loop is done (budget exhausted, or user stops),
the orchestrator:
  1. Freezes the best generation's target agent
  2. Writes final manifest
  3. Runs final evaluation ONCE against final_hidden
  4. Writes final_results.json and final_manifest.json

This is the single point of contact with final_hidden, and it must
never be called during the improvement loop.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.task.manifest import TaskManifest


class FinalEvaluator:
    """
    Runs the final evaluation exactly once after freeze.

    The final evaluator:
      - Reads the frozen target agent and frozen checkpoint (if any)
      - Runs it on final_hidden inputs only
      - Writes submission.csv and final_results.json
      - NEVER exposes final labels or feedback-able signals
    """

    def __init__(self, task_manifest: TaskManifest):
        self.manifest = task_manifest

    def freeze_and_evaluate(
        self,
        run_dir: Path,
        best_gen_dir: Path,
        final_output_dir: Optional[Path] = None,
    ) -> dict:
        """
        Freeze the best generation, run final evaluation once, return results.
        """
        run_dir = Path(run_dir)
        best_gen_dir = Path(best_gen_dir)
        final_dir = final_output_dir or (run_dir / "final")

        # --- Step 1: Validate run manifest is frozen ---
        run_manifest_path = run_dir / "run_manifest.json"
        if not run_manifest_path.exists():
            raise FileNotFoundError(f"Run manifest not found: {run_manifest_path}")

        run_manifest = json.loads(run_manifest_path.read_text())
        if not run_manifest.get("frozen"):
            raise RuntimeError(
                "Cannot run final evaluation: run is not frozen. "
                "Call run_manager.freeze_run() first."
            )

        # --- Step 2: Create final directory and copy artifacts ---
        final_dir.mkdir(parents=True, exist_ok=True)

        # Copy target agent
        source_agent = best_gen_dir / "target_agent.py"
        if not source_agent.exists():
            raise FileNotFoundError(
                f"Target agent not found in best gen: {source_agent}"
            )
        frozen_agent = final_dir / "frozen_target_agent.py"
        frozen_agent.write_text(source_agent.read_text())

        # Copy any checkpoint, prompts, or other harness artifacts
        for artifact_name in ["train_config.yaml", "prompts"]:
            artifact_src = best_gen_dir / artifact_name
            if artifact_src.exists():
                artifact_dst = final_dir / f"frozen_{artifact_name}"
                if artifact_src.is_dir():
                    import shutil
                    shutil.copytree(artifact_src, artifact_dst)
                else:
                    artifact_dst.write_text(artifact_src.read_text())

        # --- Step 3: Record freeze hashes ---
        freeze_manifest = {
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "source_generation": best_gen_dir.name,
            "artifacts": self._hash_artifacts(final_dir),
            "evaluation": {
                "status": "pending",
                "started_at": None,
                "completed_at": None,
                "calls": 0,
            },
        }

        # --- Step 4: Run frozen agent on final_hidden ---
        # Use a working directory inside final/
        final_working = final_dir / "working"
        final_working.mkdir(parents=True, exist_ok=True)

        dataset_dir = Path(self.manifest.base_dir)
        start_time = time.time()
        freeze_manifest["evaluation"]["started_at"] = datetime.now(timezone.utc).isoformat()

        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(frozen_agent),
                    "--dataset_dir", str(dataset_dir),
                    "--working_dir", str(final_working),
                    "--split_name", "final_hidden",
                ],
                capture_output=True,
                text=True,
                timeout=3600,
                cwd=str(final_dir),
            )

            # Ensure directory exists before writing logs
            final_dir.mkdir(parents=True, exist_ok=True)
            (final_dir / "target_agent_stdout.log").write_text(result.stdout)
            (final_dir / "target_agent_stderr.log").write_text(result.stderr)
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            exit_code = -1

        elapsed = time.time() - start_time
        freeze_manifest["evaluation"]["completed_at"] = datetime.now(timezone.utc).isoformat()
        freeze_manifest["evaluation"]["calls"] = 1
        freeze_manifest["evaluation"]["elapsed_seconds"] = elapsed
        freeze_manifest["evaluation"]["exit_code"] = exit_code

        # --- Step 5: Score using the final evaluator ---
        submission_path = final_working / "submission.csv"
        final_score = None
        final_results = None

        if submission_path.exists():
            final_eval_path = self.manifest.get_evaluator_path("final_evaluate")
            if final_eval_path.exists():
                try:
                    eval_result = subprocess.run(
                        [
                            sys.executable,
                            str(final_eval_path),
                            "--gen-dir", str(final_dir),
                            "--working-dir", str(final_working),
                            "--dataset-dir", str(dataset_dir),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    (final_dir / "final_evaluator_stdout.log").write_text(eval_result.stdout)
                    (final_dir / "final_evaluator_stderr.log").write_text(eval_result.stderr)

                    final_results_path = final_dir / "final_results.json"
                    if final_results_path.exists():
                        final_results = json.loads(final_results_path.read_text())
                        final_score = final_results.get("score")
                except Exception as e:
                    final_results = {"error": str(e)}
            else:
                final_results = {"status": "no_final_evaluator", "submission_generated": True}

            if "error" not in (final_results or {}):
                freeze_manifest["evaluation"]["status"] = "completed"
            else:
                freeze_manifest["evaluation"]["status"] = "error"
        else:
            freeze_manifest["evaluation"]["status"] = "agent_failed"

        # --- Step 6: Update run manifest with final score ---
        run_manifest["final_score"] = final_score
        run_manifest["final_results"] = final_results
        run_manifest_path.write_text(json.dumps(run_manifest, indent=2))

        # --- Step 7: Write freeze manifest ---
        (final_dir / "final_manifest.json").write_text(
            json.dumps(freeze_manifest, indent=2)
        )

        return {
            "final_score": final_score,
            "final_results": final_results,
            "freeze_manifest": freeze_manifest,
        }

    def _hash_artifacts(self, directory: Path) -> dict[str, str]:
        """Hash all artifact files in a directory for reproducibility."""
        hashes = {}
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name != ".gitkeep":
                content = path.read_bytes()
                h = hashlib.sha256(content).hexdigest()
                # Store relative path → hash
                rel = str(path.relative_to(directory))
                hashes[rel] = h[:16]
        return hashes
