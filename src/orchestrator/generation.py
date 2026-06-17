"""
Generation Module

Orchestrates a single generation: runs the target agent on allowed data,
writes submission + execution trace, evaluates results using dev evaluator,
and records the generation outcome.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.task.manifest import TaskManifest


class GenerationRunner:
    """
    Executes a target agent for one generation, evaluates it,
    and writes all generation artifacts.
    """

    def __init__(self, task_manifest: TaskManifest):
        self.manifest = task_manifest

    def run_generation(
        self,
        gen_dir: Path,
        target_agent_path: Path,
        dataset_dir: Path,
        working_dir: Path,
        split_name: str = "dev_public",
    ) -> dict[str, Any]:
        """
        Run target_agent.py and return generation result.

        The target agent must accept:
          --dataset_dir <path>
          --working_dir <path>
          --split_name <split>  (optional, defaults to dev_public)

        And produce in working_dir:
          submission.csv
          agent_execution.json
        """
        gen_dir = Path(gen_dir)
        gen_dir.mkdir(parents=True, exist_ok=True)

        # Copy target agent into generation directory for immutability
        agent_in_gen = gen_dir / "target_agent.py"
        if target_agent_path.resolve() != agent_in_gen.resolve():
            agent_in_gen.write_text(Path(target_agent_path).read_text())

        execution_start = time.time()

        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(agent_in_gen),
                    "--dataset_dir", str(dataset_dir),
                    "--working_dir", str(working_dir),
                    "--split_name", split_name,
                ],
                capture_output=True,
                text=True,
                timeout=3600,  # 1 hour max
                cwd=str(gen_dir),
            )

            stdout_log = gen_dir / "stdout.log"
            stderr_log = gen_dir / "stderr.log"
            stdout_log.write_text(result.stdout)
            stderr_log.write_text(result.stderr)

            execution_success = result.returncode == 0
            exit_code = result.returncode

        except subprocess.TimeoutExpired:
            execution_success = False
            exit_code = -1
            (gen_dir / "stdout.log").write_text("TIMEOUT")
            (gen_dir / "stderr.log").write_text("Target agent timed out after 3600s")

        execution_end = time.time()

        # Verify required outputs exist
        submission_path = working_dir / "submission.csv"
        execution_trace_path = working_dir / "agent_execution.json"

        outputs_exist = submission_path.exists() and execution_trace_path.exists()

        # Load execution trace
        execution_trace = {}
        if execution_trace_path.exists():
            execution_trace = json.loads(execution_trace_path.read_text())

        # Write generation summary
        gen_summary = {
            "generation_dir": str(gen_dir),
            "target_agent": str(agent_in_gen),
            "dataset_dir": str(dataset_dir),
            "working_dir": str(working_dir),
            "execution_success": execution_success,
            "exit_code": exit_code,
            "execution_time_seconds": execution_end - execution_start,
            "outputs_exist": outputs_exist,
            "submission_path": str(submission_path) if submission_path.exists() else None,
            "execution_trace_path": str(execution_trace_path) if execution_trace_path.exists() else None,
        }
        (gen_dir / "generation_summary.json").write_text(json.dumps(gen_summary, indent=2))

        return gen_summary

    def evaluate_generation(
        self,
        gen_dir: Path,
        evaluator_name: str,
        working_dir: Path,
    ) -> dict[str, Any]:
        """
        Run a dev evaluator on the generation's submission.
        Evaluator receives --gen-dir and must write results.json in gen_dir.
        """
        gen_dir = Path(gen_dir)
        evaluator_path = self.manifest.get_evaluator_path(evaluator_name)

        if not evaluator_path.exists():
            raise FileNotFoundError(f"Evaluator not found: {evaluator_path}")

        # Ensure evaluator can read the submission
        submission = working_dir / "submission.csv"
        if not submission.exists():
            raise FileNotFoundError(f"Submission not found: {submission}")

        # Run the evaluator
        result = subprocess.run(
            [
                sys.executable,
                str(evaluator_path),
                "--gen-dir", str(gen_dir),
                "--working-dir", str(working_dir),
                "--dataset-dir", str(self.manifest.base_dir),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )

        # Log evaluator output
        (gen_dir / f"evaluator_{evaluator_name}_stdout.log").write_text(result.stdout)
        (gen_dir / f"evaluator_{evaluator_name}_stderr.log").write_text(result.stderr)

        # Load and return results
        results_path = gen_dir / "results.json"
        if not results_path.exists():
            raise RuntimeError(
                f"Evaluator {evaluator_name} did not write results.json. "
                f"stderr: {result.stderr[:500]}"
            )

        results = json.loads(results_path.read_text())
        return results
