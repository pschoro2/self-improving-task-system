"""
Main Orchestrator

Ties together the full self-improvement loop:
  1. Load task manifest
  2. Initialize LLM client
  3. Meta-agent creates initial target_agent.py (gen_1)
  4. Run target agent on dev_public
  5. Dev evaluator scores it
  6. Feedback agent proposes one bounded change
  7. Experiment judge decides keep/revert/revise
  8. Repeat for N generations or until convergence
  9. Freeze best generation + final evaluation (once)

This is the public entry point for running a self-improving task.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from src.agents.feedback_agent import FeedbackAgent
from src.agents.llm_client import LLMClient
from src.agents.meta_agent import MetaAgent
from src.evaluators.base import DevEvaluator
from src.harness.improvements import ExperimentJudge
from src.orchestrator.freeze import FinalEvaluator
from src.orchestrator.generation import GenerationRunner
from src.orchestrator.run_manager import RunManager
from src.task.manifest import TaskManifest, load_manifest

logger = logging.getLogger(__name__)


class OrchestratorConfig:
    """Configuration for a self-improvement run."""

    def __init__(
        self,
        task_manifest_path: str,
        run_dir: str,
        llm_base_url: str = "http://localhost:8000/v1",
        llm_api_key: str = "EMPTY",
        llm_model: str = "qwen3.6",
        max_generations: int = 5,
        mode: str = "harness_only",
        min_improvement: float = 0.01,
        max_decrease: float = 0.005,
        max_minutes_per_generation: int = 60,
        stop_improving_generations: int = 2,
    ):
        self.task_manifest_path = task_manifest_path
        self.run_dir = run_dir
        self.llm_base_url = llm_base_url
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model
        self.max_generations = max_generations
        self.mode = mode
        self.min_improvement = min_improvement
        self.max_decrease = max_decrease
        self.max_minutes_per_generation = max_minutes_per_generation
        self.stop_improving_generations = stop_improving_generations

        if mode not in ("harness_only", "harness_and_weights"):
            raise ValueError(
                f"Unknown mode: {mode}. MVP only supports harness_only."
            )

    @staticmethod
    def _compute_transfer_gap(dev_score: float, final_score: float) -> float:
        """Compute the transfer gap between dev and final evaluation.

        A positive gap means the model performed better on dev than on final_hidden,
        which is typical when final_hidden is harder or the dev signal is noisy.
        """
        return abs(dev_score - final_score)


class Orchestrator:
    """
    Top-level self-improvement orchestrator.

    Drives the improvement loop end-to-end with full governance.
    """

    def __init__(self, config: OrchestratorConfig):
        self.config = config

        # Load task manifest
        self.manifest = load_manifest(config.task_manifest_path)

        # Initialize run manager
        run_dir = Path(config.run_dir)
        self.run_manager = RunManager(run_dir, self.manifest)

        # Initialize LLM client (log_dir set after run initialization)
        self.llm = LLMClient(
            base_url=config.llm_base_url,
            api_key=config.llm_api_key,
            model=config.llm_model,
            log_dir=None,  # set in run() after run_manager.initialize()
        )

        # Initialize agents
        self.meta_agent = MetaAgent(
            self.llm,
            self.manifest,
            llm_base_url=config.llm_base_url,
            llm_model=config.llm_model,
            llm_api_key=config.llm_api_key,
        )
        self.feedback_agent = FeedbackAgent(
            self.llm,
            self.manifest,
            llm_base_url=config.llm_base_url,
            llm_model=config.llm_model,
            llm_api_key=config.llm_api_key,
        )

        # Initialize evaluators
        self.dev_evaluator = DevEvaluator(self.manifest)
        self.final_evaluator = FinalEvaluator(self.manifest)
        self.generation_runner = GenerationRunner(self.manifest)

        # Initialize experiment judge
        self.judge = ExperimentJudge(
            primary_metric=self.manifest.primary_metric,
            min_improvement=config.min_improvement,
            max_decrease=config.max_decrease,
        )

        # State tracking
        self.best_gen_dir: Optional[Path] = None
        self.best_score: float = -1.0
        self.generation_history: list[dict] = []
        self.no_improvement_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """
        Run the full self-improvement loop.

        Returns a final summary dict with run_id, best generation, scores,
        and final evaluation result.
        """
        config = self.config

        # Initialize run directory FIRST (before anything else creates subdirs)
        logger.info(f"Initializing run: {config.run_dir}")
        self.run_manager.initialize(mode=config.mode)

        # Re-initialize LLM client log dir to point inside the initialized run
        self.llm.log_dir = self.run_manager.run_dir / "llm_logs"
        self.llm.log_dir.mkdir(parents=True, exist_ok=True)
        self.llm._log_file = self.llm.log_dir / "llm_calls.jsonl"

        # Healthcheck the LLM
        if not self.llm.healthcheck():
            raise RuntimeError(
                f"LLM not reachable at {self.config.llm_base_url}. "
                f"Start vLLM/Qwen server first."
            )
        logger.info(f"LLM OK: {self.config.llm_model} @ {self.config.llm_base_url}")

        # Main improvement loop
        for gen_num in range(1, config.max_generations + 1):
            logger.info(f"=== Generation {gen_num} ===")
            gen_start = time.time()

            try:
                outcome = self._run_single_generation(gen_num)
            except Exception as e:
                logger.error(f"Generation {gen_num} failed: {e}")
                outcome = {
                    "generation": gen_num,
                    "status": "failed",
                    "error": str(e),
                    "decision": "revert",
                }

            self.generation_history.append(outcome)
            self.run_manager.record_generation(
                gen_num,
                decision=outcome.get("decision", "error"),
                evidence={
                    "score": outcome.get("dev_score"),
                    "elapsed_seconds": time.time() - gen_start,
                    "status": outcome.get("status", "unknown"),
                },
            )

            # Stop condition: if no improvement for N generations
            if outcome.get("decision") == "keep":
                self.no_improvement_count = 0
            else:
                self.no_improvement_count += 1

            if self.no_improvement_count >= config.stop_improving_generations:
                logger.info(
                    f"No improvement for {self.no_improvement_count} generations. Stopping."
                )
                break

            # Time check
            elapsed_minutes = (time.time() - gen_start) / 60.0
            if elapsed_minutes > config.max_minutes_per_generation:
                logger.warning(
                    f"Generation {gen_num} exceeded time budget."
                )

        # Freeze and run final evaluation
        logger.info("=== Freezing and running final evaluation ===")
        return self._finalize()

    def _run_single_generation(self, gen_num: int) -> dict[str, Any]:
        """Run one generation of the improvement loop."""
        gen_dir = self.run_manager.next_generation_dir()
        working_dir = gen_dir / "working"
        working_dir.mkdir(parents=True, exist_ok=True)

        dataset_dir = Path(self.manifest.base_dir)

        # --- Step 1: Get target agent ---
        if gen_num == 1:
            # Meta-agent creates initial agent
            sample_data = self._load_sample_data()
            agent_path = self.meta_agent.create_initial_agent(
                working_dir=working_dir,
                sample_data=sample_data,
            )
        else:
            # Feedback agent proposes improvement
            prev_gen = self.generation_history[-1]
            prev_gen_dir = self._prev_gen_dir()

            if not prev_gen_dir or not prev_gen_dir.exists():
                raise RuntimeError("No previous generation directory for feedback")

            prev_agent_code = (prev_gen_dir / "target_agent.py").read_text()
            prev_trace = self._load_execution_trace(prev_gen_dir)
            prev_dev_results = self._load_dev_results(prev_gen_dir)

            decision = self.feedback_agent.propose_improvement(
                current_agent_code=prev_agent_code,
                execution_trace=prev_trace,
                dev_results=prev_dev_results,
                previous_generations=self.generation_history[:-1],
                gen_dir=gen_dir,
            )

            agent_path = gen_dir / "target_agent.py"
            agent_path.write_text(decision["code"])

        # --- Step 1b: Pre-flight check (weakness W1/W2 fix) ---
        # Reject immediately if agent has syntax errors or forbidden imports.
        # This prevents wasting time executing agents that will crash on import.
        pre_flight = self.generation_runner.pre_flight_check(agent_path)
        if not pre_flight["ok"]:
            logger.warning(
                f"Gen {gen_num}: pre-flight failed ({pre_flight['error']}): "
                f"{pre_flight['message']}"
            )
            # Write a diagnostic for the experiment judge / feedback agent.
            (gen_dir / "pre_flight_error.json").write_text(
                json.dumps({
                    "generation": gen_num,
                    "error": pre_flight["error"],
                    "message": pre_flight["message"],
                }, indent=2)
            )
            return {
                "generation": gen_num,
                "status": "pre_flight_failed",
                "error": pre_flight["error"],
                "message": pre_flight["message"],
                "decision": "revert",
                "gen_dir": str(gen_dir),
            }

        # --- Step 2: Run the target agent on dev_public ---
        gen_summary = self.generation_runner.run_generation(
            gen_dir=gen_dir,
            target_agent_path=agent_path,
            dataset_dir=dataset_dir,
            working_dir=working_dir,
        )

        # --- Step 3: Evaluate with dev evaluator ---
        if not gen_summary.get("execution_success") or not gen_summary.get("outputs_exist"):
            logger.warning(f"Gen {gen_num}: agent failed or produced no outputs")
            return {
                "generation": gen_num,
                "status": "agent_failed",
                "decision": "revert",
                "gen_dir": str(gen_dir),
            }

        try:
            dev_results = self.generation_runner.evaluate_generation(
                gen_dir=gen_dir,
                evaluator_name="dev_evaluate",
                working_dir=working_dir,
            )
        except Exception as e:
            logger.error(f"Gen {gen_num}: evaluation failed: {e}")
            return {
                "generation": gen_num,
                "status": "evaluation_failed",
                "error": str(e),
                "decision": "revert",
                "gen_dir": str(gen_dir),
            }

        dev_score = dev_results.get("score", 0.0)
        logger.info(
            f"Gen {gen_num}: dev {self.manifest.primary_metric} = {dev_score:.4f}"
        )

        # --- Step 4: Experiment judge decides keep/revert/revise ---
        decision = self.judge.judge(
            candidate_results=dev_results,
            previous_results=self._previous_best_results(),
            proposed_change=(
                self.generation_history[-1].get("proposed_change", "")
                if gen_num > 1
                else "initial_agent"
            ),
        )
        self.judge.write_decision(gen_dir, decision)

        # Track best
        if decision["decision"] == "keep" and dev_score > self.best_score:
            self.best_score = dev_score
            self.best_gen_dir = gen_dir

        # Freeze the generation directory (immutable)
        self.run_manager.freeze_generation(gen_dir)

        return {
            "generation": gen_num,
            "status": "completed",
            "dev_score": dev_score,
            "decision": decision["decision"],
            "reason": decision.get("reason", ""),
            "proposed_change": decision.get("proposed_change", ""),
            "gen_dir": str(gen_dir),
        }

    def _finalize(self) -> dict[str, Any]:
        """Freeze the run and execute final evaluation once."""
        if self.best_gen_dir is None:
            raise RuntimeError("No successful generation to freeze")

        # Freeze the run (blocks further changes)
        self.run_manager.freeze_run()

        # Record final dev score in audit + transfer gap (weakness W3 fix)
        transfer_gap = None
        final_score_for_gap = final_result.get("final_score")
        if self.best_score >= 0 and final_score_for_gap is not None:
            transfer_gap = self.config._compute_transfer_gap(
                self.best_score, final_score_for_gap
            )

        self.run_manager.update_run_manifest({
            "development_score": {
                "metric": self.manifest.primary_metric,
                "value": self.best_score,
            },
            "transfer_gap": {
                "metric": self.manifest.primary_metric,
                "dev_value": self.best_score,
                "final_value": final_score_for_gap,
                "absolute_gap": transfer_gap,
                "interpretation": (
                    "positive" if final_score_for_gap is not None and final_score_for_gap < self.best_score
                    else "neutral"
                ),
            } if transfer_gap is not None else None,
        })

        # Run final evaluation ONCE
        final_result = self.final_evaluator.freeze_and_evaluate(
            run_dir=self.run_manager.run_dir,
            best_gen_dir=self.best_gen_dir,
        )

        # Build reproduction bundle
        self._write_reproduction_bundle()

        return {
            "run_id": self.run_manager.run_dir.name,
            "task_id": self.manifest.task_id,
            "mode": self.config.mode,
            "generations_run": len(self.generation_history),
            "best_generation": self.best_gen_dir.name if self.best_gen_dir else None,
            "best_dev_score": self.best_score,
            "final_score": final_result.get("final_score"),
            "final_results": final_result.get("final_results"),
            "generation_history": self.generation_history,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_sample_data(self) -> dict:
        """Load first few examples from train_public for the meta-agent."""
        if "train_public" not in self.manifest.splits:
            return {"examples": []}
        train_path = self.manifest.get_split_path("train_public")
        if not train_path.exists():
            return {"examples": []}

        # Read first few rows as examples
        import csv
        examples = []
        with open(train_path, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= 5:
                    break
                examples.append(dict(row))
        return {"examples": examples}

    def _prev_gen_dir(self) -> Optional[Path]:
        """Return the directory of the most recent generation that has a target_agent.py."""
        run_dir = self.run_manager.run_dir
        candidates = []
        for p in run_dir.iterdir():
            if p.is_dir() and p.name.startswith("gen_"):
                try:
                    n = int(p.name.split("_")[1])
                    candidates.append((n, p))
                except (ValueError, IndexError):
                    pass
        candidates.sort(reverse=True)
        for _, p in candidates:
            if (p / "target_agent.py").exists():
                return p
        return None

    def _load_execution_trace(self, gen_dir: Path) -> dict:
        """Load agent execution trace from a generation directory."""
        trace_path = gen_dir / "working" / "agent_execution.json"
        if trace_path.exists():
            return json.loads(trace_path.read_text())
        return {}

    def _load_dev_results(self, gen_dir: Path) -> dict:
        """Load dev evaluator results from a generation directory."""
        results_path = gen_dir / "results.json"
        if results_path.exists():
            return json.loads(results_path.read_text())
        return {}

    def _previous_best_results(self) -> Optional[dict]:
        """Return dev results from the best previous generation."""
        if not self.best_gen_dir:
            return None
        path = self.best_gen_dir / "results.json"
        if path.exists():
            return json.loads(path.read_text())
        return None

    def _write_reproduction_bundle(self) -> None:
        """Write a reproduction bundle directory at runs/<run>/reproduction/."""
        bundle_dir = self.run_manager.run_dir / "reproduction_bundle"
        bundle_dir.mkdir(exist_ok=True)

        # Copy task manifest
        src = self.run_manager.run_dir / "manifest.json"
        if src.exists():
            (bundle_dir / "task_manifest.json").write_text(src.read_text())

        # Copy run manifest
        src = self.run_manager.run_dir / "run_manifest.json"
        if src.exists():
            (bundle_dir / "run_manifest.json").write_text(src.read_text())

        # Copy frozen target agent
        if self.best_gen_dir:
            agent_src = self.best_gen_dir / "target_agent.py"
            if agent_src.exists():
                (bundle_dir / "best_target_agent.py").write_text(agent_src.read_text())
            results_src = self.best_gen_dir / "results.json"
            if results_src.exists():
                (bundle_dir / "best_dev_results.json").write_text(results_src.read_text())

        # Copy generation summaries
        gen_summary = {
            "generations": self.generation_history,
            "best_generation": self.best_gen_dir.name if self.best_gen_dir else None,
            "best_dev_score": self.best_score,
            "mode": self.config.mode,
        }
        (bundle_dir / "generations_summary.json").write_text(
            json.dumps(gen_summary, indent=2)
        )

        # Reproduction instructions
        readme = """# Reproduction Bundle

This directory contains everything needed to reproduce the self-improving run.

## Files
- task_manifest.json: the task definition with splits and evaluators
- run_manifest.json: the audit manifest with all evaluation call counts
- best_target_agent.py: the frozen best-generation target agent
- best_dev_results.json: dev split evaluation results
- generations_summary.json: per-generation decisions and evidence

## Reproduction Steps
1. Start Qwen 3.6 via vLLM at http://localhost:8000/v1
2. Run: sits run --manifest <task_manifest.yaml> --run-dir <new_run_dir>
3. After completion, final_results.json should match this bundle's results.
"""
        (bundle_dir / "README.md").write_text(readme)
