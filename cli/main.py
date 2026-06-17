"""
CLI Interface

Provides the `sits` command for running self-improving task loops.

Usage:
  sits run --manifest task_manifest.yaml --run-dir runs/run_001
  sits healthcheck --base-url http://localhost:8000/v1
  sits validate --manifest task_manifest.yaml
"""

from __future__ import annotations

import logging
import sys

import click

from src.agents.llm_client import LLMClient
from src.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from src.task.manifest import load_manifest


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


@click.group()
def cli():
    """Self-Improving Task System (sits) — bounded self-improving AI task runner."""
    pass


@cli.command()
@click.option("--manifest", required=True, help="Path to task manifest YAML")
@click.option("--run-dir", required=True, help="Path for the run directory (must not exist)")
@click.option("--llm-base-url", default="http://localhost:8000/v1", help="LLM API base URL")
@click.option("--llm-api-key", default="EMPTY", help="LLM API key")
@click.option("--llm-model", default="qwen3.6", help="LLM model name")
@click.option("--max-generations", default=5, type=int, help="Maximum generations")
@click.option("--mode", default="harness_only", type=click.Choice(["harness_only", "harness_and_weights"]))
@click.option("--min-improvement", default=0.01, type=float, help="Min improvement to keep")
@click.option("--max-decrease", default=0.005, type=float, help="Max decrease before revert")
@click.option("--stop-after", default=2, type=int, help="Stop after N generations without improvement")
def run(
    manifest: str,
    run_dir: str,
    llm_base_url: str,
    llm_api_key: str,
    llm_model: str,
    max_generations: int,
    mode: str,
    min_improvement: float,
    max_decrease: float,
    stop_after: int,
):
    """Run a self-improving task loop."""
    from pathlib import Path

    config = OrchestratorConfig(
        task_manifest_path=manifest,
        run_dir=run_dir,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        max_generations=max_generations,
        mode=mode,
        min_improvement=min_improvement,
        max_decrease=max_decrease,
        max_minutes_per_generation=60,
        stop_improving_generations=stop_after,
    )

    click.echo(f"Starting self-improving run: {run_dir}")
    click.echo(f"Task: {manifest}")
    click.echo(f"LLM: {llm_model} @ {llm_base_url}")
    click.echo(f"Mode: {mode}")
    click.echo(f"Max generations: {max_generations}")
    click.echo()

    orchestrator = Orchestrator(config)
    result = orchestrator.run()

    click.echo()
    click.echo("=" * 60)
    click.echo("RUN COMPLETE")
    click.echo("=" * 60)
    click.echo(f"Run ID: {result['run_id']}")
    click.echo(f"Task: {result['task_id']}")
    click.echo(f"Mode: {result['mode']}")
    click.echo(f"Generations run: {result['generations_run']}")
    click.echo(f"Best generation: {result['best_generation']}")
    click.echo(f"Best dev score: {result['best_dev_score']:.4f}")
    click.echo(f"Final score: {result.get('final_score', 'N/A')}")
    click.echo()
    click.echo(f"Reproduction bundle: {run_dir}/reproduction_bundle")


@cli.command()
@click.option("--manifest", required=True, help="Path to task manifest YAML")
def validate(manifest: str):
    """Validate a task manifest without running anything."""
    try:
        m = load_manifest(manifest)
        click.echo(f"✓ Manifest valid: {m.task_id}")
        click.echo(f"  Type: {m.task_type.value}")
        click.echo(f"  Splits: {list(m.splits.keys())}")
        click.echo(f"  Evaluators: {list(m.evaluators.keys())}")
        click.echo(f"  Primary metric: {m.primary_metric}")
    except Exception as e:
        click.echo(f"✗ Manifest invalid: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--base-url", default="http://localhost:8000/v1")
@click.option("--api-key", default="EMPTY")
@click.option("--model", default="qwen3.6")
def healthcheck(base_url: str, api_key: str, model: str):
    """Check LLM endpoint is responsive."""
    client = LLMClient(base_url=base_url, api_key=api_key, model=model)
    if client.healthcheck():
        click.echo(f"✓ LLM OK: {model} @ {base_url}")
    else:
        click.echo(f"✗ LLM unreachable: {base_url}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
