"""
Task Manifest Schema

Defines the canonical task manifest with four splits, evaluator roles,
access permissions, and governance rules. This is the single source of
truth for what a self-improving run is allowed to do.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SplitName(str, Enum):
    """Canonical split names."""
    TRAIN_PUBLIC = "train_public"
    DEV_PUBLIC = "dev_public"
    FEEDBACK_HIDDEN = "feedback_hidden"
    FINAL_HIDDEN = "final_hidden"


class EvaluatorRole(str, Enum):
    """Evaluator roles with distinct access permissions."""
    REWARD = "reward"
    DEV_EVALUATE = "dev_evaluate"
    FINAL_EVALUATE = "final_evaluate"


class TaskType(str, Enum):
    """Supported task types for the MVP."""
    CLASSIFICATION = "classification"
    EXACT_MATCH = "exact_match"
    MULTICHOICE = "multichoice"


# ---------------------------------------------------------------------------
# Split Configuration
# ---------------------------------------------------------------------------

class SplitConfig(BaseModel):
    """Configuration for a single data split."""
    path: str
    labels_visible: bool = False
    usable_for_training: bool = False
    usable_for_model_selection: bool = False
    usable_for_limited_feedback: bool = False
    usable_for_final_evaluation_only: bool = False

    @model_validator(mode="after")
    def validate_split_constraints(self) -> "SplitConfig":
        """Enforce split governance rules from vision.md."""
        # Only train_public can be used for training
        if self.usable_for_training and self.labels_visible is False:
            raise ValueError(
                "Splits usable for training must have labels_visible=true"
            )
        # final_hidden must never be usable for training
        if self.usable_for_final_evaluation_only and self.usable_for_training:
            raise ValueError(
                "final_hidden cannot be usable_for_training"
            )
        return self


# ---------------------------------------------------------------------------
# Evaluator Configuration
# ---------------------------------------------------------------------------

class EvaluatorConfig(BaseModel):
    """Configuration for a single evaluator."""
    path: str
    allowed_splits: list[SplitName]
    description: str = ""
    max_calls: Optional[int] = None

    @model_validator(mode="after")
    def validate_evaluator_constraints(self) -> "EvaluatorConfig":
        """Enforce evaluator–split access rules."""
        role = self._infer_role()

        # reward: only train_public and dev_public
        if role == EvaluatorRole.REWARD:
            forbidden = {SplitName.FEEDBACK_HIDDEN, SplitName.FINAL_HIDDEN}
            bad = set(self.allowed_splits) & forbidden
            if bad:
                raise ValueError(
                    f"Reward evaluator cannot access splits: {bad}"
                )

        # dev_evaluate: train_public, dev_public, feedback_hidden
        if role == EvaluatorRole.DEV_EVALUATE:
            if SplitName.FINAL_HIDDEN in self.allowed_splits:
                raise ValueError(
                    "dev_evaluate cannot access final_hidden"
                )

        # final_evaluate: only final_hidden
        if role == EvaluatorRole.FINAL_EVALUATE:
            allowed = {SplitName.FINAL_HIDDEN}
            bad = set(self.allowed_splits) - allowed
            if bad and set(self.allowed_splits) != allowed:
                raise ValueError(
                    f"final_evaluate should only access final_hidden, got: {self.allowed_splits}"
                )

        return self

    def _infer_role(self) -> Optional[EvaluatorRole]:
        """Try to infer role from path or name."""
        path_lc = self.path.lower()
        if "final_evaluate" in path_lc:
            return EvaluatorRole.FINAL_EVALUATE
        if "reward" in path_lc:
            return EvaluatorRole.REWARD
        if "dev_evaluate" in path_lc:
            return EvaluatorRole.DEV_EVALUATE
        return None


# ---------------------------------------------------------------------------
# Governance Configuration
# ---------------------------------------------------------------------------

class GovernanceConfig(BaseModel):
    """Global governance controls for the task."""
    allow_network: bool = False
    allow_external_data: bool = False
    max_generations: int = 10
    max_training_hours: float = 24.0
    max_evaluator_calls: dict[str, int] = Field(default_factory=dict)
    sandbox_enabled: bool = True
    log_all_rollouts: bool = True
    forbid_freeform_training_code: bool = True


# ---------------------------------------------------------------------------
# Task Manifest
# ---------------------------------------------------------------------------

class TaskManifest(BaseModel):
    """
    Top-level task manifest. The single source of truth for what a
    self-improving run can access and do.
    """
    schema_version: str = "1.0"
    task_id: str
    task_type: TaskType
    objective: str

    splits: dict[str, SplitConfig]
    evaluators: dict[str, EvaluatorConfig]
    governance: GovernanceConfig = Field(default_factory=GovernanceConfig)

    # Output spec
    output_format: str = "csv"
    submission_schema: dict[str, str] = Field(default_factory=dict)
    primary_metric: str = "accuracy"

    # Optional metadata
    description: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    base_dir: str = ""  # resolved at load time

    @model_validator(mode="after")
    def validate_manifest(self) -> "TaskManifest":
        """Enforce global manifest invariants."""
        # Must have all four canonical splits
        required = {"train_public", "dev_public", "feedback_hidden", "final_hidden"}
        missing = required - set(self.splits.keys())
        if missing:
            raise ValueError(f"Task manifest missing required splits: {missing}")

        # Must have at least a reward and dev evaluator
        evaluator_roles = {self._resolve_role(name) for name in self.evaluators}
        if EvaluatorRole.FINAL_EVALUATE not in evaluator_roles:
            raise ValueError("Task manifest must include a final_evaluate evaluator")

        # train_public must be usable_for_training
        train = self.splits["train_public"]
        if not train.usable_for_training:
            raise ValueError("train_public must have usable_for_training=true")

        # final_hidden must NOT be usable_for_training
        final = self.splits["final_hidden"]
        if final.usable_for_training:
            raise ValueError("final_hidden MUST NOT be usable_for_training")

        return self

    def _resolve_role(self, name: str) -> Optional[EvaluatorRole]:
        """Resolve evaluator role from its name in the manifest."""
        lc = name.lower()
        if "final" in lc:
            return EvaluatorRole.FINAL_EVALUATE
        if "reward" in lc:
            return EvaluatorRole.REWARD
        if "dev" in lc:
            return EvaluatorRole.DEV_EVALUATE
        return None

    def get_split_path(self, split_name: str) -> Path:
        """Return absolute path for a split's data file."""
        if split_name not in self.splits:
            raise KeyError(f"Unknown split: {split_name}")
        rel = self.splits[split_name].path
        base = Path(self.base_dir) if self.base_dir else Path.cwd()
        return base / rel

    def get_evaluator_path(self, evaluator_name: str) -> Path:
        """Return absolute path for an evaluator script."""
        if evaluator_name not in self.evaluators:
            raise KeyError(f"Unknown evaluator: {evaluator_name}")
        rel = self.evaluators[evaluator_name].path
        base = Path(self.base_dir) if self.base_dir else Path.cwd()
        return base / rel

    def splits_allowed_for_role(self, role: EvaluatorRole) -> list[SplitName]:
        """Return all splits allowed for a given evaluator role in this task."""
        allowed = []
        for ev in self.evaluators.values():
            if self._resolve_role(list(self.evaluators.keys())[
                list(self.evaluators.values()).index(ev)
            ]) == role:
                allowed.extend(ev.allowed_splits)
        return list(set(allowed))


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_manifest(path: str | Path) -> TaskManifest:
    """
    Load and validate a task manifest from a YAML file.

    The base_dir is set to the directory containing the manifest,
    so all relative paths in the manifest resolve correctly.
    """
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Manifest must be a YAML mapping, got {type(raw).__name__}")

    # Set base_dir so relative paths resolve from manifest's directory
    if "base_dir" not in raw or not raw["base_dir"]:
        raw["base_dir"] = str(path.parent)

    return TaskManifest(**raw)


def validate_manifest_dict(raw: dict[str, Any]) -> TaskManifest:
    """Validate a raw manifest dict without writing it to disk."""
    return TaskManifest(**raw)
