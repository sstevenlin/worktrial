"""Task / Rubric data model.

Tasks are declared as YAML files in `rubrics/`. Each YAML deserializes to a
`TaskInstance` carrying the prompt the policy sees, the optional gold
response, the rubric used by the judge, and an optional verifiable spec
resolved against the ground-truth fixture file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class TaskType(str, Enum):
    T1_NEXT_QUESTION = "t1_next_question"
    T2_MECHANISM = "t2_mechanism"
    T3_STEELMAN = "t3_steelman"
    T4_PREDICTION = "t4_prediction"
    T5_ANALOGY = "t5_analogy"
    T6_CALIBRATION = "t6_calibration"
    T7_PLAYBOOK = "t7_playbook"
    T8_KPI = "t8_kpi"


@dataclass
class RubricItem:
    id: str
    desc: str
    weight: float = 1.0


@dataclass
class NegativeSignal:
    id: str
    desc: str
    penalty: float = 1.0


@dataclass
class VerifiableSpec:
    """How to resolve the verifiable component of the reward.

    Two flavors:
      - "mechanism" tasks (T2-style): we check whether the realized outcome
        named by `expected_direction` actually occurred. Used as a binary
        bonus on top of the rubric.
      - "prediction" tasks (T4-style): we Brier-score the policy's chosen
        category against `realized_distribution`.
    """

    kpi_to_track: Optional[str] = None
    compared_to: Optional[str] = None
    expected_direction: Optional[str] = None
    realized_value_ref: Optional[str] = None
    resolve_field: Optional[str] = None
    resolved_value: Optional[str] = None
    scoring: Optional[str] = None                  # "binary" | "brier"
    reference_class: Optional[Dict[str, List[float]]] = None
    realized_distribution: Optional[List[float]] = None


@dataclass
class TaskInstance:
    task_id: str
    task_type: TaskType
    prompt: str
    context_cutoff: Optional[str] = None
    gold_response: Optional[str] = None
    rubric: List[RubricItem] = field(default_factory=list)
    negative_signals: List[NegativeSignal] = field(default_factory=list)
    verifiable: Optional[VerifiableSpec] = None
    seed_transcript: Optional[str] = None
    seed_turn: Optional[int] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def full_prompt(self) -> str:
        """The text the policy sees: context + question."""
        parts = []
        if self.context_cutoff:
            parts.append("CONTEXT:\n" + self.context_cutoff.strip())
        parts.append("TASK:\n" + self.prompt.strip())
        return "\n\n".join(parts)


@dataclass
class RewardComponents:
    """Decomposed reward for logging + ablation."""

    verifiable: float = 0.0
    rubric: float = 0.0
    preference: float = 0.0
    format: float = 0.0
    overconfidence_penalty: float = 0.0

    # Per-item rubric breakdown for debugging.
    rubric_hits: Dict[str, bool] = field(default_factory=dict)
    negative_triggers: Dict[str, bool] = field(default_factory=dict)

    def weighted(
        self,
        alpha: float = 0.4,
        beta: float = 0.4,
        gamma: float = 0.1,
        delta: float = 0.1,
        lam: float = 0.05,
    ) -> float:
        return (
            alpha * self.verifiable
            + beta * self.rubric
            + gamma * self.preference
            + delta * self.format
            - lam * self.overconfidence_penalty
        )

    def to_table_row(self, **weights: float) -> Dict[str, Any]:
        """Debug-friendly dict. Pass the per-task weights so the `weighted`
        column reflects what the policy actually optimizes against — relying
        on this class's dataclass defaults would silently disagree with
        `rewards.DEFAULT_WEIGHTS` for every non-T2 task.
        """
        return {
            "verifiable": round(self.verifiable, 3),
            "rubric": round(self.rubric, 3),
            "preference": round(self.preference, 3),
            "format": round(self.format, 3),
            "overconf_pen": round(self.overconfidence_penalty, 3),
            "weighted": round(self.weighted(**weights), 3),
        }


# ---------------------------------------------------------------------------
# YAML loaders
# ---------------------------------------------------------------------------


def load_task(path: str | Path) -> TaskInstance:
    data = yaml.safe_load(Path(path).read_text())
    return TaskInstance(
        task_id=data["task_id"],
        task_type=TaskType(data["task_type"]),
        prompt=data["prompt"],
        context_cutoff=data.get("context_cutoff"),
        gold_response=data.get("gold_response"),
        rubric=[RubricItem(**r) for r in data.get("rubric", []) or []],
        negative_signals=[NegativeSignal(**n) for n in data.get("negative_signals", []) or []],
        verifiable=VerifiableSpec(**data["verifiable"]) if data.get("verifiable") else None,
        seed_transcript=data.get("seed_transcript"),
        seed_turn=data.get("seed_turn"),
        description=data.get("description"),
        metadata={k: v for k, v in data.items() if k.startswith("meta_")},
    )


def load_tasks_from_dir(rubrics_dir: str | Path, task_type: Optional[TaskType] = None) -> List[TaskInstance]:
    rubrics_dir = Path(rubrics_dir)
    tasks: List[TaskInstance] = []
    for path in sorted(rubrics_dir.glob("*.yaml")):
        task = load_task(path)
        if task_type is None or task.task_type == task_type:
            tasks.append(task)
    return tasks
