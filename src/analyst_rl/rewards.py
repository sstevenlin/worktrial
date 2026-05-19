"""Reward composition — the actual function the policy is optimized against.

R = α·verifiable + β·rubric + γ·preference + δ·format − λ·overconfidence_penalty

Default weights are tuned so that:
  - For T4 (verifiable) tasks, the verifiable term dominates.
  - For T2 (mechanism) tasks, rubric dominates, with verifiable as a bonus
    when the mechanism makes a falsifiable prediction.
  - Format reward is a small ceiling — enough to discourage malformed
    outputs but not so large the model games it.
  - Overconfidence penalty is gated: only fires on questions tagged as
    empirically noisy (currently driven by absence of a `verifiable` block
    AND short, definitive-language responses).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .judge import JudgeResult, judge_response
from .llm import LLMClient
from .tasks.base import RewardComponents, TaskInstance, TaskType
from .tasks.t4_prediction import score_t4_response


# T4 has a hard verifiable signal, so judge-side negatives (e.g. "rationale
# is fabricated") should bite the policy less than they would on a pure-rubric
# task — otherwise a confidently-correct prediction with sloppy prose gets
# disproportionately punished. This scales judge negatives down on T4.
_T4_NEGATIVE_SCALE = 0.5


# Per-task-type default weights. Tuned for the MVP demo, not exhaustive.
DEFAULT_WEIGHTS = {
    TaskType.T2_MECHANISM: dict(alpha=0.25, beta=0.55, gamma=0.10, delta=0.05, lam=0.05),
    TaskType.T3_STEELMAN: dict(alpha=0.00, beta=0.70, gamma=0.15, delta=0.10, lam=0.05),
    TaskType.T4_PREDICTION: dict(alpha=0.65, beta=0.20, gamma=0.00, delta=0.10, lam=0.05),
    TaskType.T5_ANALOGY: dict(alpha=0.00, beta=0.65, gamma=0.20, delta=0.10, lam=0.05),
    TaskType.T7_PLAYBOOK: dict(alpha=0.00, beta=0.70, gamma=0.10, delta=0.15, lam=0.05),
}

_DEFINITIVE_PATTERNS = [
    r"\bobviously\b", r"\bclearly\b", r"\bcertainly\b", r"\bdefinitely\b",
    r"\bwill (definitely|certainly|absolutely)\b",
]
_HEDGE_PATTERNS = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\blikely\b", r"\bsuggest\b",
    r"\bestimate\b", r"\bappears\b", r"\bif\b.*\bthen\b", r"\bhedge\b",
]


def _overconfidence_signal(task: TaskInstance, response: str) -> float:
    """Return overconfidence_penalty contribution in [0, 1].

    Heuristic: penalty fires if the task is judge-only (no `verifiable`)
    AND the response uses definitive language AND lacks hedging.
    """
    if task.verifiable is not None:
        return 0.0
    lower = response.lower()
    definitive_hits = sum(1 for p in _DEFINITIVE_PATTERNS if re.search(p, lower))
    hedge_hits = sum(1 for p in _HEDGE_PATTERNS if re.search(p, lower))
    if definitive_hits == 0:
        return 0.0
    raw = definitive_hits / (definitive_hits + hedge_hits + 1)
    return min(1.0, raw)


def _format_reward(task: TaskInstance, response: str) -> float:
    """Small reward for structural cleanliness. Binary-ish."""
    text = response.strip()
    if not text:
        return 0.0
    if task.task_type == TaskType.T4_PREDICTION:
        # Format scored inside score_t4_response.
        return 0.0
    # For T2: reward if response has at least 2 paragraphs (claim + support)
    # and uses some structure. Cheap heuristic.
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    return 1.0 if len(paragraphs) >= 2 else 0.5


def _preference_reward(task: TaskInstance, response: str) -> float:
    """Placeholder. Real impl runs pairwise vs. gold via a preference model
    or per-rollout via GRPO peers. Mock returns a tiny constant if gold is
    present and the response is the right ballpark length.
    """
    if not task.gold_response:
        return 0.0
    gold_len = len(task.gold_response.split())
    resp_len = len(response.split())
    if gold_len == 0:
        return 0.0
    ratio = min(resp_len, gold_len) / max(resp_len, gold_len)
    return max(0.0, ratio - 0.3)  # 0 below 30% length parity, scales up


def score_response(
    task: TaskInstance,
    response: str,
    client: LLMClient,
    fixture_root: Optional[Path] = None,
) -> RewardComponents:
    """Compute decomposed reward for a single (task, response) pair."""
    components = RewardComponents()

    if task.task_type == TaskType.T4_PREDICTION:
        assert fixture_root is not None, "T4 scoring needs the ground-truth fixture root"
        verifiable, fmt, _debug = score_t4_response(task, response, fixture_root)
        components.verifiable = verifiable
        components.format = fmt
        # T4 still has a small rubric for rationale_brief — judge it.
        if task.rubric:
            judge_result = judge_response(task, response, client)
            components.rubric = judge_result.rubric_score(task.rubric)
            components.rubric_hits = judge_result.rubric_hits
            components.negative_triggers = judge_result.negative_triggers
            penalty = judge_result.negative_penalty(task.negative_signals)
            components.overconfidence_penalty += penalty * _T4_NEGATIVE_SCALE
        return components

    # T2 (and any other rubric-driven task type)
    judge_result = judge_response(task, response, client)
    components.rubric = judge_result.rubric_score(task.rubric)
    components.rubric_hits = judge_result.rubric_hits
    components.negative_triggers = judge_result.negative_triggers
    components.overconfidence_penalty = (
        _overconfidence_signal(task, response)
        + judge_result.negative_penalty(task.negative_signals)
    )
    components.format = _format_reward(task, response)
    components.preference = _preference_reward(task, response)

    # If the task has a verifiable bonus (rare for T2 but supported), we
    # would resolve it here. For the demo the cancellation T2 ships with a
    # verifiable spec; we use it as a soft bonus computed by checking
    # whether the response named the right direction.
    if task.verifiable is not None and task.verifiable.expected_direction:
        keyword = task.verifiable.expected_direction.lower()
        if keyword in response.lower():
            components.verifiable = 1.0
        elif "deceleration" in keyword and "decelerat" in response.lower():
            components.verifiable = 1.0

    return components


def reward(
    task: TaskInstance,
    response: str,
    client: LLMClient,
    fixture_root: Optional[Path] = None,
) -> float:
    """Single scalar reward — what the RL loop actually consumes."""
    components = score_response(task, response, client, fixture_root)
    weights = DEFAULT_WEIGHTS.get(task.task_type, {})
    return components.weighted(**weights)
