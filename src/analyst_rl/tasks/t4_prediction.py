"""T4 task family: verifiable forward prediction.

T4 prompts force the policy to commit a discrete directional call with a
confidence. We Brier-score the call against the ground-truth fixture. This
is the only family with a hard reward signal (no judge needed for the
verifiable component).

Output protocol:
  The policy must return a single-line JSON object. We parse it with
  `parse_t4_output`. Anything that doesn't parse gets a 0 on the verifiable
  component and a format penalty.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from .base import TaskInstance, TaskType, load_tasks_from_dir


def load_t4_tasks(rubrics_dir: str | Path) -> List[TaskInstance]:
    return load_tasks_from_dir(rubrics_dir, task_type=TaskType.T4_PREDICTION)


# ---------------------------------------------------------------------------
# Output parsing + Brier scoring
# ---------------------------------------------------------------------------


_JSON_LINE_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_t4_output(text: str) -> Optional[Dict]:
    """Pull out the first JSON object in the policy's output.

    Tolerant of: leading prose, trailing prose, fenced code blocks. We do not
    repair malformed JSON — that should hurt the format reward.
    """
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text)
    match = _JSON_LINE_RE.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def brier_score(predicted: List[float], realized: List[float]) -> float:
    """Standard multi-class Brier. Lower is better; we invert to a reward in [0, 1]."""
    assert len(predicted) == len(realized), "shape mismatch"
    sq_err = sum((p - r) ** 2 for p, r in zip(predicted, realized))
    # Max Brier on a one-hot is 2.0 (predicting the opposite class).
    return max(0.0, 1.0 - sq_err / 2.0)


def predicted_distribution(
    chosen: str,
    confidence: float,
    classes: List[str],
) -> List[float]:
    """Convert (categorical choice, scalar confidence) → probability vector.

    Confidence c ∈ [0, 1] maps to: chosen class gets c, remaining mass
    spread uniformly across the other classes. This is the simplest defensible
    mapping and it makes the scoring monotone in confidence in the right
    direction.
    """
    confidence = max(0.0, min(1.0, float(confidence)))
    if chosen not in classes:
        # If the model emitted an out-of-vocabulary call, treat as uniform
        # (worst-case Brier on a one-hot is then 0.5 reward).
        return [1.0 / len(classes)] * len(classes)
    other_mass = (1.0 - confidence) / (len(classes) - 1) if len(classes) > 1 else 0.0
    return [confidence if c == chosen else other_mass for c in classes]


def realized_class_from_spec(verifiable, fixture_root: Path) -> Tuple[List[str], List[float]]:
    """Resolve the realized outcome distribution from the ground-truth fixture.

    Returns (class_labels, one_hot_realized_vector).
    """
    ref_classes = verifiable.reference_class or {}
    classes = list(ref_classes.keys())
    realized = verifiable.realized_distribution

    if realized is None and verifiable.realized_value_ref:
        path_part, _, dotted = verifiable.realized_value_ref.partition("#")
        data = yaml.safe_load((fixture_root / path_part).read_text())
        node = data
        for k in dotted.split("."):
            if not k:
                continue
            node = node[k]
        # Convention: the resolved node has a `realized` key naming the class.
        resolved_name = node if isinstance(node, str) else node.get("realized")
        if resolved_name in classes:
            realized = [1.0 if c == resolved_name else 0.0 for c in classes]
        else:
            # Fall back to the spec's resolved_value field.
            target = verifiable.resolved_value
            realized = [1.0 if c == target else 0.0 for c in classes]

    if realized is None:
        # Final fallback: uniform.
        realized = [1.0 / len(classes)] * len(classes)

    return classes, realized


def score_t4_response(
    task: TaskInstance,
    response_text: str,
    fixture_root: Path,
) -> Tuple[float, float, Dict]:
    """Returns (verifiable_reward, format_reward, parse_debug).

    Convention: we score on the `spread_direction` field if present; the
    Brier classes come from the task's `verifiable.reference_class`.
    """
    parsed = parse_t4_output(response_text)
    if parsed is None:
        return 0.0, 0.0, {"parse_ok": False}

    classes, realized = realized_class_from_spec(task.verifiable, fixture_root)

    # Look for any field whose name matches the verifiable's tracked class.
    # By convention demo tasks use `spread_direction` + `confidence_spread`.
    chosen = (
        parsed.get("spread_direction")
        or parsed.get("direction")
        or parsed.get("call")
    )
    # `or` would coerce a legitimate 0.0 confidence to the 0.5 fallback,
    # so use explicit `is not None` chains.
    confidence = parsed.get("confidence_spread")
    if confidence is None:
        confidence = parsed.get("confidence")
    if confidence is None:
        confidence = 0.5

    # Map the model's chosen category onto the reference class space.
    # The spec is allowed to use a coarse-grained outcome (e.g. "narrow_or_flip"
    # representing {narrow, flip}). We handle that with a small alias map below.
    alias_map = {
        "narrow_or_flip": ["narrow", "flip"],
        "widen": ["widen"],
        "narrow": ["narrow"],
        "flip": ["flip"],
    }
    realized_class = None
    for c, mass in zip(classes, realized):
        if mass == max(realized):
            realized_class = c
            break

    # If the resolved-value spec lumped classes (e.g. "narrow_or_flip"),
    # treat any chosen ∈ the lumped set as a hit.
    if task.verifiable.resolved_value in alias_map:
        target_set = alias_map[task.verifiable.resolved_value]
        if chosen in target_set:
            # Use full credit at the chosen confidence, zero on the unchosen.
            predicted = [confidence if c == chosen else (1.0 - confidence) / max(1, len(classes) - 1)
                         for c in classes]
            realized = [1.0 / len(target_set) if c in target_set else 0.0 for c in classes]
        else:
            predicted = predicted_distribution(chosen, confidence, classes)
    else:
        predicted = predicted_distribution(chosen, confidence, classes)

    verifiable_reward = brier_score(predicted, realized)
    format_reward = 1.0  # parsed cleanly
    return verifiable_reward, format_reward, {
        "parse_ok": True,
        "chosen": chosen,
        "confidence": confidence,
        "classes": classes,
        "predicted": [round(p, 3) for p in predicted],
        "realized": realized,
        "realized_class": realized_class,
    }
