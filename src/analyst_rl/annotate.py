"""Transcript annotator.

Takes a cleaned analyst-conversation transcript (one paragraph per analyst
turn) and tags each utterance with a list of "moves" — atomic reasoning acts
the analyst is performing.

Two ways to use it:

  1. `load_annotations(path)` — load a pre-annotated JSON (e.g. the one in
     data/annotated/abnb_2026q1.json) that ships with the repo. This is what
     the demo and tests use so they run without API access.

  2. `annotate_transcript(transcript_path, client)` — call an LLM annotator
     against a fresh transcript. The system prompt is the same one used to
     produce the bundled annotation, so the schema is consistent.

The annotator is the FACTORY that converts unstructured conversation into
task-generation inputs. Every move it produces is a candidate seed for one
or more downstream task instances.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import List, Optional

from .llm import LLMClient


class MoveType(str, Enum):
    CLAIM = "claim"
    COUNTER = "counter"
    HYPOTHESIS = "hypothesis"
    KPI_FLAG = "kpi_flag"
    ANALOGY = "analogy"
    NARRATIVE = "narrative"
    RECOMMENDATION = "recommendation"
    HEDGE = "hedge"
    QUESTION = "question"


@dataclass
class Move:
    turn_idx: int
    speaker: str
    stance: str                       # bull | bear | lean_bull | lean_bear | neutral
    types: List[MoveType]
    targets: List[str] = field(default_factory=list)
    summary: str = ""
    is_flagship: bool = False         # marks the most reward-worthy moves

    @classmethod
    def from_dict(cls, d: dict) -> "Move":
        return cls(
            turn_idx=d["turn_idx"],
            speaker=d["speaker"],
            stance=d.get("stance", "neutral"),
            types=[MoveType(t) for t in d["types"]],
            targets=d.get("targets", []),
            summary=d.get("summary", ""),
            is_flagship=d.get("is_flagship", False),
        )


@dataclass
class AnnotatedTranscript:
    transcript_path: str
    moves: List[Move]

    def flagship_moves(self) -> List[Move]:
        return [m for m in self.moves if m.is_flagship]

    def turns_up_to(self, turn_idx: int) -> List[Move]:
        return [m for m in self.moves if m.turn_idx < turn_idx]


def load_annotations(path: str | Path) -> AnnotatedTranscript:
    data = json.loads(Path(path).read_text())
    return AnnotatedTranscript(
        transcript_path=data["transcript"],
        moves=[Move.from_dict(m) for m in data["moves"]],
    )


# ---------------------------------------------------------------------------
# LLM-based annotation path (used to bootstrap new transcripts)
# ---------------------------------------------------------------------------

ANNOTATOR_SYSTEM = """You annotate sell-side analyst conversations.

For each analyst utterance (paragraph) in the input, output ONE JSON object
on its own line with the following fields:

  turn_idx:    integer (0-indexed paragraph number, in input order)
  speaker:     "Analyst 1" | "Analyst 2"
  stance:      "bull" | "bear" | "lean_bull" | "lean_bear" | "neutral"
  types:       list of one or more of:
               ["claim", "counter", "hypothesis", "kpi_flag", "analogy",
                "narrative", "recommendation", "hedge", "question"]
  targets:     list of lowercase snake_case strings for entities, KPIs, products
  summary:     <= 280 char synthesis of what the analyst is doing in this turn
  is_flagship: true ONLY if this utterance contains a quantitative or
               second-order mechanism that would be hard for a generalist
               model to recover on its own. Use sparingly.

Output the JSON objects in order, separated by newlines. No prose, no fences."""


def annotate_transcript(transcript_path: str | Path, client: LLMClient) -> AnnotatedTranscript:
    text = Path(transcript_path).read_text()
    # The cleaned transcript format is "Analyst N: ...\n\nAnalyst M: ...\n\n".
    raw_turns = [p.strip() for p in text.split("\n\n") if p.strip()]
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(raw_turns))

    resp = client.complete(
        system=ANNOTATOR_SYSTEM,
        user=numbered,
        temperature=0.0,
    )

    moves: List[Move] = []
    for line in resp.text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            moves.append(Move.from_dict(json.loads(line)))
        except (json.JSONDecodeError, KeyError):
            # tolerate the occasional bad line from the annotator
            continue

    return AnnotatedTranscript(transcript_path=str(transcript_path), moves=moves)


def save_annotations(annotated: AnnotatedTranscript, path: str | Path) -> None:
    payload = {
        "transcript": Path(annotated.transcript_path).name,
        "annotator": "llm_v0",
        "moves": [asdict(m) | {"types": [t.value for t in m.types]} for m in annotated.moves],
    }
    # `asdict` already serializes enums when not nested; the override above is defensive.
    Path(path).write_text(json.dumps(payload, indent=2))
