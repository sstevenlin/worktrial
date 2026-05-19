"""Validate the LLM judge against the offline keyword judge.

Runs all canned strong/weak responses (from demo.py) through BOTH judges,
computes:

  - Per-(task, response) ranking agreement (does strong > weak under each?)
  - Per-rubric-item hit agreement (Cohen's kappa-style: did both judges
    agree on the boolean for each rubric item?)
  - Per-negative-signal trigger agreement
  - Final weighted-reward comparison

Usage:

    # No API key — runs both as keyword judge, useful for sanity.
    python scripts/validate_judge.py

    # Real run — set a key and pick a model.
    export OPENAI_API_KEY=sk-...
    export ANALYST_RL_MOCK=0
    export ANALYST_RL_MODEL=gpt-4o-mini
    python scripts/validate_judge.py

Responses are cached on disk under .cache/llm/ so re-runs are free.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyst_rl.judge import judge_response, JudgeResult
from analyst_rl.llm import LLMClient
from analyst_rl.rewards import score_response, DEFAULT_WEIGHTS
from analyst_rl.tasks.base import load_tasks_from_dir, TaskInstance

from demo import CANDIDATES  # type: ignore


CACHE_DIR = ROOT / ".cache" / "llm"


def hr(char: str = "─", width: int = 84):
    print(char * width)


def agreement(a: Dict[str, bool], b: Dict[str, bool]) -> Tuple[int, int]:
    """Return (n_agree, n_total) over the union of keys."""
    keys = set(a) | set(b)
    return sum(1 for k in keys if a.get(k, False) == b.get(k, False)), len(keys)


def main():
    print()
    hr("=")
    real_mode = os.getenv("ANALYST_RL_MOCK", "1") != "1"
    model = os.getenv("ANALYST_RL_MODEL", "gpt-4o-mini")
    print(f"analyst_rl — judge validation")
    print(f"  mode  : {'REAL LLM (' + model + ')' if real_mode else 'mock (keyword vs keyword — sanity only)'}")
    print(f"  cache : {CACHE_DIR}")
    if not real_mode:
        print(f"\n  NOTE: ANALYST_RL_MOCK=1 (default). To run the real validation,")
        print(f"        export ANALYST_RL_MOCK=0 and OPENAI_API_KEY, then re-run.")
        print(f"        The harness below still runs to prove it's wired up.")
    hr("=")

    keyword_client = LLMClient(mock=True)
    llm_client = LLMClient.from_env(cache_dir=CACHE_DIR)

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}

    # Per-task aggregates.
    rubric_agree = defaultdict(lambda: [0, 0])     # task_id → [agree, total]
    negative_agree = defaultdict(lambda: [0, 0])
    ranking_table: List[Dict] = []

    total_calls = sum(len(p) for p in CANDIDATES.values())
    if real_mode:
        print(f"\nMaking {total_calls} LLM judge calls (cached calls are free)...\n")

    call_idx = 0
    for task_id, pairs in CANDIDATES.items():
        task = tasks[task_id]
        weights = DEFAULT_WEIGHTS.get(task.task_type, {})

        scores_keyword = {}
        scores_llm = {}
        for label, response in pairs:
            call_idx += 1
            comps_keyword = score_response(task, response, keyword_client, fixture_root=ROOT)
            if real_mode:
                print(f"  [{call_idx:>2d}/{total_calls}] judging {task_id} ({label})...", flush=True)
            comps_llm = score_response(task, response, llm_client, fixture_root=ROOT)
            scores_keyword[label] = comps_keyword.weighted(**weights)
            scores_llm[label] = comps_llm.weighted(**weights)

            ra, rt = agreement(comps_keyword.rubric_hits, comps_llm.rubric_hits)
            na, nt = agreement(comps_keyword.negative_triggers, comps_llm.negative_triggers)
            rubric_agree[task_id][0] += ra
            rubric_agree[task_id][1] += rt
            negative_agree[task_id][0] += na
            negative_agree[task_id][1] += nt

            # Per-rubric diff details.
            diffs = []
            for k in set(comps_keyword.rubric_hits) | set(comps_llm.rubric_hits):
                kw = comps_keyword.rubric_hits.get(k, False)
                ll = comps_llm.rubric_hits.get(k, False)
                if kw != ll:
                    diffs.append(f"{k}: kw={kw} llm={ll}")

            ranking_table.append({
                "task_id": task_id,
                "label": label,
                "kw_score": scores_keyword[label],
                "llm_score": scores_llm[label],
                "rubric_agree": f"{ra}/{rt}",
                "neg_agree": f"{na}/{nt}",
                "diffs": diffs,
            })

        # Ranking-preservation check.
        kw_correct = scores_keyword.get("strong", 0) > scores_keyword.get("weak", 0)
        llm_correct = scores_llm.get("strong", 0) > scores_llm.get("weak", 0)

    # ---- print results -----------------------------------------------------
    print()
    print(f"{'task':30s} {'label':<6} {'kw':>7} {'llm':>7} {'rubric✓':>10} {'neg✓':>7}")
    hr("─")
    for row in ranking_table:
        print(f"{row['task_id']:30s} {row['label']:<6} "
              f"{row['kw_score']:>7.3f} {row['llm_score']:>7.3f} "
              f"{row['rubric_agree']:>10s} {row['neg_agree']:>7s}")
        for d in row["diffs"][:3]:
            print(f"  Δ {d}")
        if len(row["diffs"]) > 3:
            print(f"  Δ ... and {len(row['diffs']) - 3} more")

    # ---- aggregate ---------------------------------------------------------
    print()
    hr("─")
    print("Per-task agreement:")
    for task_id in CANDIDATES:
        ra, rt = rubric_agree[task_id]
        na, nt = negative_agree[task_id]
        rubric_pct = (ra / rt * 100) if rt else 0
        neg_pct = (na / nt * 100) if nt else 0
        print(f"  {task_id:30s}  rubric: {ra:>2d}/{rt:<2d} ({rubric_pct:>5.1f}%)  "
              f"negatives: {na:>2d}/{nt:<2d} ({neg_pct:>5.1f}%)")

    total_ra = sum(v[0] for v in rubric_agree.values())
    total_rt = sum(v[1] for v in rubric_agree.values())
    total_na = sum(v[0] for v in negative_agree.values())
    total_nt = sum(v[1] for v in negative_agree.values())
    print()
    print(f"OVERALL rubric agreement   : {total_ra}/{total_rt} "
          f"({(total_ra/total_rt*100) if total_rt else 0:.1f}%)")
    print(f"OVERALL negative agreement : {total_na}/{total_nt} "
          f"({(total_na/total_nt*100) if total_nt else 0:.1f}%)")

    # ---- ranking preservation ---------------------------------------------
    rankings = []
    for task_id in CANDIDATES:
        kw = next(r["kw_score"] for r in ranking_table if r["task_id"] == task_id and r["label"] == "strong")
        kw_w = next(r["kw_score"] for r in ranking_table if r["task_id"] == task_id and r["label"] == "weak")
        ll = next(r["llm_score"] for r in ranking_table if r["task_id"] == task_id and r["label"] == "strong")
        ll_w = next(r["llm_score"] for r in ranking_table if r["task_id"] == task_id and r["label"] == "weak")
        rankings.append({
            "task_id": task_id,
            "kw_strong_beats_weak": kw > kw_w,
            "llm_strong_beats_weak": ll > ll_w,
        })
    print()
    print("Ranking preservation (strong > weak):")
    for r in rankings:
        kw_ok = "✓" if r["kw_strong_beats_weak"] else "✗"
        ll_ok = "✓" if r["llm_strong_beats_weak"] else "✗"
        print(f"  {r['task_id']:30s}  kw: {kw_ok}   llm: {ll_ok}")

    n_both = sum(1 for r in rankings if r["kw_strong_beats_weak"] and r["llm_strong_beats_weak"])
    print(f"\n  {n_both}/{len(rankings)} tasks rank correctly under BOTH judges.")
    if not real_mode:
        print("\n(In mock mode, kw == llm by definition. Run with ANALYST_RL_MOCK=0 for the real check.)")
    print()


if __name__ == "__main__":
    main()
