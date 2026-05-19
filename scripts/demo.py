"""End-to-end demo: load → annotate → enumerate tasks → score sample responses.

Runs entirely offline in mock mode. To use a real judge model, set
ANALYST_RL_MOCK=0 and provide OPENAI_API_KEY.

    python scripts/demo.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Local-dev import shim so this runs without `pip install -e .`
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyst_rl.annotate import load_annotations
from analyst_rl.llm import LLMClient
from analyst_rl.rewards import score_response, DEFAULT_WEIGHTS
from analyst_rl.tasks.base import load_tasks_from_dir


# ---------------------------------------------------------------------------
# Sample candidate responses. In a real loop these come from the policy
# being trained (K rollouts per prompt under GRPO).
# ---------------------------------------------------------------------------

STRONG_T2_CANCELLATION = """\
The KPI at risk is "nights & experiences booked." This is a GROSS bookings
number — it captures booking events, not stays-actually-completed — so it
inflates whenever the implied cancellation rate drifts higher, even if
GAAP revenue doesn't.

Mechanism: Airbnb's traditional cancellation rate runs in the low teens.
Hotels run 20-40%, call it 20-25% blended. As hotel share of mix climbs,
the implied blended cancellation rate drifts from ~13% toward 16-17% — not
the full hotel rate, since stays are still a majority.

BNPL compounds this independently: people commit to bookings they're less
psychologically anchored to. So the same headline KPI is being inflated
from two directions in a quarter where North American stays were already
decelerating sequentially.

Near-term, the print looks great and the narrative is friendly. Once
buy-side notices the wedge between gross bookings and actual revenue /
nights stayed, the KPI gets deemphasized in coverage — same path Etsy's
GMV took once take-rate became the story.

It's early. The math is interesting rather than conclusive. I'd want to see
Q4's cancellation-rate disclosure to confirm.
"""

WEAK_T2_CANCELLATION = """\
Airbnb is committing fraud by inflating its booking numbers. The hotel
cancellation rate is 20-40% and that's what Airbnb's real cancellation
rate is now. The stock will obviously crash. It depends though.
"""

STRONG_T2_INTERNATIONAL = """\
Two structural reasons the North America playbook doesn't translate.

First, the OTA incumbents are stronger internationally than they are
domestically. Expedia and VRBO have larger international listing bases
than they have in the U.S. and operate the channel well there.
TripAdvisor's experiences business is internationally skewed.

Second — the part that doesn't get talked about — the disruption premise
is weaker. Central Europe has had a generational bed-and-breakfast model:
the "Airbnb model without Airbnb." There's no behavioral change to drive.
Airbnb's NA wedge was teaching consumers to sleep in a stranger's
apartment. Internationally that lesson is already absorbed; Airbnb is
competing on channel quality, not introducing a category.

Net: this is channel competition for inventory that's already listed
elsewhere, not category creation. Economics look closer to take-rate
fights with Booking than to the NA platform story.

What would change my mind: evidence Airbnb is winning exclusive supply,
or take-rate parity with Booking on hotel-style intl listings.
"""

WEAK_T2_INTERNATIONAL = """\
International is just harder because the local markets are different and
Americans don't always understand them. There is competition. Hard to say.
"""

STRONG_T4_PREDICTION = """\
{"revenue_yoy_direction": "down", "nights_booked_yoy_direction": "down", \
"spread_direction": "flip", "confidence_spread": 0.65, \
"rationale_brief": "Hotel-mix shift + BNPL → cancellation rate drifts, nights booked decelerates faster than revenue; may flip the spread sign"}
"""

WEAK_T4_PREDICTION = """\
The stock will definitely go up. {"spread_direction": "widen", "confidence_spread": 0.95, "rationale_brief": "growth is strong"}
"""

STRONG_T3_GROWTH_VS_EARNINGS = """\
STEEL-MAN: ABNB sits on a $1B+ customer-support cost line; AI agents
are deflecting the bulk of routine queries Uber Eats-style, with humans
reserved for escalations. Net-cash balance sheet enables sustained
buybacks and EPS accretion. Pair low-double-digit revenue growth with
operating leverage on support and you get double-digit EPS growth even
without top-line reacceleration. On a price-to-free-cash-flow basis
it's not crazy relative to other low-double-digit growers.

REBUTTAL: The problem is regime change. Manufacturing EPS by cutting
the middle of the P&L reclassifies the stock from growth story to
earnings story, and earnings stories don't trade at 30x — they trade
at 20-25x for a low-double-digit grower. The EPS lift from cost takeout
(maybe 200-300 bps of margin over 18 months) can't outrun a multiple
re-rate from 30x to 22-25x. Earnings improvement can't offset the
compression.

POSITION: Short, small. Asymmetry is in the multiple, not in the
business; size accordingly.
"""

WEAK_T3_GROWTH_VS_EARNINGS = """\
I think the bulls are wrong about this. ABNB has growth problems and
cost cuts won't fix that. It depends on a lot of things. Hard to say.
"""

STRONG_T5_HILTON = """\
The analogy is reached for because Hilton, post-spin, owns a brand,
a marketing platform, and an interior-design firm — collecting fees on
managed and franchised properties without holding the real estate.
Predictable, asset-light, capital-light recurring fees. Bulls want
the same profile for ABNB now that growth has petered.

Where it breaks down: First, supply elasticity. Hilton franchise
contracts are long-dated agreements on physical buildings that don't
move. Hosts can flip to VRBO or Booking overnight; an asset-light
model assumes inventory loyalty Airbnb doesn't have.

Second, brand mechanics. Hilton's brand abstracts over a fungible
product — any king room at any Hilton Honors property is essentially
the same. Airbnb's product is unit-by-unit differentiated; the brand
does discovery and trust work, not category abstraction over fungible
inventory. That changes what you can extract from a brand-only model.

Verdict: suggestive, not load-bearing. It's a useful framing for "this
could be a cash-return story" but it doesn't give you the duration of
cash flows you'd need to actually underwrite.
"""

WEAK_T5_HILTON = """\
ABNB is just like Booking — they're both online travel agencies that
collect commissions on bookings. The analogy is good.
"""

STRONG_T7_PLAYBOOK = """\
1. Sponsored listings (paid placement).
   MECHANISM: bid-based take-rate expansion layered on the existing
   commission. Hosts pay for visibility; marketplace economics improve
   without touching base fees.
   IMPACT: 100-200 bps incremental take-rate over 12-18 months →
   roughly $300-600M of high-margin revenue at current run-rate.
   RISK: Etsy precedent — they cranked take-rate via fees on everything,
   angered hosts and investors, stock didn't move. Mitigation: structure
   as an opt-in discovery feature, not a forced fee.

2. Loyalty program (Bonvoy-style points + tier benefits).
   MECHANISM: closes the major gap vs. hotel competitors and gives
   travelers a reason to open the app first. Reduces dependence on
   Google search and the associated performance-marketing tax.
   IMPACT: 200-400 bps lift in repeat-booking rate among enrolled
   users; 50-100 bps margin from reduced perf-marketing spend over
   24 months.
   RISK: thin liability accounting on points (Marriott takes deferred-
   revenue charges) and host pushback if discounts dilute economics.
   Mitigation: fund initial program from ABNB margin, not host commissions.

3. Customer-support AI agents + headcount reset.
   MECHANISM: $1B+ support cost; Uber Eats / DoorDash have proven the
   escalation pattern. Cut the human-agent base; route escalations to a
   small specialist pool.
   IMPACT: 150-250 bps EBITDA margin over 18 months once deflection
   rates stabilize. Visible in opex directly.
   RISK: ABNB purchases are infrequent and asymmetric — one bad
   AI-resolved interaction can lose a customer forever. Mitigation:
   conservative deflection thresholds and a human escape hatch on
   safety-related cases.
"""

WEAK_T7_PLAYBOOK = """\
ABNB should invest more in growth and improve the product. They could
also be more like Booking and acquire VRBO to lock in supply. Building
a fleet of branded Airbnb properties would also help.
"""


CANDIDATES = {
    "t2_cancellation_hypothesis": [("strong", STRONG_T2_CANCELLATION), ("weak", WEAK_T2_CANCELLATION)],
    "t2_international_expansion": [("strong", STRONG_T2_INTERNATIONAL), ("weak", WEAK_T2_INTERNATIONAL)],
    "t3_growth_vs_earnings":      [("strong", STRONG_T3_GROWTH_VS_EARNINGS), ("weak", WEAK_T3_GROWTH_VS_EARNINGS)],
    "t4_q2_nights_booked":        [("strong", STRONG_T4_PREDICTION), ("weak", WEAK_T4_PREDICTION)],
    "t5_hilton_asset_light":      [("strong", STRONG_T5_HILTON), ("weak", WEAK_T5_HILTON)],
    "t7_capital_light_playbook":  [("strong", STRONG_T7_PLAYBOOK), ("weak", WEAK_T7_PLAYBOOK)],
}


def hr(char: str = "─", width: int = 78):
    print(char * width)


def main():
    print()
    hr("=")
    print("analyst_rl — end-to-end demo (mock mode)")
    hr("=")

    # --- 1. Load the annotated transcript ----------------------------------
    annotated = load_annotations(ROOT / "data" / "annotated" / "abnb_2026q1.json")
    print(f"\nLoaded transcript: {annotated.transcript_path}")
    print(f"  Moves annotated: {len(annotated.moves)}")
    flagship = annotated.flagship_moves()
    print(f"  Flagship moves : {len(flagship)} "
          f"({', '.join(f'turn {m.turn_idx}' for m in flagship)})")
    if flagship:
        m = flagship[0]
        print(f"\n  FLAGSHIP turn {m.turn_idx} ({m.speaker}, {m.stance}):")
        print(f"    types  : {[t.value for t in m.types]}")
        print(f"    summary: {m.summary[:200]}...")

    # --- 2. Load tasks -----------------------------------------------------
    tasks = load_tasks_from_dir(ROOT / "rubrics")
    print(f"\nLoaded {len(tasks)} task(s) from rubrics/:")
    for t in tasks:
        verifiable_tag = "✓verifiable" if t.verifiable else "rubric-only"
        print(f"  - {t.task_id:35s}  [{t.task_type.value:15s}]  {verifiable_tag}")

    # --- 3. Score sample responses ----------------------------------------
    client = LLMClient.from_env()
    fixture_root = ROOT

    print()
    hr("=")
    print(f"Scoring {sum(len(c) for c in CANDIDATES.values())} candidate response(s)  "
          f"(judge={'mock' if client.mock else client.model})")
    hr("=")

    for task in tasks:
        candidates = CANDIDATES.get(task.task_id, [])
        if not candidates:
            continue
        print(f"\n● {task.task_id}  ({task.task_type.value})")
        if task.description:
            print(f"  {task.description.strip().splitlines()[0]}")
        print()

        header = f"  {'label':<8} {'verif':>7} {'rubric':>7} {'pref':>6} {'fmt':>6} {'overc':>7} {'  =>':>5} {'weighted':>9}"
        print(header)
        print("  " + "─" * (len(header) - 2))

        for label, response in candidates:
            comps = score_response(task, response, client, fixture_root=fixture_root)
            w = DEFAULT_WEIGHTS.get(task.task_type, {})
            scalar = comps.weighted(**w)
            print(f"  {label:<8} "
                  f"{comps.verifiable:>7.2f} "
                  f"{comps.rubric:>7.2f} "
                  f"{comps.preference:>6.2f} "
                  f"{comps.format:>6.2f} "
                  f"{comps.overconfidence_penalty:>7.2f} "
                  f"{'  =>':>5} "
                  f"{scalar:>9.3f}")

            # Per-rubric breakdown for the strong response.
            if label == "strong" and comps.rubric_hits:
                hits = ", ".join(k for k, v in comps.rubric_hits.items() if v) or "(none)"
                misses = ", ".join(k for k, v in comps.rubric_hits.items() if not v) or "(none)"
                print(f"    rubric hits  : {hits}")
                print(f"    rubric misses: {misses}")
                triggered = [k for k, v in comps.negative_triggers.items() if v]
                if triggered:
                    print(f"    NEG triggered: {', '.join(triggered)}")
            if label == "weak" and comps.negative_triggers:
                triggered = [k for k, v in comps.negative_triggers.items() if v]
                if triggered:
                    print(f"    NEG triggered: {', '.join(triggered)}")

    print()
    hr("=")
    print("Done. Inspect rubrics/*.yaml to see what each move is being graded on.")
    print("Inspect src/analyst_rl/rewards.py for the reward composition.")
    print("Inspect scripts/train_grpo.py for the live GRPO + LoRA training loop.")
    hr("=")
    print()


if __name__ == "__main__":
    main()
