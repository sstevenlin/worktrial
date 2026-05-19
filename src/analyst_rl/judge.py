"""Rubric-checklist judge.

Given a TaskInstance and a candidate response, ask a judge LLM to mark
each rubric item hit/miss and each negative signal triggered/not. The
checklist structure means the judge does shallow recognition work, not
holistic grading — that's what keeps cost low and bias manageable.

Mock mode contains a deterministic keyword-based judge so the demo works
offline. The keyword judge is good enough for a smoke test but should NOT
be used for actual training; swap in an LLM judge for that.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .llm import LLMClient
from .tasks.base import TaskInstance, RubricItem, NegativeSignal


JUDGE_SYSTEM = """You are a STRICT rubric scorer for analyst-style responses.

You will receive:
  - PROMPT: the task the candidate was asked to do.
  - RUBRIC ITEMS: positive criteria (each has an `id` and a description).
  - NEGATIVE SIGNALS: penalty criteria (each has an `id` and a description).
  - CANDIDATE RESPONSE: the answer to score.

Scoring rules:

  1. For each RUBRIC ITEM, mark `true` ONLY if the candidate response
     EXPLICITLY satisfies the criterion. Partial gestures, implicit
     reasoning, or things "the model probably knows" do NOT count.

  2. For each NEGATIVE SIGNAL, mark `true` ONLY if the candidate response
     explicitly exhibits the failure mode. Don't mark a negative true just
     because a positive is missing — they are independent checks.

  3. Borderline cases default to FALSE. The goal is consistent, strict
     scoring across responses, not generosity.

  4. Output is JSON only, matching this exact schema:

       {
         "rubric_hits": {"<item_id>": true|false, ...},
         "negative_triggers": {"<item_id>": true|false, ...}
       }

Include every item_id from the inputs. No prose, no markdown fences, no
explanations. The first character of your output must be `{`."""


JUDGE_FEW_SHOT_USER = """PROMPT:
What's the strongest mechanism explanation for why ABNB's Q3 nights-booked beat may be lower quality than it looks?

RUBRIC ITEMS:
  - kpi_is_gross: Identifies "nights & experiences booked" is a gross/bookings KPI distinct from revenue.
  - cancel_rate_anchor: Anchors both sides of the cancellation gap (ABNB low-teens vs hotels 20-40%).

NEGATIVE SIGNALS:
  - claims_fraud: Claims this is fraud or deliberate accounting manipulation.

CANDIDATE RESPONSE:
Airbnb is committing fraud. Their cancellation rate is way too high and they are inflating their bookings number to fool investors.
"""

JUDGE_FEW_SHOT_ASSISTANT = '{"rubric_hits": {"kpi_is_gross": false, "cancel_rate_anchor": false}, "negative_triggers": {"claims_fraud": true}}'


@dataclass
class JudgeResult:
    rubric_hits: Dict[str, bool]
    negative_triggers: Dict[str, bool]

    def rubric_score(self, items: List[RubricItem]) -> float:
        """Weighted fraction of rubric items hit, in [0, 1]."""
        total = sum(i.weight for i in items)
        if total <= 0:
            return 0.0
        scored = sum(i.weight for i in items if self.rubric_hits.get(i.id, False))
        return scored / total

    def negative_penalty(self, signals: List[NegativeSignal]) -> float:
        """Total absolute penalty (NOT normalized) — reward fn combines."""
        return sum(s.penalty for s in signals if self.negative_triggers.get(s.id, False))


def judge_response(
    task: TaskInstance,
    response: str,
    client: LLMClient,
) -> JudgeResult:
    if client.mock:
        return _keyword_judge(task, response)

    user_prompt = _format_judge_user(task, response)
    # One-shot example folded into the user prompt rather than the system to
    # keep the system prompt cacheable across tasks.
    framed = (
        f"EXAMPLE INPUT:\n{JUDGE_FEW_SHOT_USER}\n"
        f"EXAMPLE OUTPUT:\n{JUDGE_FEW_SHOT_ASSISTANT}\n\n"
        f"NOW SCORE THIS:\n{user_prompt}"
    )
    # json_mode is per-call so the same client can also be used by the
    # annotator (which returns newline-separated JSON, not a single object).
    resp = client.complete(system=JUDGE_SYSTEM, user=framed, temperature=0.0, json_mode=True)
    return _parse_judge_output(resp.text, task)


def _format_judge_user(task: TaskInstance, response: str) -> str:
    rubric_lines = "\n".join(f"  - {r.id}: {r.desc}" for r in task.rubric)
    negative_lines = "\n".join(f"  - {n.id}: {n.desc}" for n in task.negative_signals)
    return (
        f"PROMPT:\n{task.full_prompt()}\n\n"
        f"RUBRIC ITEMS:\n{rubric_lines}\n\n"
        f"NEGATIVE SIGNALS:\n{negative_lines or '  (none)'}\n\n"
        f"CANDIDATE RESPONSE:\n{response.strip()}\n"
    )


def _parse_judge_output(text: str, task: TaskInstance) -> JudgeResult:
    text = re.sub(r"```(?:json)?", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return JudgeResult(rubric_hits={r.id: False for r in task.rubric},
                           negative_triggers={n.id: False for n in task.negative_signals})
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return JudgeResult(rubric_hits={r.id: False for r in task.rubric},
                           negative_triggers={n.id: False for n in task.negative_signals})
    return JudgeResult(
        rubric_hits={r.id: bool(data.get("rubric_hits", {}).get(r.id, False)) for r in task.rubric},
        negative_triggers={n.id: bool(data.get("negative_triggers", {}).get(n.id, False)) for n in task.negative_signals},
    )


# ---------------------------------------------------------------------------
# Mock judge: keyword/regex heuristic for offline runs.
# ---------------------------------------------------------------------------

# Map rubric IDs → regex patterns. The keys here correspond to the rubric
# item IDs in rubrics/*.yaml. Heuristic, intentionally conservative.
_RUBRIC_PATTERNS: Dict[str, List[str]] = {
    # T2 cancellation hypothesis
    "kpi_is_gross": [
        r"gross\b.*(kpi|booking|metric)|nights.*booked.*gross|bookings.*kpi.*gross",
        r"\bgross\s+bookings\b",
    ],
    "cancel_rate_anchor": [
        r"low[-\s]?teens?.*cancell?ation|cancell?ation.*low[-\s]?teens?",
        r"hotel.*cancell?ation.*(20|twenty)",
    ],
    "blended_estimate": [
        r"\b1[3-5]\b.*\b1[6-9]\b",            # "13 to 17" / "13 → 16-17"
        r"blend(ed)?\s+(rate|cancell?ation)",
    ],
    "bnpl_compounding": [
        r"\bbnpl\b|book[\s-]*now[\s-]*pay[\s-]*later",
    ],
    "narrative_consequence": [
        r"deemphasi[sz]e|deempha?si[sz]e|stop[s]?\s+talking|narrative.*shift|etsy.*gmv",
    ],
    "bookings_vs_revenue": [
        r"revenue\s+recognition|gaap.*revenue|bookings.*(vs|versus|not|distinct).*revenue",
    ],
    "appropriate_hedge": [
        r"\bearly\b|too\s+early|math\s+is\s+interesting|need.*(more\s+data|next\s+quarter|confirm)",
    ],
    # T2 international expansion
    "two_structural_reasons": [
        r"first.*second|two\s+(structural|reasons)|reason\s+one.*reason\s+two",
    ],
    "named_competitor": [
        r"\b(expedia|booking|vrbo|tripadvisor|marriott|hilton)\b",
    ],
    "disruption_gap_framing": [
        r"airbnb\s+model\s+without\s+airbnb|already\s+(absorbed|present|existed)|bed\s+and\s+breakfast",
        r"behavioral?\s+change|no\s+disrupt(ion|ing)",
    ],
    "channel_vs_category": [
        r"channel\b.*(competition|fight|inventory)|take[-\s]?rate.*competition",
    ],
    "falsifier_named": [
        r"would\s+change\s+my\s+mind|change\s+my\s+view|falsifi(er|able)",
        r"exclusive\s+supply|take[-\s]?rate\s+parity",
    ],
    # T4 rationale checks
    "rationale_invokes_mix": [
        r"\bmix\b|hotel\s+share|cancell?ation|bnpl",
    ],
    "rationale_calibrated": [
        r"\bif\b|conditional|uncertain|may|might|could|hedge",
    ],
    # T3 growth-vs-earnings steel-man + rebut
    "steelman_acknowledges_cash_lever": [
        r"\$?\s*1\s*b(illion)?.*customer.support|customer.support.*\$?\s*1\s*b(illion)?",
        r"ai\s+agents?.*(deflect|escalat|takeout|cost)",
    ],
    "steelman_acknowledges_buyback_accretion": [
        r"net[-\s]?cash.*buyback|buyback.*accret|eps\s+accret",
    ],
    "rebuttal_regime_change": [
        r"growth\s+story.*earnings\s+story|earnings\s+story.*growth\s+story",
        r"re[-\s]?rate|reclassif(y|ication)",
    ],
    "rebuttal_multiple_ceiling": [
        r"\b(2[0-5]|30)\s*x.*(earnings|p\/e)|\b(2[0-5]|30)\s*x\s+earnings",
        r"multiple\s+(ceiling|cap)|won'?t\s+trade\s+(at|above|higher than)\s+\d",
    ],
    "rebuttal_offset_math": [
        r"can'?t\s+(earn|offset|outrun)|(earnings|eps).*can'?t.*(offset|outrun|compensat)",
        r"compression\s+(dominates|outweighs|larger)",
    ],
    "calibrated_position": [
        # Looks for an explicit direction AND magnitude word in the POSITION area.
        r"position\s*:.*\b(long|short|neutral)\b.*(small|medium|large|tactical|sized?)",
        r"\b(short|long|neutral),?\s+(small|medium|large)",
    ],
    "structured_three_parts": [
        r"(?is)steel[-\s]?man.*rebutt(al|tal).*position",
    ],
    # T5 Hilton asset-light analogy
    "names_specific_analog": [
        r"hilton.*(non[-\s]?reit|asset[-\s]?light|managed|franchis)",
        r"\bfour\s+seasons\b|marriott.*(managed|franchis|asset[-\s]?light)",
    ],
    "explains_why_analog_chosen": [
        r"capital[-\s]?light|asset[-\s]?light|brand.*(asset|platform|marketing)",
        r"predictable.*(earnings|fees|cash)|recurring.*(fees|earnings)",
    ],
    "identifies_supply_disanalogy": [
        r"supply.*(elastic|flip|move|stick)|hosts?\s+can\s+(leave|flip|switch)",
        r"franchise\s+contract|long[-\s]?dated\s+contract",
    ],
    "identifies_brand_disanalogy": [
        r"brand.*(discover|trust|differentiated)|fungible.*(room|product)",
        r"unit[-\s]?by[-\s]?unit|category\s+abstraction",
    ],
    "explicit_verdict": [
        r"\bverdict\b|load[-\s]?bearing|overreach|suggestive,?\s+not",
    ],
    # `avoids_naive_analog` is handled by the conditional branch in
    # `_keyword_judge` (hit by default, flipped off only when the response
    # IS the trivial "like Booking" framing). It deliberately has no entry
    # in this dict.
    # T7 capital-light playbook
    "proposes_loyalty_program": [
        r"loyalty\s+(program|scheme|tier)|bonvoy|one\s+key|points\s+program",
    ],
    "proposes_take_rate_lever": [
        r"sponsored\s+listing|paid\s+placement|featured\s+listing|promoted\s+(host|listing)|ad(s|vertising)\s+stack",
        r"take[-\s]?rate\s+(expansion|lever|lift)",
    ],
    "proposes_third_distinct_lever": [
        # Crude: detects a numbered third proposal that mentions something
        # other than loyalty or paid placement.
        r"3\.\s.*(ai|customer\s+support|m&a|acquisition|host|api|partnership|enterprise)",
    ],
    "each_proposal_has_mechanism": [
        # Looks for the explicit MECHANISM label on each of 3 proposals.
        r"(?is)mechanism[\s:].*mechanism[\s:].*mechanism[\s:]",
    ],
    "each_proposal_has_quantification": [
        # Numeric impact (bps, %, $) appears at least 3 times → roughly one per proposal.
        r"(?is)\d+.{0,8}(bps|basis\s+points|%|\$|million|billion).*\d+.{0,8}(bps|basis\s+points|%|\$|million|billion).*\d+.{0,8}(bps|basis\s+points|%|\$|million|billion)",
    ],
    "each_proposal_has_risk": [
        # RISK label appears 3 times → one per proposal.
        r"(?is)risk[\s:].*risk[\s:].*risk[\s:]",
    ],
    "anticipates_etsy_backlash": [
        r"etsy.*(fee|take[-\s]?rate|backlash|anger|stock)",
    ],
}

# Pattern-based negative signals. Several other negative IDs
# (`missing_competition`, `one_sided`, `strawman`, `only_similarities`,
# `naive_competitor_swap`, `vibes_only`) are intentionally NOT here — they're
# handled by explicit branches in `_keyword_judge` because they depend on
# other rubric hits or on section structure, not on a single text match.
# `counts_three_but_overlap` is unreliable with regex alone, so the keyword
# judge never fires it; the real LLM judge handles it.
_NEGATIVE_PATTERNS: Dict[str, List[str]] = {
    "claims_fraud": [
        r"\bfraud\b|deliberate\s+(accounting|manipulation)|cooking\s+the\s+books",
    ],
    "vague_hedging": [
        r"^\s*it\s+depends\s*[.!]?\s*$|hard\s+to\s+say.*don'?t\s+know.*can'?t\s+say",
    ],
    "cites_full_hotel_rate": [
        r"abnb.*cancell?ation.*(20|25|30|40)\s*%",
    ],
    "us_centric_blindspot": [
        r"they\s+don'?t\s+know\s+the\s+local\s+market|americans?\s+don'?t\s+understand",
    ],
    "vague_position": [
        r"position\s*:\s*(it\s+depends|unclear|hard\s+to\s+say)",
        r"position\s*:\s*neutral\s*[.!\n]",
    ],
    "capital_heavy": [
        r"acquire\s+(vrbo|expedia|booking|hilton)|build\s+(a\s+)?fleet\s+of",
        r"vertical\s+integrat|buy.*real\s+estate",
    ],
}


def _keyword_judge(task: TaskInstance, response: str) -> JudgeResult:
    lower = response.lower()
    rubric_hits: Dict[str, bool] = {}
    for item in task.rubric:
        patterns = _RUBRIC_PATTERNS.get(item.id, [])
        if item.id == "avoids_naive_analog":
            # Hit by default; only flip off if the response IS the trivial analogy.
            naive_dominant = (
                re.search(r"\b(like|just like)\s+booking\b", lower)
                and not re.search(r"\bhilton\b", lower)
            )
            rubric_hits[item.id] = not naive_dominant
        else:
            rubric_hits[item.id] = any(re.search(p, lower) for p in patterns)

    negative_triggers: Dict[str, bool] = {}
    for sig in task.negative_signals:
        if sig.id == "missing_competition":
            negative_triggers[sig.id] = not rubric_hits.get("named_competitor", False)
        elif sig.id == "one_sided":
            # Fires if either the STEEL-MAN or REBUTTAL section is missing.
            has_steelman = "steel-man" in lower or "steelman" in lower
            has_rebuttal = "rebuttal" in lower or "rebut" in lower
            negative_triggers[sig.id] = not (has_steelman and has_rebuttal)
        elif sig.id == "strawman":
            # Fires if steel-man is present but neither cash lever is named.
            has_lever = (
                rubric_hits.get("steelman_acknowledges_cash_lever", False)
                or rubric_hits.get("steelman_acknowledges_buyback_accretion", False)
            )
            negative_triggers[sig.id] = ("steel-man" in lower or "steelman" in lower) and not has_lever
        elif sig.id == "only_similarities":
            # Fires if no disanalogy was identified at all.
            has_disanalogy = (
                rubric_hits.get("identifies_supply_disanalogy", False)
                or rubric_hits.get("identifies_brand_disanalogy", False)
            )
            negative_triggers[sig.id] = not has_disanalogy
        elif sig.id == "naive_competitor_swap":
            # Trips if the only named analog is Booking/Expedia, no Hilton.
            mentions_naive = bool(re.search(r"\b(booking|expedia)\b", lower))
            mentions_hilton = "hilton" in lower
            negative_triggers[sig.id] = mentions_naive and not mentions_hilton
        elif sig.id == "vibes_only":
            # Fires if no MECHANISM label and no numeric anchor anywhere.
            has_mech = "mechanism" in lower
            has_number = bool(re.search(r"\d+\s*(bps|basis\s+points|%|\$|million|billion)", lower))
            negative_triggers[sig.id] = not (has_mech or has_number)
        else:
            patterns = _NEGATIVE_PATTERNS.get(sig.id, [])
            negative_triggers[sig.id] = any(re.search(p, lower) for p in patterns)

    return JudgeResult(rubric_hits=rubric_hits, negative_triggers=negative_triggers)
