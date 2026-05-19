"""Smoke tests: confirm the harness wires up correctly in mock mode."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_load_annotations():
    from analyst_rl.annotate import load_annotations

    annotated = load_annotations(ROOT / "data" / "annotated" / "abnb_2026q1.json")
    assert len(annotated.moves) == 16
    assert any(m.is_flagship for m in annotated.moves)


def test_load_all_rubrics():
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = load_tasks_from_dir(ROOT / "rubrics")
    assert len(tasks) >= 6
    task_ids = {t.task_id for t in tasks}
    for required in [
        "t2_cancellation_hypothesis",
        "t2_international_expansion",
        "t3_growth_vs_earnings",
        "t4_q2_nights_booked",
        "t5_hilton_asset_light",
        "t7_capital_light_playbook",
    ]:
        assert required in task_ids, f"missing {required}"


def test_strong_response_beats_weak_on_t2():
    """The reward function must distinguish a good cancellation-hypothesis
    response from a bad one. This is the most important sanity check."""
    from analyst_rl.llm import LLMClient
    from analyst_rl.rewards import score_response, DEFAULT_WEIGHTS
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    task = tasks["t2_cancellation_hypothesis"]

    # Inline the demo strong/weak to keep the test self-contained.
    strong = (
        "Nights & experiences booked is a gross bookings KPI that inflates "
        "when cancellations rise. Airbnb runs low-teens cancellation; hotels "
        "are 20-40%, blended maybe 13 to 17. BNPL compounds this since "
        "people commit to bookings they're less anchored to. Buy-side will "
        "deemphasize the KPI once they notice — same path as Etsy GMV. "
        "It's early; would want to see Q4 to confirm. Distinct from GAAP "
        "revenue recognition."
    )
    weak = "Airbnb is committing fraud. It depends."

    client = LLMClient(mock=True)
    weights = DEFAULT_WEIGHTS[task.task_type]

    s_strong = score_response(task, strong, client, fixture_root=ROOT).weighted(**weights)
    s_weak = score_response(task, weak, client, fixture_root=ROOT).weighted(**weights)

    assert s_strong > s_weak + 0.2, (
        f"strong response should beat weak by margin; got strong={s_strong:.3f}, weak={s_weak:.3f}"
    )


def test_t4_brier_scoring():
    from analyst_rl.llm import LLMClient
    from analyst_rl.rewards import score_response, DEFAULT_WEIGHTS
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    task = tasks["t4_q2_nights_booked"]

    correct = (
        '{"revenue_yoy_direction": "down", "nights_booked_yoy_direction": "down", '
        '"spread_direction": "flip", "confidence_spread": 0.7, '
        '"rationale_brief": "hotel mix shift + BNPL may compress spread"}'
    )
    wrong = (
        '{"spread_direction": "widen", "confidence_spread": 0.95, '
        '"rationale_brief": "growth strong"}'
    )

    client = LLMClient(mock=True)
    weights = DEFAULT_WEIGHTS[task.task_type]

    s_correct = score_response(task, correct, client, fixture_root=ROOT).weighted(**weights)
    s_wrong = score_response(task, wrong, client, fixture_root=ROOT).weighted(**weights)

    assert s_correct > s_wrong, (
        f"correct T4 prediction should beat confidently-wrong one; "
        f"correct={s_correct:.3f}, wrong={s_wrong:.3f}"
    )


def test_t4_unparseable_gets_zero_verifiable():
    from analyst_rl.llm import LLMClient
    from analyst_rl.rewards import score_response
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    task = tasks["t4_q2_nights_booked"]
    client = LLMClient(mock=True)

    bad = "I think Airbnb is going to be fine. No JSON for you."
    comps = score_response(task, bad, client, fixture_root=ROOT)
    assert comps.verifiable == 0.0
    assert comps.format == 0.0


def test_real_judge_code_path_with_synthetic_llm():
    """Exercise the LLM-judge path end-to-end using a synthetic LLMClient
    that returns canned JSON. Verifies json parsing, schema handling, and
    that real-mode score_response wires through judge_response correctly.
    No network call required.
    """
    import json
    from analyst_rl.judge import judge_response, JudgeResult
    from analyst_rl.llm import LLMClient, LLMResponse
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    task = tasks["t2_cancellation_hypothesis"]

    canned_payload = {
        "rubric_hits": {item.id: (item.id != "appropriate_hedge") for item in task.rubric},
        "negative_triggers": {sig.id: False for sig in task.negative_signals},
    }

    class SyntheticClient(LLMClient):
        def __init__(self):
            super().__init__(mock=False)

        def complete(self, system, user, temperature=0.0, json_mode=False):
            return LLMResponse(text=json.dumps(canned_payload), model="synthetic")

    result = judge_response(task, "any response", SyntheticClient())
    assert isinstance(result, JudgeResult)
    # 6 of 7 rubric items hit, weighted equally.
    expected_score = 6.0 / 7.0
    assert abs(result.rubric_score(task.rubric) - expected_score) < 1e-9
    assert result.negative_penalty(task.negative_signals) == 0.0


def test_llm_client_cache_roundtrip(tmp_path):
    """Cache should make repeat calls deterministic without re-querying."""
    from analyst_rl.llm import LLMClient

    call_count = {"n": 0}

    class CountingMock(LLMClient):
        def __init__(self):
            super().__init__(mock=True, cache_dir=tmp_path)

        def _mock(self, system, user):
            call_count["n"] += 1
            return f"response_{call_count['n']}"

    c = CountingMock()
    r1 = c.complete("sys", "user")
    r2 = c.complete("sys", "user")
    assert r1.text == r2.text == "response_1"
    assert call_count["n"] == 1  # second call served from cache
    assert r2.cached is True


def test_judge_does_not_mutate_client_state():
    """Regression: an earlier version of judge_response did
    `client.json_mode = True` which silently broke any non-JSON caller
    (e.g. the annotator) that reused the same client afterwards.
    """
    import json as _json
    from analyst_rl.judge import judge_response
    from analyst_rl.llm import LLMClient, LLMResponse
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    task = tasks["t2_cancellation_hypothesis"]

    seen = {"json_mode_kwarg": None}

    class Spy(LLMClient):
        def __init__(self):
            super().__init__(mock=False)

        def complete(self, system, user, temperature=0.0, json_mode=False):
            seen["json_mode_kwarg"] = json_mode
            return LLMResponse(text=_json.dumps({"rubric_hits": {}, "negative_triggers": {}}), model="spy")

    client = Spy()
    judge_response(task, "x", client)
    assert seen["json_mode_kwarg"] is True, "judge should pass json_mode=True per-call"
    # Critical: client itself should not have grown a json_mode attribute.
    assert not hasattr(client, "json_mode") or client.json_mode is False


def test_t4_zero_confidence_is_not_silently_promoted():
    """Regression: an earlier version of score_t4_response used
    `parsed.get('confidence_spread') or 0.5` which promoted a legitimate
    0.0 confidence to the 0.5 fallback. Make sure 0.0 stays 0.0.
    """
    from analyst_rl.tasks.base import load_tasks_from_dir
    from analyst_rl.tasks.t4_prediction import score_t4_response

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    task = tasks["t4_q2_nights_booked"]

    text = '{"spread_direction": "flip", "confidence_spread": 0.0}'
    _, _, debug = score_t4_response(task, text, ROOT)
    assert debug["confidence"] == 0.0, f"expected 0.0, got {debug['confidence']}"


def test_strong_beats_weak_on_every_task():
    """For every task that ships with a strong+weak candidate pair in the
    demo, the strong response must outscore the weak one. This is the
    discriminator-quality check across the whole curriculum."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    # demo.py imports analyst_rl directly; make sure src/ is importable too.
    sys.path.insert(0, str(ROOT / "src"))
    from demo import CANDIDATES  # type: ignore
    from analyst_rl.llm import LLMClient
    from analyst_rl.rewards import score_response, DEFAULT_WEIGHTS
    from analyst_rl.tasks.base import load_tasks_from_dir

    tasks = {t.task_id: t for t in load_tasks_from_dir(ROOT / "rubrics")}
    client = LLMClient(mock=True)

    failures = []
    for task_id, pairs in CANDIDATES.items():
        task = tasks[task_id]
        weights = DEFAULT_WEIGHTS.get(task.task_type, {})
        scores = {label: score_response(task, resp, client, fixture_root=ROOT).weighted(**weights)
                  for label, resp in pairs}
        if scores.get("strong", 0) <= scores.get("weak", 0) + 0.1:
            failures.append(f"{task_id}: strong={scores['strong']:.3f} not > weak={scores['weak']:.3f} + 0.1")

    assert not failures, "discriminator failed on:\n  " + "\n  ".join(failures)
