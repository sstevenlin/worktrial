# analyst_rl

An RL environment for teaching an LLM to reason like a fundamental equity
analyst — built around a single seed transcript of two analysts discussing
ABNB, but structured to generalize.

**Read [DESIGN.md](DESIGN.md) first.** This README is the operating
manual; `DESIGN.md` is the why.

What's been validated so far:

- 6-task curriculum across 4 analyst-reasoning families.
- Keyword judge ↔ `gpt-4o-mini` LLM judge: **100% rubric-item
  agreement, 80.8% negative-signal agreement, 6/6 ranking
  preservation** on the canned strong/weak responses (see
  `scripts/validate_judge.py`).
- 8 real GRPO steps with `gpt-4o-mini` as the judge on Qwen2.5-0.5B
  + LoRA over MPS — loop closes end-to-end, per-rollout reward
  variance is ~0.10–0.15 (enough for GRPO to extract signal).

## What's here

```
analyst_rl/
├── data/
│   ├── transcripts/abnb_2026q1.txt         cleaned conversation
│   ├── annotated/abnb_2026q1.json          per-turn move annotations
│   └── ground_truth/abnb.yaml              fixtures for verifiable rewards
├── rubrics/                                YAML task specs (the curriculum)
│   ├── t2_cancellation_hypothesis.yaml     ← flagship T2 example
│   ├── t2_international_expansion.yaml
│   └── t4_q2_nights_booked.yaml            ← verifiable Brier-scored task
├── src/analyst_rl/
│   ├── annotate.py                         transcript → typed-move stream
│   ├── tasks/
│   │   ├── base.py                         Task / Rubric / Reward dataclasses
│   │   └── t4_prediction.py                Brier-scored prediction loader
│   ├── judge.py                            rubric-checklist LLM judge (+ mock)
│   ├── rewards.py                          weighted composition + weights table
│   └── llm.py                              tiny client w/ mock mode
├── scripts/
│   ├── extract_transcript.py               PDF → cleaned text
│   ├── demo.py                             ⟵ end-to-end scoring demo
│   ├── validate_judge.py                   ⟵ keyword-judge vs LLM-judge agreement
│   └── train_grpo.py                       ⟵ live GRPO+LoRA training on MPS
└── tests/
    └── test_smoke.py                       8 passing
```

## Run the demo

```bash
cd analyst_rl
python scripts/demo.py
```

This loads the annotated transcript, enumerates all tasks in `rubrics/`,
scores a strong + a weak candidate response against each, and prints the
per-component reward breakdown. No API key required — runs against a mock
judge so the harness is reproducible offline.

To use a real judge:

```bash
export ANALYST_RL_MOCK=0
export OPENAI_API_KEY=sk-...
export ANALYST_RL_MODEL=gpt-4o-mini       # or any OpenAI-compatible model
python scripts/demo.py
```

Real-judge responses are cached at `.cache/llm/<sha>.json` (content-addressed
over system, user, model, temperature, and JSON-mode flag). Repeat runs are
free; delete the cache dir to force re-evaluation.

## Validate the LLM judge against the keyword judge

Before training on real LLM-judge scores, confirm the LLM judge actually
agrees with the keyword judge on the canned strong/weak responses (and that
it preserves the strong > weak ranking on every task):

```bash
export ANALYST_RL_MOCK=0
export OPENAI_API_KEY=sk-...
python scripts/validate_judge.py
```

Prints per-task rubric and negative-signal agreement rates, a per-(task,
response) score comparison, and a final ranking-preservation table. ~12
judge calls total against `gpt-4o-mini` ≈ a few US cents. Run it once,
cache it, re-run free.

Current numbers on the MVP curriculum:

```
OVERALL rubric agreement   : 68/68 (100.0%)
OVERALL negative agreement : 21/26 (80.8%)
6/6 tasks rank correctly under BOTH judges.
```

All 5 negative-signal disagreements are LLM-stricter-than-keyword,
which is the safe direction for the reward signal.

## Train (live GRPO + LoRA on MPS)

```bash
# Smoke run (3 steps, mock judge, ~3 min)
python scripts/train_grpo.py --smoke

# Real run (30 steps, real judge, ~60 min on M-series)
export OPENAI_API_KEY=sk-...
export ANALYST_RL_MOCK=0
python scripts/train_grpo.py --steps 30 --k 4
```

Per-rollout rewards are appended to `.cache/training_log.jsonl` so the
run can be inspected without TensorBoard. The script prints a per-task
reward summary and a first-half vs second-half delta at the end.

A real run requires `torch transformers trl peft accelerate` — install
via `pip install -e .` after setting up a Python 3.12 venv (`uv venv
--python 3.12 .venv && source .venv/bin/activate`).

## Run the tests

```bash
pip install -e .[dev]
pytest -q
```

## How the pieces fit

```
transcript (PDF)
    │
    ▼  extract_transcript.py
transcript (cleaned text)
    │
    ▼  annotate.py  (LLM-tagged moves) ──── data/annotated/*.json
    │
    ▼  rubrics/*.yaml  (hand-authored from flagship moves)
    │
    ▼  tasks.base.load_tasks_from_dir()
TaskInstance(s)
    │
    │   policy generates K rollouts per task
    │
    ▼  rewards.score_response()  →  judge.judge_response()
                              \→  tasks.t4.score_t4_response()  (verifiable)
RewardComponents → weighted scalar → GRPO advantage → policy update
```

## Design choices (short version)

- **Decompose, don't rate end-to-end.** Each rubric YAML targets one
  reasoning move (mechanism, analogy, calibration, etc). Dense signal,
  cheaper judge.
- **Verifiable wherever possible.** T4 tasks Brier-score against
  `data/ground_truth/*.yaml`. T2 tasks include an optional `verifiable`
  block so the judge has an anchor when the mechanism makes a falsifiable
  forward prediction.
- **Mock-by-default.** The harness runs offline so iteration loops are
  fast. A real judge swaps in via env var.
- **Curriculum from one transcript scales.** The annotator + task
  factory turn a single 8-page transcript into 80+ candidate task
  instances. Add transcripts → larger curriculum.

See [`DESIGN.md`](DESIGN.md) for the full eight-move taxonomy, the
reward-formula derivation, the judge-validation results, and the
honest list of weaknesses + scaling plan.

## Extending

To add a new task:

1. Pick a "move" from the annotated transcript (see `data/annotated/`).
2. Create `rubrics/t<N>_<slug>.yaml` with `prompt`, `gold_response`,
   `rubric`, optional `verifiable`.
3. Run `python scripts/demo.py` — your task appears in the table.
4. (Optional) add a few canned candidate responses to `scripts/demo.py`
   so you can eyeball the per-rubric breakdown.

To add a new transcript:

1. Drop the PDF in `data/transcripts/` (or use any text source).
2. `python scripts/extract_transcript.py path/to.pdf data/transcripts/foo.txt`
3. Annotate: either hand-author the JSON or `python -c "from
   analyst_rl.annotate import annotate_transcript; ..."` against a real LLM.
4. Author rubrics referencing it via `seed_transcript:` and `seed_turn:`.
