# analyst_rl — design

An RL environment for teaching an LLM to reason like a fundamental equity
analyst, seeded from a single transcript of two analysts discussing ABNB
(Q1 2026 quarter).

## 1. The problem framing

The literal goal — "make the model reason more like these analysts" — is
not directly trainable. End-to-end "rate this analyst response 1–10" is
the obvious shape and the wrong shape: the reward signal is sparse, the
judge is unreliable on long compositional outputs, and policies trained
on it learn to write text that *sounds* like an analyst rather than text
that *reasons* like one (verbose hedging, name-drops of frameworks,
no falsifiable claims).

The reframing this project commits to:

> Good analyst reasoning is a *small* set of atomic moves chained
> together. Train those moves individually with dense, mostly-verifiable
> reward, then trust composition.

This is the same shape as math RL (rewarding the proof step, not the
paragraph) and tool-use RL (rewarding the tool choice, not the essay).

## 2. The move taxonomy

Reading the ABNB transcript line-by-line, almost every interesting
sentence falls into one of eight move types:

| ID | Move                        | Example from the transcript                                  |
|----|-----------------------------|--------------------------------------------------------------|
| M1 | Mechanism → KPI implication | "Higher BNPL share → higher cancellation rate → softer take-rate" |
| M2 | Steel-man, then rebut       | "Bull says services drag is mix; here's why I disagree…"     |
| M3 | Reference-class / analogy   | "Hilton went asset-light in '07; ABNB's path looks similar but…" |
| M4 | Calibrated commitment       | "60% Q2 nights growth decelerates >150bps vs Q1"             |
| M5 | Regime framing              | "Pre-FX-tailwind world vs post-FX-tailwind world"            |
| M6 | Management psychology       | "Why is Brian re-using 'sustainable margins' language?"      |
| M7 | Priced-in vs. optionality   | "Street has Services at 0; downside is bounded, optionality free" |
| M8 | Counterfactual playbook     | "If ABNB went capital-light tomorrow, here's the sequence…"  |

Each move maps to a task family in the environment. The eight families
keep the reward function honest because:

- **M1, M4** are partly *verifiable* — we can check downstream KPIs.
- **M2, M3, M8** require *structure* the rubric can mechanically count
  ("did you state the steel-man, the rebuttal, and the residual position?").
- **M5, M6, M7** are softer and only judged by a rubric LLM, but the
  rubric forces concreteness ("name the regime", "quote the language").

This is what makes the reward function tractable to write and audit.

## 3. From moves to tasks

A task is a `.yaml` file in `rubrics/`. It is an instance of one move
family, anchored to a specific point in a specific transcript with a
hand-written gold response and a rubric.

The MVP curriculum (6 tasks, 4 move families):

| Task ID                          | Family | Verifiable? |
|----------------------------------|--------|-------------|
| `t2_cancellation_hypothesis`     | M1     | yes (Q2 KPI) |
| `t2_international_expansion`     | M1     | partial      |
| `t3_growth_vs_earnings`          | M2     | no           |
| `t4_q2_nights_booked`            | M4     | yes (Brier)  |
| `t5_hilton_asset_light`          | M3     | no           |
| `t7_capital_light_playbook`      | M8     | no           |

The annotation pipeline (`src/analyst_rl/annotate.py`) tags every turn
in the transcript with its move type(s); the rubric author picks the
"flagship" moves and writes the YAML. A single 8-page transcript
yields enough flagship moves for ~12–15 hand-written tasks; with LLM-
assisted templatization (perturbation of ticker, quarter, KPI), each
flagship can spawn 5–10 instances. So 1 transcript ≈ 60–150 tasks in
principle. We did not run the templatizer for the MVP.

## 4. The reward function

For each rollout the score is

```
R = α·R_verifiable + β·R_rubric + γ·R_preference + δ·R_format − λ·R_overconfidence
```

| Term            | What it measures                                          | Source                            |
|-----------------|-----------------------------------------------------------|-----------------------------------|
| R_verifiable    | Does the prediction match reality?                        | `data/ground_truth/*.yaml`        |
| R_rubric        | Did the response hit each rubric item (and dodge negatives)? | LLM-as-judge (`gpt-4o-mini`)   |
| R_preference    | Reserved for collected pairwise data (not yet populated)  | —                                 |
| R_format        | Structured sections present? Calibration probability emitted? | Mechanical check                |
| R_overconfidence| Did the model state a probability and miss?               | Brier penalty                     |

Weights live in `rewards.DEFAULT_WEIGHTS` and are tuned per task type:
T2 weights both terms ~equally, T4 weights `R_verifiable` heavily, T3/M3
tasks are nearly all `R_rubric` since they're structural moves with no
verifiable answer.

Why this shape:

- **Verifiable wherever it's possible.** T4 is the most important task
  type for this reason — it lets a small slice of the curriculum be a
  trusted anchor that the rest of the rubric judges can be calibrated
  against.
- **Overconfidence penalty separately.** Without it, the policy learns
  to always claim 90% confidence on whichever side the rubric prefers.
- **Format separately.** Cheap to compute, prevents the policy from
  collapsing to one sentence.

## 5. The judge, and why we trust it

The rubric judge is the load-bearing piece of `R_rubric`. Two
implementations live in `src/analyst_rl/judge.py`:

1. **Keyword judge** (mock) — deterministic regex over each rubric item
   and negative signal. Used for offline tests and local iteration.
2. **LLM judge** — `gpt-4o-mini` with strict JSON-mode output, a
   one-shot example in the system prompt, and per-item boolean+evidence
   structure.

`scripts/validate_judge.py` runs both judges over the canned strong+weak
candidates for every task and reports agreement. Real numbers on the
current curriculum (12 LLM calls, ~3 cents):

| Metric                            | Result        |
|-----------------------------------|---------------|
| Rubric-item agreement             | **68 / 68 (100%)** |
| Negative-signal agreement         | **21 / 26 (80.8%)** |
| Tasks where strong > weak (LLM)   | **6 / 6**     |
| Tasks where strong > weak (kw)    | **6 / 6**     |

All 5 negative-signal disagreements are in the same direction: the LLM
fired a negative that the keyword judge missed. That's the *desired*
failure mode — the keyword judge is slightly soft but not lying, and
the LLM judge is stricter, not noisier. So we can iterate on the
keyword judge against fast local tests and trust that the LLM judge
will give a stricter (not perverse) reward at training time.

## 6. What we actually proved

A live GRPO training run (Qwen2.5-0.5B-Instruct, LoRA r=8, MPS,
K=4 rollouts/step) completed 8 of 30 planned steps against the real
`gpt-4o-mini` judge before the training script hung on an OpenAI
request (no client-side timeout — fixed after the fact in
`src/analyst_rl/llm.py`). What that 8-step run demonstrated:

- The full loop closes: policy → K rollouts on MPS → LLM judge with
  caching → composite reward → GRPO advantage → LoRA update.
- The reward function produces per-rollout variance (std ≈ 0.10–0.15
  across the K rollouts in a step), which is what GRPO needs to extract
  signal.
- Judge latency is not the bottleneck (median 2.1s, max 3.9s); MPS
  generation is (~120s/step for K=4 × 320 tokens).

We did *not* prove the policy learns to be a better analyst, and a
0.5B model on 8 steps with 6 tasks could not. That requires (a) more
tasks, (b) more steps, (c) a base model with enough capacity to host
the moves we're trying to elicit (7B+ at minimum).

## 7. Honest weaknesses

- **Curriculum is small.** 6 tasks, 1 transcript, 1 sector. At
  training scale a policy will memorize the prompts inside ~50 steps.
  Templatization (vary ticker, quarter, KPI; resample the rubric
  weights) is built but not run.
- **Rubrics are hand-authored.** Each task is ~30 minutes of work. To
  reach the scale where memorization isn't a risk, the rubric-author
  pipeline itself needs to be partially LLM-assisted with human review.
- **Verifiable reward exists for only 2 / 6 tasks.** Most tasks are
  judge-dependent. The judge validation above is encouraging, but
  with one judge model and one base policy you can't fully rule out
  shared bias.
- **No held-out eval set yet.** Every task in `rubrics/` is in train.
  Real reporting would require eval-only tasks and probably a
  different transcript.
- **No reward-hacking probes.** The current tests prove strong > weak
  on intended-strong responses. They don't probe known gaming attempts
  ("stuff every keyword the rubric checks for", "assert a probability
  without a mechanism"). Adding 5–10 of these is the next obvious
  hardening step.
- **Single judge model.** A second judge (e.g. claude-3.5-haiku) would
  give a real measure of judge variance, which is the dominant source
  of noise in `R_rubric`.

## 8. What scaling looks like

| Stage     | Curriculum            | Base policy        | Judge          | Compute            | Goal |
|-----------|-----------------------|--------------------|----------------|--------------------|------|
| MVP (today)| 6 tasks, 1 transcript | Qwen 0.5B + LoRA   | gpt-4o-mini    | Free Mac MPS       | Prove loop closes |
| 10×       | ~60 tasks, 5 transcripts, 2 sectors | Qwen 7B + LoRA | gpt-4o-mini + 1 second judge | 1× A100, ~$30 | Per-task reward climbs, eval set holds |
| 100×      | ~600 tasks, 30 transcripts, all-sector | 7–13B full FT or 30B LoRA | judge ensemble of 3 | 8× H100, ~$500–2k | Beats GPT-4-class on held-out analyst tasks |

The interesting work between MVP and 10× is mostly *curriculum and
rubric engineering*, not RL infra: a good rubric author is worth more
than a faster trainer at this stage.

## 9. File map

See `README.md` for the repo layout and how to run each piece.
Highlights:

- `rubrics/*.yaml` — the curriculum.
- `src/analyst_rl/judge.py` — keyword judge + LLM judge.
- `src/analyst_rl/rewards.py` — the composite reward.
- `scripts/demo.py` — score canned strong/weak responses end-to-end.
- `scripts/validate_judge.py` — keyword-vs-LLM agreement.
- `scripts/train_grpo.py` — GRPO + LoRA on MPS.
- `.cache/training_log.jsonl` — partial run from the live training.
