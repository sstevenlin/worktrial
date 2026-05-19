"""GRPO smoke training: Qwen2.5-0.5B-Instruct + LoRA on MPS.

The goal is NOT to produce a useful model. It is to prove the reward
function induces gradient signal that meaningfully moves the policy on
our six tasks.

Run:
    # Smoke test (3 steps, ~3 minutes wall time)
    python scripts/train_grpo.py --smoke

    # Real run (50 steps, ~25-45 minutes wall time on M-series)
    python scripts/train_grpo.py --steps 50

Per-step rewards are appended to .cache/training_log.jsonl so the run can
be analyzed without TensorBoard.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyst_rl.llm import LLMClient
from analyst_rl.rewards import reward as compute_scalar_reward
from analyst_rl.tasks.base import load_tasks_from_dir


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = ROOT / ".cache" / "llm"
LOG_PATH = ROOT / ".cache" / "training_log.jsonl"
CKPT_DIR = ROOT / ".cache" / "checkpoints"


def main(steps: int, k: int, smoke: bool):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[setup] device={device} steps={steps} K={k} smoke={smoke}")

    tasks = load_tasks_from_dir(ROOT / "rubrics")
    tasks_by_id = {t.task_id: t for t in tasks}
    print(f"[setup] {len(tasks)} tasks loaded")

    # Judge. Default to gpt-4o-mini with cache. ANALYST_RL_MOCK=1 → keyword judge.
    judge = LLMClient(
        model=os.getenv("ANALYST_RL_MODEL", "gpt-4o-mini"),
        mock=os.getenv("ANALYST_RL_MOCK", "0") == "1",
        cache_dir=CACHE_DIR,
    )
    print(f"[setup] judge: model={judge.model} mock={judge.mock}")

    # Cycle the 6 tasks enough times to cover the requested step count.
    # GRPO will sample one prompt per step and generate K rollouts.
    base = [{"prompt": t.full_prompt(), "task_id": t.task_id} for t in tasks]
    if smoke:
        base = base[:2]
    needed = steps * 4  # generous oversample
    cycled = (base * ((needed // len(base)) + 1))[:needed]
    dataset = Dataset.from_list(cycled)
    print(f"[setup] dataset: {len(dataset)} examples cycling {len(base)} tasks")

    # Per-call reward logger. Keep the file handle open across rollouts and
    # flush after each row so a hang / kill still leaves valid JSONL.
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.unlink(missing_ok=True)
    log_file = LOG_PATH.open("a", buffering=1)  # line-buffered
    rollout_n = 0

    def reward_fn(prompts, completions, task_id, **kwargs):
        nonlocal rollout_n
        rewards = []
        for completion, tid in zip(completions, task_id):
            rollout_n += 1
            t0 = time.time()
            r = compute_scalar_reward(tasks_by_id[tid], completion, judge, fixture_root=ROOT)
            rewards.append(r)
            log_file.write(json.dumps({
                "rollout": rollout_n,
                "task_id": tid,
                "reward": r,
                "completion_chars": len(completion),
                "judge_ms": int((time.time() - t0) * 1000),
            }) + "\n")
            log_file.flush()
        return rewards

    print("[setup] loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # MPS-friendly config:
    #   - use_vllm=False (vLLM unsupported on Mac)
    #   - bf16=False/fp16=False (MPS bf16 support is partial)
    #   - generation_batch_size = num_generations so one prompt × K rollouts per step
    config = GRPOConfig(
        output_dir=str(CKPT_DIR),
        max_steps=steps,
        num_generations=k,
        per_device_train_batch_size=k,   # one prompt × K rollouts per step
        steps_per_generation=1,          # fresh rollouts every step → cleaner per-task tracking
        max_completion_length=320,
        learning_rate=5e-6,
        temperature=0.9,
        logging_steps=1,
        save_steps=10_000,            # disable checkpoint writes for the smoke
        use_vllm=False,
        bf16=False,
        fp16=False,
        report_to="none",
        log_completions=False,
        gradient_checkpointing=False,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=config,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    print(f"[train] starting {steps} steps...")
    t_start = time.time()
    try:
        trainer.train()
    finally:
        log_file.close()
    elapsed = time.time() - t_start
    print(f"[train] done in {elapsed:.0f}s ({elapsed/max(1,steps):.1f}s/step)")

    # Post-training analysis.
    print(f"\n[results] reading {LOG_PATH}")
    rows = [json.loads(l) for l in LOG_PATH.open()]
    if not rows:
        print("[results] no rollouts logged — something went wrong")
        return

    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r["reward"])

    print(f"\nper-task reward over {len(rows)} rollouts:")
    print(f"  {'task_id':32s} {'n':>4s} {'mean':>8s} {'first':>8s} {'last':>8s} {'Δ':>8s}")
    for tid, vals in sorted(by_task.items()):
        n = len(vals)
        first = sum(vals[:max(1, n // 3)]) / max(1, n // 3)
        last = sum(vals[-max(1, n // 3):]) / max(1, n // 3)
        print(f"  {tid:32s} {n:>4d} {sum(vals)/n:>+8.3f} {first:>+8.3f} {last:>+8.3f} {last - first:>+8.3f}")

    n = len(rows)
    if n >= 8:
        h = n // 2
        first_half = sum(r["reward"] for r in rows[:h]) / h
        second_half = sum(r["reward"] for r in rows[h:]) / (n - h)
        delta = second_half - first_half
        print()
        print(f"  overall first-half mean : {first_half:+.3f}")
        print(f"  overall second-half mean: {second_half:+.3f}")
        print(f"  Δ = {delta:+.3f}  {'✓ reward climbed' if delta > 0.02 else ('— flat' if abs(delta) <= 0.02 else '✗ reward dropped')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="3 steps, 2 tasks — for wiring check")
    args = p.parse_args()
    if args.smoke:
        args.steps = 3
    main(args.steps, args.k, args.smoke)
