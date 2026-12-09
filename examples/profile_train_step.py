"""Time real Qwen LoRA training steps (real weights, real batches) on the GPU.

Runs the same step as train_qwen_lora.py (packed forward/backward, grad clip,
AdamW) on the first batches of epoch 1, after one warm-up step. With
OWL_PROFILE=1 the per-kernel GPU profile of the timed steps prints at exit.

    python examples/profile_train_step.py --steps 4
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

import owlcompute as owl
from owlcompute.qwen import Qwen, count_targets, plan_packs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_qwen_lora import DATA, clip_grads, encode, read  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pack", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--keep-mb", type=float, default=2048,
                    help="activation memory (MiB) that skips backward recompute")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    train = [encode(tok, r, 1024) for r in read(DATA / "train.jsonl")]
    owl.set_matmul_precision("fp16p")
    ctx = owl.Context()
    model = Qwen(ctx, a.model, verbose=False)
    params = model.add_lora(rank=16, alpha=32, seed=a.seed)
    m = [ctx.zeros(p.shape) for p in params]
    v = [ctx.zeros(p.shape) for p in params]
    order = list(range(len(train)))
    random.Random(a.seed).shuffle(order)

    def step(s):
        batch = [train[i] for i in order[s * a.batch:(s + 1) * a.batch]]
        count = sum(count_targets(lab) for _, lab in batch)
        for p in params:
            p.zero_grad()
        if model.fused:
            packs = plan_packs(batch, a.pack)
        else:
            srt = sorted(batch, key=lambda x: len(x[0]))
            packs = [srt[j:j + a.pack] for j in range(0, len(srt), a.pack)]
        losses = []
        for pk in packs:
            losses += model.batch_loss_backward(pk, count, keep_mb=a.keep_mb)
        loss = sum(float(l.numpy().sum()) for l in losses)
        coef, _ = clip_grads(params, 1.0)
        for p, mi, vi in zip(params, m, v):
            owl.adam_step(p, p.grad, mi, vi, s + 1, 1e-5, gscale=coef)
        ctx.flush()
        return loss, sum(len(ids) for ids, _ in batch)

    step(0)
    ctx.reset_profile()
    t0 = time.perf_counter()
    toks = 0
    for s in range(1, a.steps + 1):
        loss, n = step(s)
        toks += n
        print(f"step {s}: loss {loss:.4f}", flush=True)
    wall = time.perf_counter() - t0
    alloc, pooled = ctx.memory()
    print(f"{a.steps} steps: {wall / a.steps * 1000:.0f} ms/step, {toks / wall:.0f} tok/s "
          f"(pack {a.pack}); device memory held {alloc / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
