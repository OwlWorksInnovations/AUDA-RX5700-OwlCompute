#!/usr/bin/env python3
"""LoRA fine-tune of a Qwen2/Qwen2.5 chat model on the RX 5700 with OwlCompute.

Same recipe as the Frostvale gpu_kit/train_cuda.py: LoRA r=16, alpha=32 on
q/k/v/o/gate/up/down, AdamW lr 2e-4 (no weight decay), cosine schedule with
warmup, grad-norm clip 1.0, batch 8, 3 epochs, loss on the reply only, keep
the best epoch by validation loss. Differences: no LoRA dropout, and a batch
is 8 single-sequence passes with accumulated gradients (same loss and
gradient as one padded batch of 8).

The adapter is written in PEFT format (load with peft.PeftModel, convert with
llama.cpp's convert_lora_to_gguf.py).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

import owlcompute as owl
from owlcompute.eval_lora import evaluate_rows, format_report, infer_fields, load_jsonl
from owlcompute.grammar import GrammarConstraint, load_grammar
from owlcompute.qwen import Qwen, count_targets, plan_packs

DATA = Path(__file__).resolve().parents[2] / "vulkan-voxel-skyrimlike/tools/dialogue_data/out"


def read(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ids_of(x):
    return list(x["input_ids"]) if not isinstance(x, list) else x


def encode(tok, row, max_len):
    msgs = row["messages"]
    prompt = ids_of(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
    full = ids_of(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
    assert full[:len(prompt)] == prompt, "chat template changed the prompt prefix"
    assert len(full) <= max_len, f"example has {len(full)} tokens"
    return full, [-100] * len(prompt) + full[len(prompt):]


def val_loss(model, data, pack=4):
    """Token-weighted mean over the set (what a batched HF eval gives per batch)."""
    rows = sorted((r for r in data if count_targets(r[1])), key=lambda r: len(r[0]))
    n = sum(count_targets(lab) for _, lab in rows)
    if pack <= 1:
        tot = sum(model.loss(ids, lab, 1) for ids, lab in rows)
    else:
        tot = sum(model.batch_loss(rows[j:j + pack], 1) for j in range(0, len(rows), pack))
    return tot / max(n, 1)


def samples(model, tok, rows, max_new):
    out = []
    for r in rows:
        prompt = ids_of(tok.apply_chat_template(r["messages"][:-1], tokenize=True,
                                                add_generation_prompt=True))
        gen = model.generate(prompt, max_new, stop=[tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")])
        out.append({"player": r["messages"][-2]["content"], "expected": r["messages"][-1]["content"],
                    "got": tok.decode(gen, skip_special_tokens=True)})
    return out


def clip_grads(params, max_norm):
    """Global-norm clip: returns (coef, norm). The optimizer multiplies the
    gradients by coef (adam_step gscale), so nothing is rescaled here. The
    norm is one GPU reduction and one download for the whole set."""
    total = math.sqrt(owl.sum_squares([p.grad for p in params]))
    coef = max_norm / (total + 1e-6) if total > max_norm else 1.0
    return coef, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=Path("adapter_owl"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--samples", type=int, default=0,
                    help="challenge rows to generate replies for before/after (slow: no KV cache)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--precision", default="fp16p")
    ap.add_argument("--pack", type=int, default=4,
                    help="sequences run together as one padded batch (1 = one at a time)")
    ap.add_argument("--keep-mb", type=float, default=2600.0,
                    help="activation memory (MiB) for layers that skip the checkpoint recompute")
    ap.add_argument("--eval-data", type=Path, default=None,
                    help="optional JSONL eval set evaluated at the end of each epoch (KV cache)")
    ap.add_argument("--eval-fields", default="",
                    help="comma-separated JSON fields to score for --eval-data")
    ap.add_argument("--eval-grammar", default=None,
                    help="optional .gbnf path or 'json' during --eval-data generation")
    ap.add_argument("--eval-max-tokens", type=int, default=96)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--select-by", default="auto", choices=["auto", "accuracy", "loss"],
                    help="checkpoint selection criterion (default: accuracy when --eval-data is set, else loss)")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    train = [encode(tok, r, a.max_len) for r in read(a.data / "train.jsonl")]
    val = [encode(tok, r, a.max_len) for r in read(a.data / "val.jsonl")]
    challenge = read(a.data / "challenge.jsonl")[: a.samples] if a.samples and (a.data / "challenge.jsonl").exists() else []

    owl.set_matmul_precision(a.precision)
    ctx = owl.Context()
    print(f"gpu: {ctx.device_name}  train: {len(train)}  val: {len(val)}  challenge: {len(challenge)}", flush=True)
    model = Qwen(ctx, a.model)
    params = model.add_lora(rank=a.rank, alpha=a.rank * 2, seed=a.seed)
    n_params = sum(p.numel for p in params)
    print(f"trainable params: {n_params:,} ({len(params)} tensors)", flush=True)
    m = [ctx.zeros(p.shape) for p in params]
    v = [ctx.zeros(p.shape) for p in params]

    t0 = time.time()
    before = val_loss(model, val, a.pack)
    print(f"val loss before: {before:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    if challenge:
        (a.out / "challenge_before.json").write_text(json.dumps(samples(model, tok, challenge, 80), indent=2), encoding="utf-8")

    steps_per_epoch = math.ceil(len(train) / a.batch)
    total_steps = steps_per_epoch * a.epochs
    warmup = max(1, steps_per_epoch // 3)

    def lr_at(s):  # transformers.get_cosine_schedule_with_warmup
        if s < warmup:
            return a.lr * s / warmup
        prog = (s - warmup) / max(1, total_steps - warmup)
        return a.lr * max(0.0, 0.5 * (1.0 + math.cos(math.pi * prog)))

    eval_rows_data = load_jsonl(a.eval_data) if a.eval_data else []
    if a.eval_limit > 0:
        eval_rows_data = eval_rows_data[:a.eval_limit]
    eval_fields = (
        [f.strip() for f in a.eval_fields.split(",") if f.strip()]
        if a.eval_fields else (infer_fields(eval_rows_data) if eval_rows_data else [])
    )
    select_by = ("accuracy" if eval_rows_data else "loss") if a.select_by == "auto" else a.select_by
    eval_stops = [x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
                  if isinstance(x, int) and x >= 0]
    eval_grammar = load_grammar(a.eval_grammar) if a.eval_grammar else None
    eval_constraint = (
        GrammarConstraint(eval_grammar, tok, model.cfg.vocab, eval_stops)
        if eval_grammar is not None else None
    )

    def run_epoch_eval(tag: str):
        sel = (lambda lg, out_ids: eval_constraint.select_token(lg, out_ids)) if eval_constraint else None
        rep = evaluate_rows(
            lambda pids: model.generate_kv(pids, a.eval_max_tokens, stop=eval_stops, select_token=sel),
            tok, eval_rows_data, eval_fields, constraint=eval_constraint,
        )
        print(format_report(rep, title=f"eval {tag}"), flush=True)
        return rep

    t0 = time.time()
    best = before
    best_acc = -1.0
    if eval_rows_data:
        best_acc = run_epoch_eval("before").mean_field_accuracy
    step = 0
    tokens = 0
    for ep in range(a.epochs):
        order = list(range(len(train)))
        random.Random(a.seed + ep).shuffle(order)
        for s in range(steps_per_epoch):
            batch = [train[i] for i in order[s * a.batch:(s + 1) * a.batch]]
            count = sum(count_targets(lab) for _, lab in batch)
            for p in params:
                p.zero_grad()
            losses = []
            if a.pack > 1:
                if model.fused:
                    # Packs that share prompts (fewer rows, fuller GEMM tiles).
                    packs = plan_packs(batch, a.pack)
                else:
                    # Similar lengths together keep padding low.
                    srt = sorted(batch, key=lambda x: len(x[0]))
                    packs = [srt[j:j + a.pack] for j in range(0, len(srt), a.pack)]
                for pk in packs:
                    losses += model.batch_loss_backward(pk, count, keep_mb=a.keep_mb)
                tokens += sum(len(ids) for ids, _ in batch)
            else:
                for ids, lab in batch:
                    losses.append(model.loss_backward(ids, lab, count, sync=False,
                                                      keep_mb=a.keep_mb))
                    tokens += len(ids)
            loss = sum(float(l.numpy().sum()) for l in losses)
            coef, gnorm = clip_grads(params, 1.0)
            lr = lr_at(step)
            for p, mi, vi in zip(params, m, v):
                owl.adam_step(p, p.grad, mi, vi, step + 1, lr, gscale=coef)
            ctx.flush()
            step += 1
            if s % 10 == 0 or s == steps_per_epoch - 1:
                el = time.time() - t0
                print(f"epoch {ep + 1} step {s + 1}/{steps_per_epoch} loss {loss:.4f} "
                      f"gnorm {gnorm:.2f} lr {lr:.2e}  {tokens / el:.0f} tok/s", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        vl = val_loss(model, val, a.pack)
        print(f"val loss after epoch {ep + 1}: {vl:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        ep_acc = None
        if eval_rows_data:
            ep_acc = run_epoch_eval(f"epoch {ep + 1}").mean_field_accuracy
        save_now = (ep_acc is not None and ep_acc > best_acc) if select_by == "accuracy" else (vl < best)
        if vl < best:
            best = vl
        if ep_acc is not None and ep_acc > best_acc:
            best_acc = ep_acc
        if save_now:
            model.save_lora(a.out)
            tok.save_pretrained(str(a.out))
            print(f"  saved (best {select_by} so far)", flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    if challenge:
        (a.out / "challenge_after.json").write_text(json.dumps(samples(model, tok, challenge, 80), indent=2), encoding="utf-8")
    print(f"done: val loss {before:.4f} -> best {best:.4f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
