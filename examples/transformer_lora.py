#!/usr/bin/env python3
"""Train a single-head transformer block on the GPU through the Python bindings.

The model is a pre-LayerNorm causal self-attention block plus a GELU FFN, trained
on a deterministic next-token copy task.  Passing ``--lora`` freezes the block and
trains only a low-rank adapter on the output head; ``--qlora`` additionally stores
the frozen head weight as int8 (per-output-row scales) and runs it through the
quantized matmul kernel.

Everything runs on the GPU: there is no NumPy fallback in the model path.  NumPy
is used only to build the initial data and to report the loss/accuracy.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import owlcompute as owl


def init(rng, rows, cols, limit):
    return (rng.uniform(-limit, limit, size=(rows, cols))).astype(np.float32)


def quantize_rows(w):
    """Symmetric per-output-row int8 quantisation, as used by matmul_q8."""
    scale = np.abs(w).max(axis=1, keepdims=True) / 127.0
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale[:, 0].astype(np.float32)


class Transformer:
    def __init__(self, ctx, vocab, model, ffn, seq, batch, seed, train=True):
        self.ctx = ctx
        self.vocab, self.model, self.ffn, self.seq, self.batch = vocab, model, ffn, seq, batch
        rng = np.random.default_rng(seed)
        D, F = model, ffn

        def param(shape, limit, fill=None):
            if fill is not None:
                data = np.full(shape, fill, dtype=np.float32)
            else:
                data = init(rng, *shape, limit)
            return ctx.tensor(shape, dtype=np.float32, data=data, requires_grad=train)

        self.ln1_g = ctx.tensor((D,), dtype=np.float32, data=np.ones(D, np.float32), requires_grad=train)
        self.ln1_b = param((D,), 0.0, 0.0)
        self.wq = param((D, D), np.sqrt(6.0 / D))
        self.bq = param((D,), 0.0, 0.0)
        self.wk = param((D, D), np.sqrt(6.0 / D))
        self.bk = param((D,), 0.0, 0.0)
        self.wv = param((D, D), np.sqrt(6.0 / D))
        self.bv = param((D,), 0.0, 0.0)
        self.wo = param((D, D), np.sqrt(6.0 / D))
        self.bo = param((D,), 0.0, 0.0)
        self.ln2_g = ctx.tensor((D,), dtype=np.float32, data=np.ones(D, np.float32), requires_grad=train)
        self.ln2_b = param((D,), 0.0, 0.0)
        self.w1 = param((F, D), np.sqrt(6.0 / D))
        self.b1 = param((F,), 0.0, 0.0)
        self.w2 = param((D, F), np.sqrt(6.0 / F))
        self.b2 = param((D,), 0.0, 0.0)

    def parameters(self):
        return [self.ln1_g, self.ln1_b, self.wq, self.bq, self.wk, self.bk, self.wv, self.bv,
                self.wo, self.bo, self.ln2_g, self.ln2_b, self.w1, self.b1, self.w2, self.b2]

    def forward(self, x):
        B, T, D = self.batch, self.seq, self.model
        h = owl.layer_norm(x, self.ln1_g, self.ln1_b)
        q = owl.matmul(h, self.wq, trans_b=True).bias_add(self.bq).reshape((B, T, D))
        k = owl.matmul(h, self.wk, trans_b=True).bias_add(self.bk).reshape((B, T, D))
        v = owl.matmul(h, self.wv, trans_b=True).bias_add(self.bv).reshape((B, T, D))
        scores = owl.bmm(q, k, trans_b=True)
        probs = owl.softmax(scores, causal=True, seq=T, scale=1.0 / np.sqrt(D))
        attn = owl.bmm(probs, v).reshape((B * T, D))
        x1 = x + owl.matmul(attn, self.wo, trans_b=True).bias_add(self.bo)
        h2 = owl.layer_norm(x1, self.ln2_g, self.ln2_b)
        f = owl.matmul(h2, self.w1, trans_b=True).bias_add(self.b1).gelu()
        ff = owl.matmul(f, self.w2, trans_b=True).bias_add(self.b2)
        return x1 + ff


class LoraHead:
    """y = x @ W^T + b + alpha/rank * (x @ A^T) @ B^T, base frozen."""

    def __init__(self, ctx, in_dim, out_dim, rank, alpha, seed, quantized):
        self.ctx = ctx
        rng = np.random.default_rng(seed)
        self.a = ctx.tensor((rank, in_dim), dtype=np.float32,
                            data=init(rng, rank, in_dim, 1.0 / np.sqrt(in_dim)),
                            requires_grad=True)
        self.b = ctx.tensor((out_dim, rank), dtype=np.float32,
                            data=np.zeros((out_dim, rank), np.float32), requires_grad=True)
        self.scale = alpha / rank
        self.quantized = quantized
        self.w = None
        self.wq = None
        self.scales = None
        self.bias = None

    def set_base(self, weight, bias):
        if self.quantized:
            q, s = quantize_rows(weight)
            self.wq = self.ctx.tensor(q.shape, dtype=np.int8, data=q)
            self.scales = self.ctx.tensor(s.shape, dtype=np.float32, data=s)
        else:
            self.w = self.ctx.tensor(weight.shape, dtype=np.float32, data=weight)
        self.bias = self.ctx.tensor(bias.shape, dtype=np.float32, data=bias)

    def parameters(self):
        return [self.a, self.b]

    def forward(self, x):
        base = owl.matmul_q8(x, self.wq, self.scales) if self.quantized else owl.matmul(x, self.w, trans_b=True)
        delta = owl.matmul(owl.matmul(x, self.a, trans_b=True), self.b, trans_b=True)
        return (base + delta.scale(self.scale)).bias_add(self.bias)


def copy_task(vocab, batch, seq):
    x = np.zeros((batch * seq, vocab), np.float32)
    y = np.zeros((batch * seq,), np.int32)
    for b in range(batch):
        for t in range(seq):
            tok = (b + t) % vocab
            x[b * seq + t, tok] = 1.0
            y[b * seq + t] = (tok + 1) % vocab
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--vocab", type=int, default=8)
    ap.add_argument("--model", type=int, default=24)
    ap.add_argument("--ffn", type=int, default=48)
    ap.add_argument("--seq", type=int, default=10)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--print-every", type=int, default=50)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--qlora", action="store_true")
    args = ap.parse_args()
    if args.qlora:
        args.lora = True

    ctx = owl.Context()
    mode = "qlora" if args.qlora else ("lora" if args.lora else "full")
    print(f"OwlCompute transformer on {ctx.device_name}  (mode {mode})")

    V, D, B, T = args.vocab, args.model, args.batch, args.seq
    block = Transformer(ctx, V, D, args.ffn, T, B, seed=7, train=not args.lora)

    rng = np.random.default_rng(1234)
    w_in = init(rng, D, V, np.sqrt(6.0 / V))
    b_in = np.zeros(D, np.float32)
    w_out = init(rng, V, D, np.sqrt(6.0 / D))
    b_out = np.zeros(V, np.float32)

    w_in_t = ctx.tensor(w_in.shape, dtype=np.float32, data=w_in, requires_grad=not args.lora)
    b_in_t = ctx.tensor(b_in.shape, dtype=np.float32, data=b_in, requires_grad=not args.lora)

    head = None
    if args.lora:
        head = LoraHead(ctx, D, V, args.rank, args.alpha, seed=99, quantized=args.qlora)
        head.set_base(w_out, b_out)
        params = head.parameters()
    else:
        w_out_t = ctx.tensor(w_out.shape, dtype=np.float32, data=w_out, requires_grad=True)
        b_out_t = ctx.tensor(b_out.shape, dtype=np.float32, data=b_out, requires_grad=True)
        params = block.parameters() + [w_in_t, b_in_t, w_out_t, b_out_t]

    opt_m = [ctx.zeros(p.shape) for p in params]
    opt_v = [ctx.zeros(p.shape) for p in params]

    x_np, y_np = copy_task(V, B, T)
    X = ctx.tensor(x_np.shape, dtype=np.float32, data=x_np)
    Y = ctx.tensor(y_np.shape, dtype=np.int32, data=y_np)

    def forward():
        proj = owl.matmul(X, w_in_t, trans_b=True).bias_add(b_in_t)
        h = block.forward(proj)
        if head is not None:
            return head.forward(h)
        return owl.matmul(h, w_out_t, trans_b=True).bias_add(b_out_t)

    started = time.perf_counter()
    loss_val = float("nan")
    acc = 0.0
    for step in range(1, args.steps + 1):
        for p in params:
            p.zero_grad()
        logits = forward()
        loss = owl.cross_entropy(logits, Y)
        loss.backward()
        for p, mi, vi in zip(params, opt_m, opt_v):
            g = p.grad
            if g is None:
                raise RuntimeError("missing gradient; autograd did not run on the GPU")
            owl.adam_step(p, g, mi, vi, step, args.lr)
        report = step == 1 or step == args.steps or step % args.print_every == 0
        if report:
            loss_val = float(loss.numpy().sum())
            lg = logits.numpy()
            acc = float((lg.argmax(axis=1) == y_np).mean())
            print(f"  step {step:4d}  loss {loss_val:.6f}  acc {acc:.3f}")
        ctx.flush()

    elapsed = time.perf_counter() - started
    tokens = B * T * args.steps
    print(f"  final: loss {loss_val:.6f}  acc {acc:.3f}")
    print(f"  timing: {elapsed / args.steps * 1000:.3f} ms/step, {tokens / elapsed:.0f} tokens/s")


if __name__ == "__main__":
    main()
