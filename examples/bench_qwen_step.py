"""Benchmark one Qwen2.5-1.5B training step's pieces with random weights.

Builds a few layers with the real shapes (no checkpoint download needed), then
times forward+backward per layer and the LM head, split into CPU recording time
and wall time. Run with OWL_PROFILE=1 for a per-kernel GPU breakdown.

    python examples/bench_qwen_step.py --layers 4 --T 384 --iters 5
"""
import argparse
import time

import numpy as np

import owlcompute as owl
from owlcompute.qwen import Qwen, QwenConfig, Layer, Linear, LoraAdapter


def build(ctx, n_layers, vocab, rank=16):
    cfg = QwenConfig(hidden=1536, ffn=8960, layers=n_layers, heads=12, kv_heads=2,
                     vocab=vocab, rope_theta=1e6, eps=1e-6, tied=True)
    m = object.__new__(Qwen)
    m.ctx, m.cfg, m.layers = ctx, cfg, []
    m.lora_targets = list(shapes_names := ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    rng = np.random.default_rng(0)

    def w(shape, dtype=np.float16, s=0.02):
        return ctx.tensor(shape, dtype=dtype, data=(rng.standard_normal(shape) * s).astype(dtype))

    def lora(out_f, in_f):
        a = ctx.tensor((rank, in_f), requires_grad=True,
                       data=(rng.standard_normal((rank, in_f)) * in_f ** -0.5).astype(np.float32))
        b = ctx.tensor((out_f, rank), requires_grad=True,
                       data=(rng.standard_normal((out_f, rank)) * 0.01).astype(np.float32))
        return LoraAdapter(a, b, 2.0)

    kvd = cfg.kv_heads * cfg.head_dim
    shapes = {"q_proj": (1536, 1536), "k_proj": (kvd, 1536), "v_proj": (kvd, 1536),
              "o_proj": (1536, 1536), "gate_proj": (8960, 1536), "up_proj": (8960, 1536),
              "down_proj": (1536, 8960)}
    for _ in range(n_layers):
        L = Layer(ln1=ctx.tensor((1536,), data=np.ones(1536, np.float32)),
                  ln2=ctx.tensor((1536,), data=np.ones(1536, np.float32)))
        for n, (o, i) in shapes.items():
            bias = ctx.tensor((o,), data=np.zeros(o, np.float32)) if n in ("q_proj", "k_proj", "v_proj") else None
            L.proj[n] = Linear(w((o, i)), bias, lora(o, i))
        m.layers.append(L)
    m.embed = w((vocab, 1536))
    m.lm_head = m.embed
    m.norm = ctx.tensor((1536,), data=np.ones(1536, np.float32))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--T", type=int, default=384)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--keep-mb", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=1, help="sequences packed per call")
    a = ap.parse_args()
    owl.set_matmul_precision("fp16p")
    ctx = owl.Context()
    m = build(ctx, a.layers, a.vocab)
    rng = np.random.default_rng(1)
    ids = rng.integers(0, a.vocab, a.T).tolist()
    labels = [-100] * (a.T // 2) + ids[a.T // 2:]
    cnt = a.T // 2
    params = m.lora_parameters()
    for it in range(a.iters + 1):
        if it == 1:
            ctx.flush()
            if hasattr(owl, "reset_profile"):
                owl.reset_profile(ctx)
            t0 = time.perf_counter()
            rec = 0.0
        for p in params:
            p.zero_grad()
        tr = time.perf_counter()
        if a.batch > 1:
            loss = m.batch_loss_backward([(ids, labels)] * a.batch, cnt, keep_mb=a.keep_mb)[-1]
        else:
            loss = m.loss_backward(ids, labels, cnt, sync=False, keep_mb=a.keep_mb)
        t_rec = time.perf_counter() - tr
        loss.numpy()
        if it >= 1:
            rec += t_rec
    wall = (time.perf_counter() - t0) / a.iters
    rec /= a.iters
    print(f"{a.layers} layers T={a.T}: {wall * 1000:.1f} ms/step wall, "
          f"{rec * 1000:.1f} ms CPU recording (incl. any blocking), "
          f"{a.T * a.batch / wall:.0f} tok/s; est. 28 layers ~{wall / a.layers * 28 * 1000:.0f} ms (head counted 28/{a.layers}x)")


if __name__ == "__main__":
    main()
