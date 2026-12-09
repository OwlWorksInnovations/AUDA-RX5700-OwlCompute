"""Smoke tests for the transformer/LoRA primitives through the Python binding.

Run with:  python examples/check_ops.py
"""
import numpy as np

import owlcompute as owl


def rel_err(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-9))


def main():
    ctx = owl.Context()
    print(f"OwlCompute on {ctx.device_name}")
    rng = np.random.default_rng(0)

    # Layer norm + GELU + softmax forward.
    x = rng.standard_normal((4, 6), dtype=np.float32)
    g = rng.standard_normal(6).astype(np.float32)
    b = rng.standard_normal(6).astype(np.float32)
    tx, tg, tb = (ctx.tensor(t.shape, data=t) for t in (x, g, b))
    y = owl.layer_norm(tx, tg, tb).numpy()
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    want = (x - mean) / np.sqrt(var + 1e-5) * g + b
    print(f"layer_norm max rel err {rel_err(y, want):.2e}")

    gelu_out = owl.gelu(tx).numpy()
    u = 0.7978845608028654 * (x + 0.044715 * x**3)
    want_gelu = 0.5 * x * (1 + np.tanh(u))
    print(f"gelu        max rel err {rel_err(gelu_out, want_gelu):.2e}")

    sm = owl.softmax(tx).numpy()
    e = np.exp(x - x.max(axis=1, keepdims=True))
    want_sm = e / e.sum(axis=1, keepdims=True)
    print(f"softmax     max rel err {rel_err(sm, want_sm):.2e}")

    # Batched matmul with transposed B.
    q = rng.standard_normal((2, 3, 4), dtype=np.float32)
    k = rng.standard_normal((2, 3, 4), dtype=np.float32)
    scores = owl.bmm(ctx.tensor(q.shape, data=q), ctx.tensor(k.shape, data=k),
                     trans_b=True).numpy()
    want_scores = np.einsum("bmd,bnd->bmn", q, k)
    print(f"bmm         max rel err {rel_err(scores, want_scores):.2e}")

    # Transposed matmul autograd.
    a = rng.standard_normal((3, 5), dtype=np.float32)
    w = rng.standard_normal((4, 5), dtype=np.float32)
    ta = ctx.tensor(a.shape, data=a, requires_grad=True)
    tw = ctx.tensor(w.shape, data=w, requires_grad=True)
    out = owl.matmul(ta, tw, trans_b=True).numpy()
    print(f"matmul^T    max rel err {rel_err(out, a @ w.T):.2e}")

    # FP16 round trip and int8 matmul.
    half = ctx.tensor(x.shape, data=x).cast(np.float16)
    back = half.cast(np.float32).numpy()
    print(f"fp16        max rel err {rel_err(back, x):.2e}")

    wq = np.clip(np.round(w / (np.abs(w).max(axis=1, keepdims=True) / 127)), -127, 127).astype(np.int8)
    scales = (np.abs(w).max(axis=1) / 127).astype(np.float32)
    q8 = owl.matmul_q8(ctx.tensor(a.shape, data=a), ctx.tensor(wq.shape, data=wq),
                       ctx.tensor(scales.shape, data=scales)).numpy()
    deq = wq.astype(np.float32) * scales[:, None]
    print(f"int8 matmul max rel err {rel_err(q8, a @ deq.T):.2e}")

    ctx.flush()
    print("ok")


if __name__ == "__main__":
    main()
