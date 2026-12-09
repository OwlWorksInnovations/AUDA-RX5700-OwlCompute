#!/usr/bin/env python3
"""Check the Llama/Qwen building blocks against PyTorch on the CPU.

Each op is run forward, a random upstream gradient is pushed through it
(via a weighted sum + cross-entropy-free trick: loss = sum(out * w) through a
matmul with a ones vector), and outputs and input gradients are compared.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

import owlcompute as owl

ctx = owl.Context()
rng = np.random.default_rng(0)
failures = 0


def rel_err(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def report(name, err, tol):
    global failures
    ok = err <= tol
    failures += 0 if ok else 1
    print(f"  {'ok ' if ok else 'FAIL'} {name:<38} rel err {err:.2e} (tol {tol:.0e})")


def owl_backward(out: owl.Tensor, w: np.ndarray):
    """Backprop gradient w into out: loss = sum(out * W) via mul + sum."""
    flat = out.reshape((1, out.numel)) if len(out.shape) != 2 else out
    wt = ctx.tensor(flat.shape, data=w.reshape(flat.shape).astype(np.float32))
    prod = owl.mul(flat, wt)
    # sum over everything: matmul with a ones column, then CE-free seed via backward().
    ones = ctx.tensor((flat.shape[1], 1), data=np.ones((flat.shape[1], 1), np.float32))
    col = owl.matmul(prod, ones)
    ones_r = ctx.tensor((1, col.shape[0]), data=np.ones((1, col.shape[0]), np.float32))
    owl.matmul(ones_r, col).backward()


def t(x, grad=True):
    return torch.tensor(x, dtype=torch.float64, requires_grad=grad)


# --- RMSNorm -----------------------------------------------------------------
rows, cols = 70, 1536
x = rng.standard_normal((rows, cols)).astype(np.float32) * 3
g = (1 + 0.1 * rng.standard_normal(cols)).astype(np.float32)
w = rng.standard_normal((rows, cols)).astype(np.float32)
X = ctx.tensor(x.shape, data=x, requires_grad=True)
G = ctx.tensor(g.shape, data=g)
Y = owl.rms_norm(X, G, 1e-6)
owl_backward(Y, w)
tx = t(x)
ty = tx * torch.rsqrt(tx.pow(2).mean(-1, keepdim=True) + 1e-6) * t(g, False)
(ty * t(w, False)).sum().backward()
print("RMSNorm")
report("forward", rel_err(Y.numpy(), ty.detach().numpy()), 1e-5)
report("dx", rel_err(X.grad.numpy(), tx.grad.numpy()), 1e-4)

# --- RoPE --------------------------------------------------------------------
batch, seq, heads, dim, theta = 2, 37, 3, 128, 1_000_000.0
x = rng.standard_normal((batch * seq, heads * dim)).astype(np.float32)
w = rng.standard_normal(x.shape).astype(np.float32)
X = ctx.tensor(x.shape, data=x, requires_grad=True)
Y = owl.rope(X, heads, dim, seq, theta)
owl_backward(Y, w)
inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
pos = torch.arange(seq, dtype=torch.float64).repeat(batch)
ang = torch.outer(pos, inv)
cos = torch.cat([ang.cos(), ang.cos()], -1)[:, None, :]
sin = torch.cat([ang.sin(), ang.sin()], -1)[:, None, :]
tx = t(x)
xv = tx.view(batch * seq, heads, dim)
rot = torch.cat([-xv[..., dim // 2:], xv[..., : dim // 2]], -1)
ty = (xv * cos + rot * sin).reshape(batch * seq, heads * dim)
(ty * t(w, False)).sum().backward()
print("RoPE")
report("forward", rel_err(Y.numpy(), ty.detach().numpy()), 2e-5)
report("dx", rel_err(X.grad.numpy(), tx.grad.numpy()), 2e-5)

# --- SiLU gate ---------------------------------------------------------------
gx = rng.standard_normal((50, 300)).astype(np.float32) * 3
ux = rng.standard_normal((50, 300)).astype(np.float32)
w = rng.standard_normal(gx.shape).astype(np.float32)
Gt = ctx.tensor(gx.shape, data=gx, requires_grad=True)
Ut = ctx.tensor(ux.shape, data=ux, requires_grad=True)
Y = owl.silu_mul(Gt, Ut)
owl_backward(Y, w)
tg, tu = t(gx), t(ux)
ty = torch.nn.functional.silu(tg) * tu
(ty * t(w, False)).sum().backward()
print("SiLU gate")
report("forward", rel_err(Y.numpy(), ty.detach().numpy()), 1e-5)
report("dg", rel_err(Gt.grad.numpy(), tg.grad.numpy()), 1e-5)
report("du", rel_err(Ut.grad.numpy(), tu.grad.numpy()), 1e-5)

# --- Grouped-query attention (split, rope-free) -------------------------------
batch, seq, hq, hkv, dim = 2, 40, 12, 2, 64
rep = hq // hkv
q = rng.standard_normal((batch * seq, hq * dim)).astype(np.float32)
k = rng.standard_normal((batch * seq, hkv * dim)).astype(np.float32)
v = rng.standard_normal((batch * seq, hkv * dim)).astype(np.float32)
w = rng.standard_normal((batch * seq, hq * dim)).astype(np.float32)
Q = ctx.tensor(q.shape, data=q, requires_grad=True)
K = ctx.tensor(k.shape, data=k, requires_grad=True)
V = ctx.tensor(v.shape, data=v, requires_grad=True)
qs = owl.heads_split(Q, batch, seq, hq, dim)
ks = owl.heads_split(K, batch, seq, hkv, dim, rep)
vs = owl.heads_split(V, batch, seq, hkv, dim, rep)
scores = owl.bmm(qs, ks, trans_b=True)
probs = owl.reshape(owl.softmax(owl.reshape(scores, (batch * hq * seq, seq)), causal=True,
                                seq=seq, scale=dim ** -0.5), (batch * hq, seq, seq))
ctx_heads = owl.bmm(probs, vs)
Y = owl.heads_merge(ctx_heads, batch, seq, hq, dim)
owl_backward(Y, w)
tq, tk, tv = t(q), t(k), t(v)
qh = tq.view(batch, seq, hq, dim).transpose(1, 2)
kh = tk.view(batch, seq, hkv, dim).transpose(1, 2).repeat_interleave(rep, 1)
vh = tv.view(batch, seq, hkv, dim).transpose(1, 2).repeat_interleave(rep, 1)
att = (qh @ kh.transpose(-1, -2)) * dim ** -0.5
mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1)
att = att.masked_fill(mask, float("-inf")).softmax(-1)
ty = (att @ vh).transpose(1, 2).reshape(batch * seq, hq * dim)
(ty * t(w, False)).sum().backward()
print("GQA attention (12 q heads, 2 kv heads)")
report("forward", rel_err(Y.numpy(), ty.detach().numpy()), 1e-4)
report("dq", rel_err(Q.grad.numpy(), tq.grad.numpy()), 1e-3)
report("dk", rel_err(K.grad.numpy(), tk.grad.numpy()), 1e-3)
report("dv", rel_err(V.grad.numpy(), tv.grad.numpy()), 1e-3)

# --- LoRA: skinny x A^T, fused lora_add ---------------------------------------
print("LoRA path (skinny + small-K kernels)")
for (M, K, N, r) in [(382, 1536, 1536, 16), (77, 8960, 1536, 16), (300, 1536, 256, 8)]:
    x = rng.standard_normal((M, K)).astype(np.float32)
    y0 = rng.standard_normal((M, N)).astype(np.float32)
    a = (rng.standard_normal((r, K)) / np.sqrt(K)).astype(np.float32)
    b = (rng.standard_normal((N, r)) * 0.1).astype(np.float32)
    w = rng.standard_normal((M, N)).astype(np.float32)
    X = ctx.tensor(x.shape, data=x, requires_grad=True)
    Y0 = ctx.tensor(y0.shape, data=y0, requires_grad=True)
    A = ctx.tensor(a.shape, data=a, requires_grad=True)
    B = ctx.tensor(b.shape, data=b, requires_grad=True)
    out = owl.lora_add(Y0, owl.matmul(X, A, trans_b=True), B, 2.0)
    owl_backward(out, w)
    tx, ty0, ta, tb = t(x), t(y0), t(a), t(b)
    tout = ty0 + 2.0 * (tx @ ta.T) @ tb.T
    (tout * t(w, False)).sum().backward()
    tag = f"{M}x{K}->{N} r{r}"
    report(f"forward {tag}", rel_err(out.numpy(), tout.detach().numpy()), 1e-5)
    for nm, o_, r_ in [("dx", X, tx), ("dy", Y0, ty0), ("dA", A, ta), ("dB", B, tb)]:
        report(f"{nm} {tag}", rel_err(o_.grad.numpy(), r_.grad.numpy()), 1e-4)

# --- FP16 frozen weight matmul + embedding + masked CE -----------------------
vocab, d, n = 1000, 256, 300
table = (rng.standard_normal((vocab, d)) * 0.05).astype(np.float16)
ids = rng.integers(0, vocab, n).astype(np.int32)
labels = rng.integers(0, vocab, n).astype(np.int32)
labels[::3] = -1
T16 = ctx.tensor(table.shape, dtype=np.float16, data=table)
I = ctx.tensor(ids.shape, dtype=np.int32, data=ids)
L = ctx.tensor(labels.shape, dtype=np.int32, data=labels)
E = owl.embedding(T16, I)
print("Embedding / FP16 weight matmul / masked cross entropy")
report("embedding", rel_err(E.numpy(), table.astype(np.float32)[ids]), 0)
h = rng.standard_normal((n, d)).astype(np.float32)
H = ctx.tensor(h.shape, data=h, requires_grad=True)
logits = owl.matmul(H, T16, trans_b=True)
loss = owl.cross_entropy_masked(logits, L, int((labels >= 0).sum()))
loss.backward()
th = t(h)
tl = th @ torch.tensor(table.astype(np.float64)).T
tloss = torch.nn.functional.cross_entropy(tl, torch.tensor(labels, dtype=torch.long),
                                          ignore_index=-1)
tloss.backward()
report("logits (fp16 weight)", rel_err(logits.numpy(), tl.detach().numpy()), 3e-3)
report("loss", abs(float(loss.numpy().sum()) - tloss.item()) / tloss.item(), 1e-3)
report("dh", rel_err(H.grad.numpy(), th.grad.numpy()), 5e-3)

print("all ok" if failures == 0 else f"{failures} FAILED")
sys.exit(1 if failures else 0)
