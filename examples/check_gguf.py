"""Verify GGUF quantized matmuls (Q4_K, Q6_K, Q8_0, F16), RoPE-pos, and KV-cache attention
against exact CPU/NumPy references, and measure decode bandwidth on RX 5700."""
import math
import time
import numpy as np

import owlcompute as owl
from owlcompute.gguf import (
    GGML_F16, GGML_Q4_K, GGML_Q6_K, GGML_Q8_0,
    dequant_row_q4_k, dequant_row_q6_k, dequant_row_q8_0,
)

ctx = owl.Context()
rng = np.random.default_rng(123)

def make_q8_0(N, K):
    nb = K // 32
    raw = np.empty((N, nb, 34), dtype=np.uint8)
    scales = (rng.uniform(0.01, 0.2, (N, nb))).astype(np.float16)
    raw[:, :, :2] = scales.view(np.uint8).reshape(N, nb, 2)
    raw[:, :, 2:] = rng.integers(-127, 128, (N, nb, 32), dtype=np.int8).view(np.uint8)
    return raw.reshape(-1)

def make_q4_k(N, K):
    nb = K // 256
    raw = np.empty((N, nb, 144), dtype=np.uint8)
    d = rng.uniform(0.01, 0.1, (N, nb)).astype(np.float16)
    dmin = rng.uniform(0.01, 0.1, (N, nb)).astype(np.float16)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(N, nb, 2)
    raw[:, :, 2:4] = dmin.view(np.uint8).reshape(N, nb, 2)
    raw[:, :, 4:16] = rng.integers(0, 256, (N, nb, 12), dtype=np.uint8)
    raw[:, :, 16:144] = rng.integers(0, 256, (N, nb, 128), dtype=np.uint8)
    return raw.reshape(-1)

def make_q6_k(N, K):
    nb = K // 256
    raw = np.empty((N, nb, 210), dtype=np.uint8)
    raw[:, :, 0:192] = rng.integers(0, 256, (N, nb, 192), dtype=np.uint8)
    raw[:, :, 192:208] = rng.integers(-32, 32, (N, nb, 16), dtype=np.int8).view(np.uint8)
    d = rng.uniform(0.01, 0.1, (N, nb)).astype(np.float16)
    raw[:, :, 208:210] = d.view(np.uint8).reshape(N, nb, 2)
    return raw.reshape(-1)

fail = 0
for name, gtype, maker, deq in [
    ("Q8_0", GGML_Q8_0, make_q8_0, dequant_row_q8_0),
    ("Q4_K", GGML_Q4_K, make_q4_k, dequant_row_q4_k),
    ("Q6_K", GGML_Q6_K, make_q6_k, dequant_row_q6_k),
]:
    for M in (3, 32):
        N, K = 256, 512
        raw = maker(N, K)
        A = rng.standard_normal((M, K)).astype(np.float32) * 0.1
        W_ref = np.stack([deq(raw.reshape(N, -1)[i]) for i in range(N)], axis=0)
        ref = A @ W_ref.T
        a_t = ctx.tensor((M, K), dtype=np.float32, data=A)
        w_t = ctx.tensor((raw.size,), dtype=np.int8, data=raw.view(np.int8))
        got = owl.matmul_gguf(a_t, w_t, N, K, gtype).numpy()
        err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-12))
        tol = 3e-3 if (gtype in (GGML_Q4_K, GGML_Q6_K) or M >= 16) else 1e-5
        ok = err < tol
        fail += not ok
        print(f"{'ok ' if ok else 'FAIL'} {name:5s} matmul (M={M:2d}, N={N}, K={K}): rel_err={err:.2e}")

# F16 vec matmul check
M, N, K = 1, 1536, 1536
A = rng.standard_normal((M, K)).astype(np.float32) * 0.1
W16 = (rng.standard_normal((N, K)) * 0.1).astype(np.float16)
ref = A @ W16.astype(np.float32).T
got = owl.matmul_gguf(ctx.tensor((M, K), data=A), ctx.tensor((N, K), dtype=np.float16, data=W16),
                      N, K, GGML_F16).numpy()
err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-12))
ok = err < 1e-5
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} F16   matvec (M={M}, N={N}, K={K}): rel_err={err:.2e}")

# KV-cache attention check (prefill 12 tokens + decode 1 token at pos 12)
H, KV, D, max_seq = 12, 2, 128, 64
scale = 1.0 / math.sqrt(D)
T_pre = 12
Q_all = rng.standard_normal((T_pre + 1, H, D)).astype(np.float32) * 0.2
K_all = rng.standard_normal((T_pre + 1, KV, D)).astype(np.float32) * 0.2
V_all = rng.standard_normal((T_pre + 1, KV, D)).astype(np.float32) * 0.2
kc = ctx.zeros((max_seq, KV * D), dtype=np.float16)
vc = ctx.zeros((max_seq, KV * D), dtype=np.float16)
# Prefill
owl.kv_cache_write_(ctx.tensor((T_pre, KV * D), data=K_all[:T_pre].reshape(T_pre, -1)),
                    ctx.tensor((T_pre, KV * D), data=V_all[:T_pre].reshape(T_pre, -1)), kc, vc, 0)
o_pre = owl.attn_kv(ctx.tensor((T_pre, H * D), data=Q_all[:T_pre].reshape(T_pre, -1)),
                    kc, vc, H, KV, D, 0, scale).numpy().reshape(T_pre, H, D)
# Decode 1 token at pos = T_pre
owl.kv_cache_write_(ctx.tensor((1, KV * D), data=K_all[T_pre:].reshape(1, -1)),
                    ctx.tensor((1, KV * D), data=V_all[T_pre:].reshape(1, -1)), kc, vc, T_pre)
o_dec = owl.attn_kv(ctx.tensor((1, H * D), data=Q_all[T_pre:].reshape(1, -1)),
                    kc, vc, H, KV, D, T_pre, scale).numpy().reshape(1, H, D)
got_all = np.concatenate([o_pre, o_dec], axis=0)

# Exact CPU causal GQA reference (using exact fp16 K, V stored in cache)
K16 = kc.numpy().astype(np.float32).reshape(max_seq, KV, D)[:T_pre + 1]
V16 = vc.numpy().astype(np.float32).reshape(max_seq, KV, D)[:T_pre + 1]
rep = H // KV
ref_all = np.zeros_like(got_all)
for t in range(T_pre + 1):
    for h in range(H):
        g = h // rep
        sc = (Q_all[t, h] @ K16[:t + 1, g].T) * scale
        sc -= sc.max()
        p = np.exp(sc); p /= p.sum()
        ref_all[t, h] = p @ V16[:t + 1, g]
err = float(np.max(np.abs(got_all - ref_all)) / (np.max(np.abs(ref_all)) + 1e-12))
ok = err < 1e-5
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} attn_kv prefill+decode (H={H}, KV={KV}, D={D}): rel_err={err:.2e}")

# Benchmark Q4_K decode matvec bandwidth on a 7B-scale projection (N=4096, K=4096)
N, K = 4096, 4096
raw = make_q4_k(N, K)
a_t = ctx.tensor((1, K), data=rng.standard_normal((1, K)).astype(np.float32))
w_t = ctx.tensor((raw.size,), dtype=np.int8, data=raw.view(np.int8))
for _ in range(5):
    owl.matmul_gguf(a_t, w_t, N, K, GGML_Q4_K)
ctx.flush()
ts = []
for _ in range(30):
    owl.matmul_gguf(a_t, w_t, N, K, GGML_Q4_K)
    ctx.flush()
    ts.append(ctx.last_gpu_ms)
ms = float(np.median(ts))
gb_s = (raw.size / 1e9) / (ms * 1e-3)
print(f"Q4_K decode matvec (4096x4096, {raw.size/1e6:.2f} MB): {ms:.3f} ms ({gb_s:.1f} GB/s)")

print("all ok" if not fail else f"{fail} FAILED")
raise SystemExit(1 if fail else 0)
