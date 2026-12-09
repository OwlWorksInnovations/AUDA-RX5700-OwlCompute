"""Time the fp16 GEMM shapes of a packed Qwen2.5-1.5B step (M = tokens in a pack)."""
import sys, time
import numpy as np
import owlcompute as owl

M = int(sys.argv[1]) if len(sys.argv) > 1 else 1700
owl.set_matmul_precision("fp16p")
ctx = owl.Context()
rng = np.random.default_rng(0)
shapes = [  # (name, N, K, trans_b): x[M,K] @ op(W)
    ("q/o fwd", 1536, 1536, True), ("kv fwd", 256, 1536, True),
    ("gate/up fwd", 8960, 1536, True), ("down fwd", 1536, 8960, True),
    ("dx gate/up", 1536, 8960, False), ("dx down", 8960, 1536, False),
    ("head", 151936 // 4, 1536, True)]
tot = 0.0
for name, N, K, tb in shapes:
    x = ctx.tensor((M, K), data=rng.standard_normal((M, K)).astype(np.float32) * 0.1)
    wshape = (N, K) if tb else (K, N)
    w = ctx.tensor(wshape, dtype=np.float16, data=(rng.standard_normal(wshape) * 0.02).astype(np.float16))
    for _ in range(2):
        y = owl.matmul(x, w, trans_b=tb)
    ctx.flush()
    it = 10
    t = time.perf_counter()
    for _ in range(it):
        y = owl.matmul(x, w, trans_b=tb)
    ctx.flush()
    dt = (time.perf_counter() - t) / it
    print(f"{name:12s} M={M} N={N} K={K}: {dt * 1e3:7.3f} ms  {2 * M * N * K / dt / 1e12:5.2f} TFLOP/s")
    del x, w, y
