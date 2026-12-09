"""Mixed-precision matmul through the Python binding.

Checks that FP16 modes match NumPy (forward and both gradients, including
small gradients that rely on loss scaling) and times FP32 vs "fp16p".

Run with:  python examples/check_mixed.py
"""
import numpy as np

import owlcompute as owl


def rel_err(got, want):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    return float(np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-30))


def forward_backward(ctx, a, b, s):
    ta = ctx.tensor(a.shape, data=a, requires_grad=True)
    tb = ctx.tensor(b.shape, data=b, requires_grad=True)
    ts = ctx.tensor(s.shape, data=s)
    c = owl.matmul(ta, tb)
    # backward() seeds ones, so d(c * s)/dc = s: a non-uniform, tiny gradient.
    owl.mul(c, ts).backward()
    return c.numpy(), ta.grad.numpy(), tb.grad.numpy()


def time_matmul(ctx, n, iters=20, warmup=10):
    rng = np.random.default_rng(1)
    a = ctx.tensor((n, n), data=rng.uniform(-0.5, 0.5, (n, n)).astype(np.float32))
    b = ctx.tensor((n, n), data=rng.uniform(-0.5, 0.5, (n, n)).astype(np.float32))
    times = []
    for i in range(warmup + iters):
        owl.matmul(a, b)
        ctx.flush()
        if i >= warmup:
            times.append(ctx.last_gpu_ms)
    ms = float(np.median(times))
    return ms, 2.0 * n ** 3 / (ms * 1e6)


def train_step_ms(ctx, precision, cache, frozen, steps=20, warmup=8):
    """Median GPU ms of one step of a 2-layer block: X W1 -> GELU -> W2, loss
    seeded by a fixed tensor, backward, Adam. With frozen=True the weights are
    fixed (LoRA/QLoRA-style base) and only the input gets a gradient."""
    rng = np.random.default_rng(2)
    B, D, H = 1024, 1024, 2048
    x = ctx.tensor((B, D), data=rng.uniform(-1, 1, (B, D)).astype(np.float32),
                   requires_grad=frozen)
    w1 = ctx.tensor((D, H), data=(rng.standard_normal((D, H)) * 0.03).astype(np.float32),
                    requires_grad=not frozen)
    w2 = ctx.tensor((H, D), data=(rng.standard_normal((H, D)) * 0.03).astype(np.float32),
                    requires_grad=not frozen)
    seed = ctx.tensor((B, D), data=(rng.uniform(-1, 1, (B, D)) * 1e-3).astype(np.float32))
    state = [(w, ctx.tensor(w.shape), ctx.tensor(w.shape)) for w in (w1, w2)]
    for _, m, v in state:
        m.fill(0.0)
        v.fill(0.0)
    owl.set_fp16_weight_cache(cache)
    times = []
    with owl.matmul_precision_scope(precision):
        for step in range(1, warmup + steps + 1):
            for w in (w1, w2, x):
                if w.requires_grad:
                    w.zero_grad()
            y = owl.matmul(owl.gelu(owl.matmul(x, w1)), w2)
            owl.mul(y, seed).backward()
            if not frozen:
                for w, m, v in state:
                    owl.adam_step(w, w.grad, m, v, step, 1e-3)
            ctx.flush()
            if step > warmup:
                times.append(ctx.last_gpu_ms)
    owl.set_fp16_weight_cache(True)
    return float(np.median(times))


def main():
    ctx = owl.Context()
    print(f"OwlCompute on {ctx.device_name}")
    print(f"defaults: variant={owl.matmul_variant()} precision={owl.matmul_precision()}")

    rng = np.random.default_rng(0)
    M, K, N = 384, 320, 384  # large enough that forward, dA and dB all use FP16
    a = rng.uniform(-1, 1, (M, K)).astype(np.float32)
    b = rng.uniform(-1, 1, (K, N)).astype(np.float32)
    s = (rng.uniform(-1, 1, (M, N)) * 1e-5).astype(np.float32)
    want = (a @ b, s @ b.T, a.T @ s)

    ok = True
    for precision in ("fp32", "fp16", "fp16p"):
        with owl.matmul_precision_scope(precision):
            got = forward_backward(ctx, a, b, s)
        errs = [rel_err(g, w) for g, w in zip(got, want)]
        limit = 1e-5 if precision == "fp32" else 5e-3
        passed = all(e < limit for e in errs)
        ok &= passed
        print(f"{precision:6s} rel err  C {errs[0]:.1e}  dA {errs[1]:.1e}  dB {errs[2]:.1e}"
              f"  {'ok' if passed else 'FAIL'}")
    assert owl.matmul_precision() == "fp32", "scope did not restore precision"

    try:
        owl.set_matmul_precision("fp8")
        ok = False
        print("FAIL: invalid precision accepted")
    except RuntimeError as e:
        print(f"invalid precision rejected: {e}")

    for n in (1024, 2048):
        line = f"{n}x{n}:"
        for precision in ("fp32", "fp16p"):
            with owl.matmul_precision_scope(precision):
                ms, gflops = time_matmul(ctx, n)
            line += f"  {precision} {ms:.3f} ms ({gflops:.0f} GFLOP/s)"
        print(line)

    print("2-layer block step (B=1024, D=1024, H=2048), median GPU ms:")
    for frozen in (False, True):
        label = "frozen weights (LoRA-style base)" if frozen else "full training + Adam"
        fp32 = train_step_ms(ctx, "fp32", True, frozen)
        nocache = train_step_ms(ctx, "fp16p", False, frozen)
        cached = train_step_ms(ctx, "fp16p", True, frozen)
        print(f"  {label:34s} fp32 {fp32:.3f}  fp16p no-cache {nocache:.3f}"
              f"  fp16p cached {cached:.3f}  ({fp32 / cached:.2f}x vs fp32)")

    print("ok" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
