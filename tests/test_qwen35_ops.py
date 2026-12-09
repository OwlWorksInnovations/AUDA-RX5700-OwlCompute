"""Unit checks of the Qwen3.5 GPU ops against NumPy (pass a qwen35 GGUF for the Q5_K check)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import owlcompute as owl  # noqa: E402
from owlcompute import gguf as G  # noqa: E402

rng = np.random.default_rng(0)
ctx = owl.Context()
fails = 0


def check(name, got, want, tol=1e-3):
    global fails
    err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-12))
    ok = err < tol and np.all(np.isfinite(got))
    fails += not ok
    print(f"{'OK ' if ok else 'BAD'} {name:<24} rel err {err:.2e}")


def silu(x):
    return x / (1 + np.exp(-x))


for T in (1, 7):
    C = 768
    x = rng.standard_normal((T, C)).astype(np.float32)
    w = rng.standard_normal((C, 4)).astype(np.float32)
    st = rng.standard_normal((3, C)).astype(np.float32)
    st_t = ctx.tensor((3, C), data=st)
    y = owl.conv1d_silu_(ctx.tensor((T, C), data=x), ctx.tensor((C, 4), data=w), st_t).numpy()
    full = np.concatenate([st, x])
    ref = silu(sum(full[j:j + T] * w[:, j] for j in range(4)))
    check(f"conv1d_silu T={T}", y, ref)
    check(f"conv1d_silu state T={T}", st_t.numpy(), full[-3:])

    nk, nv = 2, 4
    qkv = rng.standard_normal((T, (2 * nk + nv) * 128)).astype(np.float32)
    al = rng.standard_normal((T, nv)).astype(np.float32)
    be = rng.standard_normal((T, nv)).astype(np.float32)
    A = -np.abs(rng.standard_normal(nv)).astype(np.float32)
    dt = rng.standard_normal(nv).astype(np.float32)
    S0 = rng.standard_normal((nv, 128, 128)).astype(np.float32) * 0.1  # [h, v, k]
    S_t = ctx.tensor((nv, 128, 128), data=S0)
    o = owl.deltanet_(ctx.tensor(qkv.shape, data=qkv), ctx.tensor(al.shape, data=al),
                      ctx.tensor(be.shape, data=be), ctx.tensor((nv,), data=A),
                      ctx.tensor((nv,), data=dt), S_t, nk, nv).numpy()
    q = qkv[:, :nk * 128].reshape(T, nk, 128)
    k = qkv[:, nk * 128:2 * nk * 128].reshape(T, nk, 128)
    v = qkv[:, 2 * nk * 128:].reshape(T, nv, 128)
    q = np.repeat(q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6), nv // nk, 1) / np.sqrt(128)
    k = np.repeat(k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6), nv // nk, 1)
    g = A * np.log1p(np.exp(al + dt))
    beta = 1 / (1 + np.exp(-be))
    S = S0.transpose(0, 2, 1).copy()  # [h, k, v]
    ref = np.zeros((T, nv, 128), np.float32)
    for t in range(T):
        S *= np.exp(g[t])[:, None, None]
        mem = np.einsum("hkv,hk->hv", S, k[t])
        S += k[t][:, :, None] * ((v[t] - mem) * beta[t][:, None])[:, None, :]
        ref[t] = np.einsum("hkv,hk->hv", S, q[t])
    check(f"deltanet T={T}", o, ref.reshape(T, -1))
    check(f"deltanet state T={T}", S_t.numpy(), S.transpose(0, 2, 1))

    H = 3
    xo = rng.standard_normal((T, H * 128)).astype(np.float32)
    z = rng.standard_normal((T, H * 128)).astype(np.float32)
    wn = rng.standard_normal(128).astype(np.float32)
    xt = ctx.tensor(xo.shape, data=xo)
    owl.gated_rmsnorm_(xt, ctx.tensor(z.shape, data=z), ctx.tensor((128,), data=wn), 1e-6)
    xr = xo.reshape(T, H, 128)
    ref = (xr / np.sqrt((xr * xr).mean(-1, keepdims=True) + 1e-6) * wn).reshape(T, -1) * silu(z)
    check(f"gated_rmsnorm T={T}", xt.numpy(), ref)

    nh, D = 4, 256
    qg = rng.standard_normal((T, nh * 2 * D)).astype(np.float32)
    qt, gt = owl.qgate_split(ctx.tensor(qg.shape, data=qg), nh, D)
    r = qg.reshape(T, nh, 2 * D)
    check(f"qgate_split q T={T}", qt.numpy(), r[..., :D].reshape(T, -1))
    check(f"qgate_split g T={T}", gt.numpy(), r[..., D:].reshape(T, -1))
    xs = qt.numpy()
    owl.sigmoid_mul_(qt, gt)
    check(f"sigmoid_mul T={T}", qt.numpy(), xs / (1 + np.exp(-gt.numpy())))

    xr_ = rng.standard_normal((T, nh * D)).astype(np.float32)
    rt = ctx.tensor(xr_.shape, data=xr_)
    pos0, rd, theta = 5, 64, 1e7
    owl.rope_pos_(rt, nh, D, pos0, theta, 0, rd)
    ang = (pos0 + np.arange(T))[:, None] * (1.0 / theta ** (np.arange(0, rd, 2) / rd))[None]
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    xx = xr_.reshape(T, nh, D)
    a_, b_ = xx[..., :rd // 2], xx[..., rd // 2:rd]
    ref = np.concatenate([a_ * c - b_ * s, b_ * c + a_ * s, xx[..., rd:]], -1).reshape(T, -1)
    check(f"rope partial T={T}", rt.numpy(), ref)

if len(sys.argv) > 1:
    with G.GGUFFile(sys.argv[1]) as gf:
        for name in ("blk.0.attn_qkv.weight", "blk.0.ssm_alpha.weight", "blk.3.attn_q.weight"):
            info = gf.tensors[name]
            lin = G.GGUFLinear(ctx, gf, name)
            raw = np.frombuffer(gf.raw_bytes(name), dtype=np.uint8)
            dq = {12: G.dequant_row_q4_k, 13: G.dequant_row_q5_k, 8: G.dequant_row_q8_0}[info.ggml_type]
            W = dq(raw).reshape(info.shape)
            for M in (1, 3, 20):
                a = rng.standard_normal((M, info.shape[1])).astype(np.float32)
                check(f"{name.split('.')[2]} t{info.ggml_type} M={M}", lin(ctx.tensor(a.shape, data=a)).numpy(),
                      a @ W.T, 2e-2 if M >= 16 else 5e-3)
print("FAILURES:", fails)
