"""Fused Qwen layers (owl.QwenLayer) vs. the autograd reference path.

Builds a random 2-layer model with the real Qwen2.5-1.5B shapes, runs a packed
batch through the separate-projection autograd path, converts the same model
to fused layers (Qwen.fuse) and compares losses and every adapter gradient.
Also checks that stored gate/up activations and single-sequence calls give
the same gradients.

    python examples/check_fused_layer.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, "examples")
import owlcompute as owl  # noqa: E402
import owlcompute.qwen as qw  # noqa: E402
from bench_qwen_step import build  # noqa: E402

owl.set_matmul_precision("fp16p")
ctx = owl.Context()
m = build(ctx, 2, 32000)
rng = np.random.default_rng(3)
seqs = []
for T in (300, 361, 333, 290):
    ids = rng.integers(0, 32000, T).tolist()
    lab = [-100] * (T // 2) + ids[T // 2:]
    seqs.append((ids, lab))
cnt = sum(int((np.asarray(l[1:]) >= 0).sum()) for _, l in seqs)


def run(keep_mb=0.0, single=False):
    for p in m.lora_parameters():
        p.zero_grad()
    if single:
        loss = sum(m.loss_backward(i, l, cnt, sync=True) for i, l in seqs)
    else:
        loss = sum(float(x.numpy().sum()) for x in m.batch_loss_backward(seqs, cnt, keep_mb=keep_mb))
    ctx.flush()
    return loss, m.lora_arrays(grad=True)


def compare(name, ref, got, tol_cos=0.999, tol_norm=0.01):
    worst_cos, worst_norm, worst_key = 1.0, 0.0, ""
    for k, r in ref.items():
        g = got[k]
        c = float((r * g).sum() / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-30))
        nr = abs(float(np.linalg.norm(g) / (np.linalg.norm(r) + 1e-30)) - 1.0)
        if c < worst_cos:
            worst_cos, worst_key = c, k
        worst_norm = max(worst_norm, nr)
    ok = worst_cos > tol_cos and worst_norm < tol_norm
    short = worst_key.split("layers.")[-1] if worst_key else "-"
    print(f"{'ok ' if ok else 'FAIL'} {name}: worst cosine {worst_cos:.6f} ({short}), "
          f"worst norm error {worst_norm:.2e}")
    return ok


qw.FUSED_LORA = True
ref_loss, ref = run()
t0 = time.perf_counter()
run()
t_ref = time.perf_counter() - t0
m.fuse()
loss, got = run()
t0 = time.perf_counter()
run()
t_fused = time.perf_counter() - t0
fail = 0
ok = abs(loss - ref_loss) < 2e-3 * abs(ref_loss)
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} loss autograd {ref_loss:.5f} fused {loss:.5f}")
fail += not compare("fused vs autograd grads", ref, got)
print("  store levels", m.store_levels(sum(len(i) for i, _ in seqs), 100),
      m.store_levels(sum(len(i) for i, _ in seqs), 4096))
store_loss, stored = run(keep_mb=100)
fail += not compare("stored gate/up (level 2) vs recompute", got, stored, 0.99999, 2e-3)
full_loss, full = run(keep_mb=4096)
fail += not compare("stored everything (level 3) vs recompute", got, full, 0.99999, 2e-3)
single_loss, single = run(single=True)
ok = abs(single_loss - loss) < 2e-3 * abs(loss)
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} single-sequence loss {single_loss:.5f}")
fail += not compare("single-sequence vs packed grads", got, single)
fwd = m.batch_loss(seqs, cnt)
ok = abs(fwd - loss) < 1e-4 * abs(loss)
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} forward-only loss {fwd:.5f}")
# Prefix sharing: sequences with a common prompt share its rows (exact).
prompt = rng.integers(0, 32000, 200).tolist()
shared = []
for T in (330, 290, 360, 310, 250):
    tail = rng.integers(0, 32000, T - 200 - (T % 7)).tolist()
    ids = prompt[:200 - (T % 7)] + tail if T % 2 else prompt + tail
    lab = [-100] * (len(ids) - 40) + ids[len(ids) - 40:]
    shared.append((ids, lab))
scnt = sum(int((np.asarray(l[1:]) >= 0).sum()) for _, l in shared)
seqs_saved, seqs = seqs, shared
cnt_saved, cnt = cnt, scnt
qw.SHARE_PREFIX = False
plain_loss, plain = run()
qw.SHARE_PREFIX = True
share_loss, share = run()
toks = qw.pack_rows(shared, True)[0]
ok = abs(share_loss - plain_loss) < 1e-4 * abs(plain_loss)
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} prefix sharing ({sum(len(i) for i, _ in shared)} -> {len(toks)} rows): "
      f"loss {share_loss:.5f} vs {plain_loss:.5f}")
fail += not compare("prefix-shared vs plain grads", plain, share, 0.99999, 2e-3)
seqs, cnt = seqs_saved, cnt_saved
print(f"step time (2 layers, {sum(len(i) for i, _ in seqs)} tokens): "
      f"autograd {t_ref * 1000:.0f} ms, fused {t_fused * 1000:.0f} ms")
print("all ok" if not fail else f"{fail} FAILED")
sys.exit(1 if fail else 0)
