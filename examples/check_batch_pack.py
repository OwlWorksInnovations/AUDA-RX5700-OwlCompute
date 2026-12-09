"""Fused LoRA linears + packed batch vs. unfused per-sequence loss/grad equals per-sequence loss_backward (random 2-layer model)."""
import sys, time
import numpy as np
sys.path.insert(0, "examples")
import owlcompute as owl
import owlcompute.qwen as qw
from bench_qwen_step import build

owl.set_matmul_precision("fp16p")
ctx = owl.Context()
m = build(ctx, 2, 32000)
params = m.lora_parameters()
rng = np.random.default_rng(3)
seqs = []
for T in (300, 361, 333, 290):
    ids = rng.integers(0, 32000, T).tolist()
    lab = [-100] * (T // 2) + ids[T // 2:]
    seqs.append((ids, lab))
cnt = sum(int((np.asarray(l[1:]) >= 0).sum()) for _, l in seqs)

def grads():
    return [p.grad.numpy().copy() for p in params]

qw.FUSED_LORA = False  # reference: separate ops, one sequence at a time
for p in params: p.zero_grad()
ref_loss = sum(float(m.loss_backward(i, l, cnt, sync=False).numpy().sum()) for i, l in seqs)
ref = grads()
qw.FUSED_LORA = True
for p in params: p.zero_grad()
ls = m.batch_loss_backward(seqs, cnt)
loss = sum(float(x.numpy().sum()) for x in ls)
got = grads()
print(f"loss ref {ref_loss:.5f} packed {loss:.5f}")
worst = 1.0
for r, g in zip(ref, got):
    c = float((r * g).sum() / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-30))
    worst = min(worst, c)
print(f"worst grad cosine {worst:.6f}")
assert abs(loss - ref_loss) < 2e-3 * abs(ref_loss) and worst > 0.999
print("ok")
