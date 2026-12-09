"""Compare the GPU Qwen3.5 path against reference logits (tests/qwen35_ref.py output).

    python tests/test_qwen35_gpu.py model.gguf hf_ref.npz [gguf_ref_logits.npy]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import owlcompute as owl  # noqa: E402
from owlcompute.gguf import GGUFModel  # noqa: E402

ref = np.load(sys.argv[2])
ids = ref["ids"].tolist()
targets = {"hf": ref["logits"]}
if len(sys.argv) > 3:
    targets["numpy-gguf"] = np.load(sys.argv[3])
ctx = owl.Context()
m = GGUFModel(ctx, sys.argv[1], max_seq=256)

def report(name, lg):
    for tn, tl in targets.items():
        c = [np.corrcoef(lg[t], tl[t])[0, 1] for t in range(len(lg))]
        agree = sum(int(lg[t].argmax() == tl[t].argmax()) for t in range(len(lg)))
        print(f"{name:>14} vs {tn:<10} min corr {min(c):.5f}  argmax agree {agree}/{len(lg)}")

m.reset_cache()
report("prefill", m.forward_all(ids))
# C++ runner prefill (last-position logits).
m.reset_cache()
last = m.forward(ids)
for tn, tl in targets.items():
    print(f"{'runner prefill':>14} vs {tn:<10} corr {np.corrcoef(last, tl[-1])[0, 1]:.5f}  "
          f"argmax {'agree' if last.argmax() == tl[-1].argmax() else 'DIFFER'}")
# Runner greedy batch vs Python-path greedy from the same prompt.
m.reset_cache()
first = int(np.argmax(m.forward(ids)))
fast = m.decode_greedy_batch(first, 24)
m.reset_cache()
m._has_lora = True  # force the per-op Python path
lg = m.forward(ids)
slow, tok = [], first
for _ in range(24):
    tok = int(np.argmax(m.forward([tok])))
    slow.append(tok)
m._has_lora = False
print(f"greedy 24 tok: runner == python path: {fast == slow}")
# Token-by-token decode exercises the persistent conv/SSM state and the KV cache.
m.reset_cache()
report("decode", np.stack([m.forward([t]) for t in ids]))
# Split prefill: 5 tokens, then the rest.
m.reset_cache()
a = m.forward_all(ids[:5])
b = m.forward_all(ids[5:])
report("split prefill", np.concatenate([a, b]))
