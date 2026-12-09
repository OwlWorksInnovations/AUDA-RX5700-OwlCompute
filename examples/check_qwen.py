#!/usr/bin/env python3
"""Check the OwlCompute Qwen model against Hugging Face transformers on the CPU.

Attaches random (non-zero) LoRA adapters, saves them in PEFT format, loads the
same adapter into transformers+peft in float32, and compares the masked loss
and a few adapter gradients on a real chat example.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import owlcompute as owl
from owlcompute.qwen import Qwen, count_targets

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--data", type=Path,
                default=Path(__file__).resolve().parents[2]
                / "vulkan-voxel-skyrimlike/tools/dialogue_data/out/val.jsonl")
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--precision", default="fp16p")
args = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.model)
row = json.loads(args.data.read_text(encoding="utf-8").splitlines()[args.index])
msgs = row["messages"]
prompt = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
full = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
if not isinstance(full, list):
    prompt, full = list(prompt["input_ids"]), list(full["input_ids"])
labels = [-100] * len(prompt) + full[len(prompt):]
n = count_targets(labels)
print(f"example {args.index}: {len(full)} tokens, {n} trained")

owl.set_matmul_precision(args.precision)
ctx = owl.Context()
t0 = time.time()
model = Qwen(ctx, args.model)
print(f"  load {time.time() - t0:.1f}s")
params = model.add_lora(rank=16, alpha=32, seed=1)
rng = np.random.default_rng(2)
w = model.lora_arrays()  # random B so the adapters matter
for name, a in w.items():
    if "lora_B" in name:
        w[name] = (rng.standard_normal(a.shape) * 0.01).astype(np.float32)
model.set_lora_arrays(w)

owl_loss = model.loss_backward(full, labels, n)
ctx.flush()
probe = ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
         "base_model.model.model.layers.13.mlp.down_proj.lora_B.weight",
         "base_model.model.model.layers.27.self_attn.v_proj.lora_B.weight"]
g = model.lora_arrays(grad=True)
owl_grads = {k: g[k] for k in probe}

t0 = time.time()
for _ in range(3):
    for p in params:
        p.zero_grad()
    model.loss_backward(full, labels, n)
    ctx.flush()
print(f"  OwlCompute forward+backward: {(time.time() - t0) / 3 * 1000:.0f} ms "
      f"(GPU {ctx.last_gpu_ms:.0f} ms)")

# Same gradients when the last layers keep their graph instead of recomputing.
keep_mb = 1500
for p in params:
    p.zero_grad()
keep_loss = model.loss_backward(full, labels, n, keep_mb=keep_mb)
g = model.lora_arrays(grad=True)
keep_grads = {k: g[k] for k in probe}
t0 = time.time()
for _ in range(3):
    for p in params:
        p.zero_grad()
    model.loss_backward(full, labels, n, keep_mb=keep_mb)
    ctx.flush()
print(f"  with keep_mb={keep_mb} ({model.keep_layers(len(full), keep_mb)} layers kept): "
      f"{(time.time() - t0) / 3 * 1000:.0f} ms")

tmp = Path(tempfile.mkdtemp())
model.save_lora(tmp)

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

ref = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
ref = PeftModel.from_pretrained(ref, str(tmp), is_trainable=True)
ids = torch.tensor([full])
lab = torch.tensor([labels])
t0 = time.time()
out = ref(input_ids=ids, labels=lab)
out.loss.backward()
print(f"  PyTorch CPU fp32 forward+backward: {time.time() - t0:.1f}s")
ref_named = dict(ref.named_parameters())

fail = 0
rel = abs(owl_loss - out.loss.item()) / out.loss.item()
ok = rel < 5e-3
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} loss owl {owl_loss:.5f} torch {out.loss.item():.5f} (rel {rel:.1e})")
for k in probe:
    rk = k.replace(".weight", ".default.weight")
    g_ref = ref_named[rk].grad.numpy()
    g = owl_grads[k]
    cos = float((g * g_ref).sum() / (np.linalg.norm(g) * np.linalg.norm(g_ref) + 1e-30))
    nrm = float(np.linalg.norm(g) / (np.linalg.norm(g_ref) + 1e-30))
    ok = cos > 0.99 and abs(nrm - 1) < 0.05
    fail += not ok
    print(f"{'ok ' if ok else 'FAIL'} grad {k.split('model.model.')[1]}: cosine {cos:.5f}, norm ratio {nrm:.4f}")

kerr = max(float(np.abs(keep_grads[k] - owl_grads[k]).max() / np.abs(owl_grads[k]).max()) for k in probe)
ok = abs(keep_loss - owl_loss) < 1e-4 * abs(owl_loss) and kerr < 1e-3
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} kept-layer path: loss {keep_loss:.5f}, grad rel diff {kerr:.1e}")

# Round trip: a fresh adapter load reproduces the loss.
model.load_lora(tmp)
l3 = model.loss(full, labels, n)
ok = abs(l3 - owl_loss) < 1e-4 * abs(owl_loss) + 1e-6
fail += not ok
print(f"{'ok ' if ok else 'FAIL'} PEFT save/load round trip loss {l3:.5f}")
print("all ok" if not fail else f"{fail} FAILED")
sys.exit(1 if fail else 0)
