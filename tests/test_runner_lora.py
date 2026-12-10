"""Verify C++ runner LoRA parity and decode throughput against the Python fallback path."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import owlcompute as owl  # noqa: E402
from owlcompute.gguf import GGUFModel  # noqa: E402


def attach_synthetic_loras(model: GGUFModel, rank: int = 16, scale: float = 0.08, seed: int = 123) -> None:
    rng = np.random.default_rng(seed)
    for idx, layer in enumerate(model.layers):
        for attr in ("wq", "wk", "wv", "wo", "wqkv", "wz", "wout", "wgate", "wup", "wdown"):
            lin = getattr(layer, attr, None)
            if lin is None:
                continue
            a = (rng.standard_normal((rank, lin.K)) * 0.02).astype(np.float32)
            b = (rng.standard_normal((lin.N, rank)) * 0.02).astype(np.float32)
            ok = model._apply_lora_layer(idx, attr, a, b, scale)
            assert ok, f"runner failed to accept LoRA on layer {idx}.{attr}"
    model._has_lora = False


def verify_model(name: str, gguf_path: str, bench_decode: bool = False) -> None:
    ctx = owl.Context()
    m = GGUFModel(ctx, gguf_path, max_seq=512, verbose=True)
    assert m._runner is not None
    prompt = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13]

    # Base logits before LoRA
    m.reset_cache()
    base_logits = m.forward(prompt)

    attach_synthetic_loras(m, rank=16, scale=0.15, seed=7)

    # 1) Fast C++ runner prefill + 16-tok decode
    m.reset_cache()
    m._has_lora = False
    run_logits = m.forward(prompt)
    diff_vs_base = float(np.max(np.abs(run_logits - base_logits)))
    assert diff_vs_base > 0.05, f"{name}: LoRA had negligible effect ({diff_vs_base})"
    first_tok = int(np.argmax(run_logits))
    run_ids = m.decode_greedy_batch(first_tok, 16)

    # 2) Forced Python fallback prefill + 16-tok decode
    m.reset_cache()
    m._has_lora = True
    py_logits = m.forward(prompt)
    py_first = int(np.argmax(py_logits))
    py_ids = []
    cur = py_first
    for _ in range(16):
        cur = m.decode_greedy(cur)
        py_ids.append(cur)

    rel_err = float(np.max(np.abs(run_logits - py_logits)) / (np.max(np.abs(py_logits)) + 1e-8))
    print(f"[{name}] LoRA prefill rel_err={rel_err:.2e} | greedy_eq={run_ids == py_ids} | delta_vs_base={diff_vs_base:.3f}")
    tol = 3e-3 if getattr(m, "arch", "") == "qwen35" else 1e-3
    assert rel_err < tol, f"{name}: LoRA prefill mismatch rel_err={rel_err}"
    assert run_ids == py_ids, f"{name}: greedy mismatch {run_ids} vs {py_ids}"

    if bench_decode:
        m._has_lora = False
        m.reset_cache()
        m.forward(prompt)
        m.decode_greedy_batch(first_tok, 32)
        times = []
        for _ in range(3):
            m.reset_cache()
            m.forward(prompt)
            ctx.flush()
            t0 = time.perf_counter()
            m.decode_greedy_batch(first_tok, 64)
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        tok_s = 64.0 / med
        print(f"[{name}] LoRA fast-runner decode64: {med*1000:.1f} ms ({tok_s:.1f} tok/s)")
        assert tok_s > 120.0, f"{name}: expected > 120 tok/s, got {tok_s:.1f}"


if __name__ == "__main__":
    models = sys.argv[1:]
    if not models:
        models = [
            r"C:\Users\juanp\Programming\vulkan-voxel-skyrimlike\build\models\qwen2.5-1.5b-instruct-q4_k_m.gguf",
            r"C:\Users\juanp\.cache\huggingface\hub\models--unsloth--Qwen3.5-2B-GGUF\snapshots\f6d5376be1edb4d416d56da11e5397a961aca8ae\Qwen3.5-2B-Q4_K_M.gguf",
        ]
    for i, path in enumerate(models):
        p = Path(path)
        verify_model(p.stem, str(p), bench_decode=(i == 0))
    print("PASS test_runner_lora")
