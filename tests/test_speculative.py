"""Verify lossless greedy speculative decoding parity and acceptance speedup."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import owlcompute as owl  # noqa: E402
from owlcompute.gguf import GGUFModel  # noqa: E402
from owlcompute.speculative import NgramDrafter, generate_speculative  # noqa: E402
from run_gguf import SimpleGGUFTokenizer, format_chat_prompt  # noqa: E402


def verify_speculative(path: str) -> None:
    ctx = owl.Context()
    model = GGUFModel(ctx, path, max_seq=512, verbose=True)
    tok = SimpleGGUFTokenizer(model)

    # Prompt with repetitive structure so N-gram lookup actively triggers drafts + verification
    prompt_text = (
        "Repeat the exact JSON pattern for items 1 to 6:\n"
        '{"item": "RX-5700-card-alpha", "status": "ok", "index": 1}\n'
        '{"item": "RX-5700-card-alpha", "status": "ok", "index": 2}\n'
        '{"item": "RX-5700-card-alpha", "status": "ok", "index": 3}\n'
    )
    prompt_ids, stop_ids = format_chat_prompt(model, tok, prompt_text, no_think=True)

    # Standard greedy baseline (with empty cache)
    ref_ids, ref_pre, ref_dec = model.generate(prompt_ids, max_new_tokens=64, temperature=0.0,
                                               stop_ids=stop_ids)

    # Speculative greedy with NgramDrafter
    drafter = NgramDrafter(max_n=4, min_n=1)
    spec_ids, st = generate_speculative(model, prompt_ids, max_new_tokens=64, drafter=drafter,
                                        draft_len=5, stop_ids=stop_ids)

    name = Path(path).stem
    print(f"[{name}] base_dec={ref_dec:.1f} tok/s | spec_dec={st['decode_tok_s']:.1f} tok/s | "
          f"accepted={int(st['accepted'])}/{int(st['drafted'])} ({st['acceptance_rate']*100:.1f}%) | "
          f"exact_eq={ref_ids == spec_ids}")
    if ref_ids != spec_ids:
        for idx, (a, b) in enumerate(zip(ref_ids, spec_ids)):
            if a != b:
                print(f"  First divergence at idx {idx}: ref={a} ({model.tokens[a]!r}) vs spec={b} ({model.tokens[b]!r})")
                break
        raise AssertionError(f"{name}: speculative output differed from greedy baseline")
    assert st["drafted"] > 0 and st["accepted"] > 0, f"{name}: N-gram drafter did not fire"


if __name__ == "__main__":
    models = sys.argv[1:] or [
        r"C:\Users\juanp\Programming\vulkan-voxel-skyrimlike\build\models\qwen2.5-1.5b-instruct-q4_k_m.gguf",
        r"C:\Users\juanp\.cache\huggingface\hub\models--unsloth--Qwen3.5-2B-GGUF\snapshots\f6d5376be1edb4d416d56da11e5397a961aca8ae\Qwen3.5-2B-Q4_K_M.gguf",
    ]
    for p in models:
        verify_speculative(p)
    print("PASS test_speculative")
