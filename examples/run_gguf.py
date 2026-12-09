"""Run any GGUF LLM (Qwen2/2.5, Llama, Mistral, SmolLM) on RX 5700 via OwlCompute.

    python examples/run_gguf.py model.gguf --prompt "Hello!" --max-tokens 128
    python examples/run_gguf.py model.gguf --lora frostvale-dialogue-lora-owl-v2.gguf --prompt "..."
"""
import argparse
import sys

import owlcompute as owl
from owlcompute.gguf import GGUFModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="Path to .gguf model file")
    ap.add_argument("--lora", default=None, help="Optional PEFT directory or .gguf LoRA adapter")
    ap.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name/path (else GGUF vocab)")
    ap.add_argument("--prompt", default="Hello! Tell me a short story about an owl.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=0.0)
    a = ap.parse_args()

    ctx = owl.Context()
    model = GGUFModel(ctx, a.gguf, max_seq=a.max_seq)
    if a.lora:
        n = model.load_lora(a.lora)
        print(f"[owl-gguf] applied LoRA to {n} projections from {a.lora}", flush=True)

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        prompt_ids = tok.encode(a.prompt)
        stop_ids = [tok.eos_token_id] if tok.eos_token_id is not None else [model.eos_id]
        def emit(tid):
            sys.stdout.write(tok.decode([tid]))
            sys.stdout.flush()
    else:
        # Lightweight greedy longest-match fallback over GGUF vocab when no HF tokenizer is passed
        tok_to_id = {t: i for i, t in enumerate(model.tokens)}
        prompt_ids = [model.bos_id] if model.bos_id < len(model.tokens) else []
        s = a.prompt.replace(" ", "\u0120")
        i = 0
        while i < len(s):
            found = False
            for j in range(min(len(s), i + 16), i, -1):
                if s[i:j] in tok_to_id:
                    prompt_ids.append(tok_to_id[s[i:j]])
                    i = j
                    found = True
                    break
            if not found:
                i += 1
        stop_ids = [model.eos_id]
        def emit(tid):
            piece = model.tokens[tid].replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n")
            sys.stdout.write(piece)
            sys.stdout.flush()

    out, pre_tps, dec_tps = model.generate(
        prompt_ids, max_new_tokens=a.max_tokens, temperature=a.temp,
        stop_ids=stop_ids, on_token=emit,
    )
    print(f"\n\n[owl-gguf] prefill {len(prompt_ids)} tok ({pre_tps:.1f} tok/s), "
          f"decode {len(out)} tok ({dec_tps:.1f} tok/s)")


if __name__ == "__main__":
    main()
