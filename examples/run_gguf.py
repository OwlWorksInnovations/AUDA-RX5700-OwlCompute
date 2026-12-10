"""Run any GGUF LLM (Qwen2/2.5, Qwen3, Llama, Mistral, SmolLM) on RX 5700 via OwlCompute.

    python examples/run_gguf.py model.gguf --prompt "Explain OpenGL" --max-tokens 256
    python examples/run_gguf.py model.gguf --chat
    python examples/run_gguf.py model.gguf --lora frostvale-dialogue-lora-owl-v2.gguf --prompt "..."
"""
import argparse
import sys

import owlcompute as owl
from owlcompute.gguf import GGUFModel
from owlcompute.speculative import DraftModelDrafter, NgramDrafter, generate_speculative


def _build_gpt2_byte_decoder():
    """Standard GPT-2 / Qwen2 / Qwen3 byte-level BPE unicode->byte map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _build_gpt2_byte_decoder()
_GPT2_B2U = {b: u for u, b in _GPT2_U2B.items()}


class SimpleGGUFTokenizer:
    """Zero-dependency longest-match tokenizer + proper UTF-8 BPE decoder over GGUF vocab."""

    def __init__(self, model: GGUFModel):
        self.tokens = model.tokens
        self.tok_to_id = {t: i for i, t in enumerate(self.tokens)}
        self.is_sp = any("\u2581" in t for t in self.tokens[:1000])
        self._buf = bytearray()

    def encode(self, text: str) -> list[int]:
        if self.is_sp:
            s = text.replace(" ", "\u2581")
        else:
            s = "".join(_GPT2_B2U[b] for b in text.encode("utf-8"))
        ids: list[int] = []
        i = 0
        n = len(s)
        while i < n:
            matched = False
            for j in range(min(n, i + 24), i, -1):
                tid = self.tok_to_id.get(s[i:j])
                if tid is not None:
                    ids.append(tid)
                    i = j
                    matched = True
                    break
            if not matched:
                i += 1
        return ids

    def decode_piece(self, tid: int) -> str:
        piece = self.tokens[tid]
        if self.is_sp:
            return piece.replace("\u2581", " ")
        # Special tokens like <|im_end|> or <think> pass through literally
        if piece.startswith("<") and piece.endswith(">") and len(piece) > 2:
            return piece
        for ch in piece:
            b = _GPT2_U2B.get(ch)
            if b is not None:
                self._buf.append(b)
            else:
                self._buf.extend(ch.encode("utf-8"))
        try:
            out = self._buf.decode("utf-8")
            self._buf.clear()
            return out
        except UnicodeDecodeError:
            # Incomplete multi-byte UTF-8 sequence; wait for next token
            return ""


def format_chat_prompt(model: GGUFModel, tok: SimpleGGUFTokenizer, prompt: str,
                       no_think: bool = False) -> tuple[list[int], list[int]]:
    """Wrap prompt in the model's native chat template (ChatML for Qwen2/Qwen3)."""
    im_start = tok.tok_to_id.get("<|im_start|>")
    im_end = tok.tok_to_id.get("<|im_end|>")
    if im_start is not None and im_end is not None:
        # Qwen3 has a "/no_think" soft switch; Qwen3.5 (arch qwen35) relies on the empty think block.
        soft_switch = no_think and model.arch in ("qwen3", "qwen3moe")
        user_text = prompt + (" /no_think" if soft_switch else "")
        ids = [im_start] + tok.encode(f"user\n{user_text}") + [im_end] + tok.encode("\n")
        ids += [im_start] + tok.encode("assistant\n")
        if no_think and model.arch.startswith("qwen3"):
            ids += tok.encode("<think>\n\n</think>\n\n")
        return ids, [im_end, model.eos_id]
    # Generic fallback (Llama/Mistral/base)
    ids = ([model.bos_id] if model.bos_id < len(model.tokens) else []) + tok.encode(prompt)
    return ids, [model.eos_id]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="Path to .gguf model file")
    ap.add_argument("--lora", default=None, help="Optional PEFT directory or .gguf LoRA adapter")
    ap.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name/path (else GGUF vocab)")
    ap.add_argument("--prompt", default="Write a short sci-fi story about an AI running on a single RX 5700.")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--raw", action="store_true", help="Do not apply ChatML template")
    ap.add_argument("--think", action="store_true", help="Enable Qwen3 <think> reasoning block")
    ap.add_argument("--chat", action="store_true", help="Interactive prompt loop (model stays loaded in VRAM)")
    ap.add_argument("--speculative", action="store_true", help="Enable lossless N-gram speculative greedy decoding")
    ap.add_argument("--draft", default=None, help="Optional smaller draft .gguf model for speculative decoding")
    ap.add_argument("--draft-len", type=int, default=5, help="Draft lookahead length per step")
    a = ap.parse_args()

    ctx = owl.Context()
    model = GGUFModel(ctx, a.gguf, max_seq=a.max_seq)
    if a.lora:
        n = model.load_lora(a.lora)
        print(f"[owl-gguf] applied LoRA to {n} projections from {a.lora}", flush=True)
    drafter = None
    if a.draft:
        draft_model = GGUFModel(ctx, a.draft, max_seq=a.max_seq)
        drafter = DraftModelDrafter(draft_model)
    elif a.speculative:
        drafter = NgramDrafter()

    hf_tok = None
    simple_tok = SimpleGGUFTokenizer(model)
    if a.tokenizer:
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def run_one(prompt_text: str):
        if hf_tok is not None:
            if a.raw or not getattr(hf_tok, "chat_template", None):
                prompt_ids = hf_tok.encode(prompt_text)
            else:
                prompt_ids = hf_tok.apply_chat_template(
                    [{"role": "user", "content": prompt_text}], add_generation_prompt=True,
                    tokenize=True, return_dict=False, enable_thinking=a.think)
            stop_ids = [hf_tok.eos_token_id] if hf_tok.eos_token_id is not None else [model.eos_id]
            im_end = hf_tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
                stop_ids.append(im_end)
            def emit(tid):
                sys.stdout.write(hf_tok.decode([tid]))
                sys.stdout.flush()
        else:
            simple_tok._buf.clear()
            if a.raw:
                prompt_ids = simple_tok.encode(prompt_text)
                stop_ids = [model.eos_id]
            else:
                prompt_ids, stop_ids = format_chat_prompt(model, simple_tok, prompt_text,
                                                          no_think=not a.think)
            def emit(tid):
                s = simple_tok.decode_piece(tid)
                if s:
                    sys.stdout.write(s)
                    sys.stdout.flush()

        if drafter is not None and a.temp <= 0.0:
            out, st = generate_speculative(
                model, prompt_ids, max_new_tokens=a.max_tokens, drafter=drafter,
                draft_len=a.draft_len, stop_ids=stop_ids, on_token=emit,
            )
            acc = (f", accepted {int(st['accepted'])}/{int(st['drafted'])} "
                   f"({st['acceptance_rate']*100:.0f}%)") if st["drafted"] > 0 else ""
            print(f"\n\n[owl-gguf] prefill {len(prompt_ids)} tok ({st['prefill_tok_s']:.1f} tok/s), "
                  f"decode {len(out)} tok ({st['decode_tok_s']:.1f} tok/s{acc})\n", flush=True)
        else:
            out, pre_tps, dec_tps = model.generate(
                prompt_ids, max_new_tokens=a.max_tokens, temperature=a.temp,
                stop_ids=stop_ids, on_token=emit,
            )
            print(f"\n\n[owl-gguf] prefill {len(prompt_ids)} tok ({pre_tps:.1f} tok/s), "
                  f"decode {len(out)} tok ({dec_tps:.1f} tok/s)\n", flush=True)

    if a.chat:
        print("[owl-gguf] Interactive mode (type 'exit' to quit). Model stays hot in VRAM.\n")
        while True:
            try:
                line = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("exit", "quit"):
                break
            run_one(line)
    else:
        run_one(a.prompt)


if __name__ == "__main__":
    main()
