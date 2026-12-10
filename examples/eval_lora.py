#!/usr/bin/env python3
"""Evaluate one or more LoRA adapters directly on OwlCompute against a JSONL eval set.

Supports HF safetensors checkpoints (Qwen2/Qwen2.5/Qwen3 via GGUFModel.from_hf,
no GGUF conversion needed) and GGUF models, PEFT or GGUF LoRA adapters, optional
GBNF / JSON-Schema constrained decoding, and side-by-side adapter comparison.

Example:
    python examples/eval_lora.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter adapter_owl --data challenge.jsonl --fields tone,intent,work
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import owlcompute as owl
from owlcompute.eval_lora import (
    EvalReport,
    evaluate_rows,
    format_comparison,
    format_report,
    infer_fields,
    load_jsonl,
)
from owlcompute.gguf import GGUFModel
from owlcompute.grammar import GrammarConstraint, load_grammar


def _load_tokenizer(model_arg: str, tok_arg: Optional[str]):
    from transformers import AutoTokenizer
    from owlcompute.qwen import resolve_model_dir

    target = tok_arg or model_arg
    p = Path(target)
    if p.is_file() and p.suffix == ".gguf":
        raise ValueError("Pass --tokenizer <hf-model-or-dir> when evaluating a .gguf model with chat templates")
    try:
        resolved = resolve_model_dir(target)
        return AutoTokenizer.from_pretrained(str(resolved), local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast JSONL LoRA adapter evaluation on OwlCompute.")
    ap.add_argument("--model", required=True, help="HF model ID/dir (loaded in FP16) or .gguf path")
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer ID/dir (required if --model is a .gguf)")
    ap.add_argument("--adapter", default=None, help="PEFT dir or .gguf LoRA ('none' for base model)")
    ap.add_argument("--compare", nargs="+", default=None,
                    help="Compare 2+ adapters side-by-side (use 'none' for base model)")
    ap.add_argument("--data", type=Path, required=True, help="Path to JSONL eval set (messages format)")
    ap.add_argument("--fields", default="", help="Comma-separated JSON keys to score (auto-inferred if omitted)")
    ap.add_argument("--text-field", default=None, help="JSON field for reply word count (default: 'say')")
    ap.add_argument("--grammar", default=None, help="Path to .gbnf grammar file or 'json'")
    ap.add_argument("--json-schema", default=None, help="Path to .json schema compiled to GBNF")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=None, help="Optional path to save JSON evaluation report")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-example predictions")
    a = ap.parse_args()

    owl.set_matmul_precision("fp16p")
    ctx = owl.Context()
    tok = _load_tokenizer(a.model, a.tokenizer)

    rows = load_jsonl(a.data)
    if a.limit > 0:
        rows = rows[:a.limit]
    if not rows:
        raise SystemExit(f"No rows found in {a.data}")

    fields = [f.strip() for f in a.fields.split(",") if f.strip()] if a.fields else infer_fields(rows, a.text_field)

    mp = Path(a.model)
    if mp.is_file() and mp.suffix == ".gguf":
        model = GGUFModel(ctx, mp, max_seq=a.max_seq)
    else:
        model = GGUFModel.from_hf(ctx, a.model, max_seq=a.max_seq)

    stop_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        stop_ids.append(im_end)
    stop_ids = [int(x) for x in stop_ids if x is not None]

    grammar = load_grammar(a.grammar, a.json_schema)
    constraint = None
    if grammar is not None:
        constraint = GrammarConstraint(grammar, tok, model.vocab, stop_ids)

    adapters = list(a.compare) if a.compare else ([a.adapter] if a.adapter else ["none"])
    reports: List[Tuple[str, EvalReport]] = []

    for ad in adapters:
        model.clear_lora()
        label = "base" if (not ad or ad.lower() == "none") else Path(ad).name
        if ad and ad.lower() != "none":
            n_applied = model.load_lora(ad)
            if n_applied == 0:
                raise RuntimeError(f"Adapter '{ad}' matched 0 layers on {a.model}")
            print(f"[eval] loaded adapter '{label}' ({n_applied} matrices)", flush=True)
        else:
            print("[eval] evaluating base model (no LoRA)", flush=True)

        def _gen(prompt_ids):
            if constraint is not None:
                sel = lambda lg, out_ids: constraint.select_token(
                    lg, out_ids, temperature=a.temperature
                )
            else:
                sel = None
            out_ids, _, _ = model.generate(
                prompt_ids,
                max_new_tokens=a.max_tokens,
                temperature=a.temperature,
                stop_ids=stop_ids,
                select_token=sel,
            )
            return out_ids

        rep = evaluate_rows(
            _gen, tok, rows, fields, text_field=a.text_field, constraint=constraint
        )
        print(format_report(rep, title=label, verbose=a.verbose), flush=True)
        reports.append((label, rep))

    if len(reports) > 1:
        print("\n" + format_comparison(reports), flush=True)

    if a.out is not None:
        payload = {name: rep.to_dict() for name, rep in reports}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[eval] saved report to {a.out}", flush=True)


if __name__ == "__main__":
    main()
