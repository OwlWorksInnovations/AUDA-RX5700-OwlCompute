"""Universal LoRA helpers for OwlCompute across LLMs, custom models, and YOLO/CNNs.

- OwlLoRALinear: GPU LoRA wrapper for any frozen linear layer (FP16, FP32, or INT8 QLoRA),
  with full autograd training support and PEFT safetensors save/load.
- attach_yolo_lora: merges or overlays low-rank LoRA adapters onto accelerated
  OwlConv2d layers in a PyTorch/YOLO model with zero inference overhead.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

import owlcompute as owl


class OwlLoRALinear:
    """Trainable LoRA adapter over a frozen GPU base weight (FP16, FP32, or INT8)."""

    def __init__(self, ctx: owl.Context, w_base: owl.Tensor, rank: int = 16, alpha: float = 32.0,
                 bias: Optional[owl.Tensor] = None, w_scales: Optional[owl.Tensor] = None,
                 seed: int = 0):
        self.ctx = ctx
        self.w_base = w_base
        self.bias = bias
        self.w_scales = w_scales  # non-None => INT8 QLoRA via matmul_q8
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        N, K = w_base.shape
        rng = np.random.default_rng(seed)
        a_init = rng.normal(0.0, 1.0 / math.sqrt(K), size=(self.rank, K)).astype(np.float32)
        b_init = np.zeros((N, self.rank), dtype=np.float32)
        self.a = ctx.tensor((self.rank, K), dtype=np.float32, data=a_init, requires_grad=True)
        self.b = ctx.tensor((N, self.rank), dtype=np.float32, data=b_init, requires_grad=True)

    def parameters(self) -> List[owl.Tensor]:
        return [self.a, self.b]

    def __call__(self, x: owl.Tensor) -> owl.Tensor:
        if self.w_scales is not None:
            y = owl.matmul_q8(x, self.w_base, self.w_scales)
            if self.bias is not None:
                y = owl.bias_add(y, self.bias)
            ax = owl.matmul(x, self.a, trans_b=True)
            return owl.lora_add(y, ax, self.b, self.scale)
        if self.w_base.dtype == np.float16 and self.rank <= 32:
            return owl.lora_linear(x, self.w_base, self.bias, self.a, self.b, self.scale)
        y = owl.matmul(x, self.w_base, trans_b=True)
        if self.bias is not None:
            y = owl.bias_add(y, self.bias)
        ax = owl.matmul(x, self.a, trans_b=True)
        return owl.lora_add(y, ax, self.b, self.scale)


def save_lora_safetensors(adapters: Dict[str, OwlLoRALinear], out_dir: str | Path,
                          rank: int, alpha: float) -> None:
    """Save named OwlLoRALinear adapters in PEFT-compatible safetensors format."""
    from safetensors.numpy import save_file
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, np.ndarray] = {}
    targets = set()
    for name, mod in adapters.items():
        tensors[f"base_model.model.{name}.lora_A.weight"] = mod.a.numpy().astype(np.float32)
        tensors[f"base_model.model.{name}.lora_B.weight"] = mod.b.numpy().astype(np.float32)
        targets.add(name.split(".")[-1])
    save_file(tensors, str(out / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "r": int(rank),
        "lora_alpha": float(alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(targets),
    }
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_lora_safetensors(adapters: Dict[str, OwlLoRALinear], in_dir: str | Path) -> int:
    """Load PEFT safetensors weights into named OwlLoRALinear adapters."""
    from safetensors.numpy import load_file
    st = load_file(str(Path(in_dir) / "adapter_model.safetensors"))
    loaded = 0
    for name, mod in adapters.items():
        for prefix in ("base_model.model.", "base_model.model.model.", ""):
            ka = f"{prefix}{name}.lora_A.weight"
            kb = f"{prefix}{name}.lora_B.weight"
            if ka in st and kb in st:
                mod.a.upload(st[ka].astype(np.float32, copy=False))
                mod.b.upload(st[kb].astype(np.float32, copy=False))
                loaded += 1
                break
    return loaded


def merge_conv_lora(model, lora_weights: Dict[str, Tuple[np.ndarray, np.ndarray]],
                    scale: float = 1.0) -> int:
    """Merge low-rank Conv2d LoRA (A [R, C_in*KH*KW], B [C_out, R]) directly into
    OwlConv2d GPU weights on a PyTorch/YOLO model for zero-overhead inference."""
    from owlcompute.yolo import OwlConv2d
    merged = 0
    for name, mod in model.named_modules():
        if isinstance(mod, OwlConv2d) and name in lora_weights:
            a, b = lora_weights[name]
            w = mod.w_owl.numpy()
            delta = (b.astype(np.float32) @ a.astype(np.float32)).reshape(w.shape) * float(scale)
            mod.w_owl.upload(np.ascontiguousarray(w + delta, dtype=np.float32))
            merged += 1
    return merged
