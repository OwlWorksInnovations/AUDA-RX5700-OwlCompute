"""Qwen2 / Qwen2.5 causal LM on OwlCompute, for LoRA fine-tuning on the GPU.

Frozen base weights are stored as float16 on the GPU (the 1.5B model takes
~3.1 GB) and feed the packed fp16 matmul kernels directly. LoRA adapters,
activations and gradients are float32. Sequences are processed one at a time
(no padding, no attention mask); batches are built by gradient accumulation.

Adapters save in PEFT format (adapter_config.json + adapter_model.safetensors),
loadable with peft.PeftModel and convertible with llama.cpp's
convert_lora_to_gguf.py.
"""
from __future__ import annotations

import itertools
import json
import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import owlcompute as owl

TARGETS_ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class QwenConfig:
    hidden: int
    ffn: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    rope_theta: float
    eps: float
    tied: bool

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @classmethod
    def from_dir(cls, path: Path) -> "QwenConfig":
        c = json.loads((path / "config.json").read_text())
        return cls(hidden=c["hidden_size"], ffn=c["intermediate_size"],
                   layers=c["num_hidden_layers"], heads=c["num_attention_heads"],
                   kv_heads=c["num_key_value_heads"], vocab=c["vocab_size"],
                   rope_theta=float(c.get("rope_theta", 10000.0)),
                   eps=float(c.get("rms_norm_eps", 1e-6)),
                   tied=bool(c.get("tie_word_embeddings", False)))


# One fused GEMM per LoRA linear (base + bias + low-rank term); OWL_FUSED_LORA=0
# falls back to separate matmul / bias_add / lora_add ops.
FUSED_LORA = os.environ.get("OWL_FUSED_LORA", "1") != "0"
# Precision of the attention P V product (Q K^T always runs in fp32).
ATTN_PV_PRECISION = os.environ.get("OWL_ATTN_PV", "fp32")  # fp16p measured no faster
# Fused decoder layers (owl.QwenLayer: merged q/k/v and gate/up weights, flash
# attention, hand-written backward). OWL_FUSED_LAYER=0 loads the separate
# projections and runs the autograd graph instead (the reference path).
FUSED_LAYER = os.environ.get("OWL_FUSED_LAYER", "1") != "0"
# Combined adapter tensors of a fused layer, in owl.QwenLayer argument order.
FUSED_LORA_KEYS = ("a_qkv", "b_qkv", "a_o", "b_o", "a_gu", "b_gu", "a_d", "b_d")
# Fused packs share the rows of common prompt prefixes between sequences (a
# prefix tree; exact, since causal attention never looks ahead).
SHARE_PREFIX = os.environ.get("OWL_SHARE_PREFIX", "1") != "0"


def _share_limits(seqs):
    """Rows a sequence may share with others: those before its first trained
    position (HF labels: position t predicts labels[t + 1])."""
    lim = []
    for ids, lab in seqs:
        t = np.nonzero(np.asarray(lab, np.int64)[1:] >= 0)[0]
        lim.append(int(t[0]) if len(t) else len(ids))
    return lim


def plan_packs(seqs, pack: int, share: bool = True, tile: int = 128, max_plans: int = 5000):
    """Split a batch into packs of at most `pack` sequences for the fused
    layer. A pack's rows are its prefix tree (pack_rows), so the split decides
    both how much prompt is shared and how full the last 128-row GEMM tile is.
    Picks the split with the lowest estimated cost (GEMM time pays for whole
    row tiles, the rest of the layer for real rows) among all splits when
    there are at most max_plans, else packs sequences sorted by length."""
    n = len(seqs)
    if n <= pack:
        return [list(seqs)]
    ids = [np.asarray(i, np.int64) for i, _ in seqs]
    lens = [len(i) for i in ids]
    lim = _share_limits(seqs) if share else [0] * n
    order = sorted(range(n), key=lambda s: ids[s][:lim[s]].tolist())
    rank = {s: r for r, s in enumerate(order)}
    adj = []  # LCP of consecutive sequences in prompt order
    for a, b in zip(order, order[1:]):
        x, y = ids[a][:lim[a]], ids[b][:lim[b]]
        m = min(len(x), len(y))
        d = np.nonzero(x[:m] != y[:m])[0]
        adj.append(int(d[0]) if len(d) else m)

    def rows(group):
        g = sorted(group, key=rank.__getitem__)
        shared = sum(min(adj[rank[a]:rank[b]]) for a, b in zip(g, g[1:]))
        return sum(lens[s] for s in group) - shared

    def cost(groups):
        tot = 0.0
        for g in groups:
            m = rows(g)
            tot += 0.7 * -(-m // tile) * tile + 0.3 * m
        return tot

    def splits(rest):
        if len(rest) <= pack:
            yield [rest]
            return
        first, others = rest[0], rest[1:]
        for comb in itertools.combinations(others, pack - 1):
            left = [s for s in others if s not in comb]
            for tail in splits(left):
                yield [[first, *comb], *tail]

    best, best_cost = None, None
    for i, plan in enumerate(splits(list(range(n)))):
        if i >= max_plans:
            best = None
            break
        c = cost(plan)
        if best_cost is None or c < best_cost:
            best, best_cost = plan, c
    if best is None:
        srt = sorted(range(n), key=lens.__getitem__)
        best = [srt[j:j + pack] for j in range(0, n, pack)]
    return [[seqs[s] for s in g] for g in best]


def pack_rows(seqs, share: bool = True):
    """Flatten (ids, labels) sequences into one row batch with no padding.

    With share, sequences are sorted by prompt and each shares the rows of its
    longest common prefix with the previous one (a prefix tree in depth-first
    order). Only rows before a sequence's first trained position are shared,
    so every trained row belongs to one sequence. Returns token ids, RoPE
    positions, kend (query q sees key k iff k <= q < kend[k]), and the row
    and target of every trained position (HF labels: position t predicts
    labels[t + 1])."""
    n = len(seqs)
    ids = [np.asarray(i, np.int64) for i, _ in seqs]
    labs = [np.asarray(l, np.int64)[1:] for _, l in seqs]
    lim = _share_limits(seqs)
    order = (sorted(range(n), key=lambda s: ids[s][:lim[s]].tolist()) if share
             else list(range(n)))
    rows_of, lcp, own_start, own_end = {}, [], [], []
    toks, pos = [], []
    M, prev = 0, None
    for s in order:
        L = len(ids[s])
        c = 0
        if share and prev is not None:
            a, b = ids[prev][:lim[prev]], ids[s][:lim[s]]
            m = min(len(a), len(b))
            neq = np.nonzero(a[:m] != b[:m])[0]
            c = int(neq[0]) if len(neq) else m
        r = np.empty(L, np.int64)
        r[:c] = rows_of[prev][:c] if c else r[:0]
        r[c:] = np.arange(M, M + L - c)
        lcp.append(c)
        own_start.append(M)
        toks.append(ids[s][c:])
        pos.append(np.arange(c, L))
        M += L - c
        own_end.append(M)
        rows_of[s] = r
        prev = s
    kend = np.empty(M, np.int64)
    for j in range(n):
        a, e = own_start[j], own_end[j]
        kend[a:e] = e
        c = 1 << 30
        for m in range(j + 1, n):  # later sequences sharing this one's rows
            c = min(c, lcp[m])
            if c <= lcp[j]:
                break
            kend[a:a + c - lcp[j]] = own_end[m]
    rows, tgts = [], []
    for s in range(n):
        t = np.nonzero(labs[s] >= 0)[0]
        rows.append(rows_of[s][t])
        tgts.append(labs[s][t])
    return (np.concatenate(toks), np.concatenate(pos), kend,
            np.concatenate(rows), np.concatenate(tgts))


@dataclass
class LoraAdapter:
    a: owl.Tensor  # [r, in]
    b: owl.Tensor  # [out, r]
    scale: float


@dataclass
class Linear:
    weight: owl.Tensor  # float16 [out, in], frozen
    bias: Optional[owl.Tensor] = None  # float32 [out], frozen
    lora: Optional[LoraAdapter] = None

    def __call__(self, x: owl.Tensor, skip_output: bool = False) -> owl.Tensor:
        if self.lora is not None and FUSED_LORA:
            return owl.lora_linear(x, self.weight, self.bias, self.lora.a, self.lora.b,
                                   self.lora.scale, skip_output)
        y = owl.matmul(x, self.weight, trans_b=True)
        if self.bias is not None:
            y = owl.bias_add(y, self.bias)
        if self.lora is not None:
            ax = owl.matmul(x, self.lora.a, trans_b=True)
            y = owl.lora_add(y, ax, self.lora.b, self.lora.scale)
        return y


@dataclass
class Layer:
    ln1: owl.Tensor
    ln2: owl.Tensor
    proj: Dict[str, Linear] = field(default_factory=dict)
    # Fused mode: frozen base weights w_qkv, b_qkv, w_o, w_gu (gate/up rows
    # interleaved), w_d; combined adapters (FUSED_LORA_KEYS); the C++ layer.
    fused: Optional[Dict[str, owl.Tensor]] = None
    flora: Optional[Dict[str, owl.Tensor]] = None
    q: Optional[owl.QwenLayer] = None


def resolve_model_dir(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


class Qwen:
    fused = False
    lora_scale = 0.0

    def __init__(self, ctx: owl.Context, model: str, verbose: bool = True,
                 fused: Optional[bool] = None):
        from safetensors import safe_open
        import torch

        self.ctx = ctx
        self.fused = FUSED_LAYER if fused is None else bool(fused)
        self.model_name = model
        self.dir = resolve_model_dir(model)
        self.cfg = cfg = QwenConfig.from_dir(self.dir)
        self.layers: List[Layer] = []
        self.lora_rank = 0
        self.lora_alpha = 0.0
        self.lora_targets: List[str] = []
        files = sorted(self.dir.glob("*.safetensors"))
        tensors = {}
        for f in files:
            h = safe_open(str(f), framework="pt")
            for k in h.keys():
                tensors[k] = (h, k)
        self._clamped = 0

        def host(name: str, dtype):
            h, k = tensors[name]
            t = h.get_tensor(k)
            if dtype == np.float16:
                big = int((t.float().abs() > 65000).sum())
                self._clamped += big
                t = t.float().clamp(-65000, 65000).to(torch.float16)
            else:
                t = t.float()
            return np.ascontiguousarray(t.numpy())

        def get(name: str, dtype):
            arr = host(name, dtype)
            return ctx.tensor(arr.shape, dtype=dtype, data=arr)

        self.embed = get("model.embed_tokens.weight", np.float16)
        self.lm_head = self.embed if cfg.tied else get("lm_head.weight", np.float16)
        self.norm = get("model.norm.weight", np.float32)
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            layer = Layer(ln1=get(p + "input_layernorm.weight", np.float32),
                          ln2=get(p + "post_attention_layernorm.weight", np.float32))
            if self.fused:
                if p + "self_attn.o_proj.bias" in tensors:
                    raise ValueError("fused layer: o_proj bias not supported (OWL_FUSED_LAYER=0)")
                w = {n: host(p + f"self_attn.{n}.weight", np.float16)
                     for n in ("q_proj", "k_proj", "v_proj", "o_proj")}
                w.update({n: host(p + f"mlp.{n}.weight", np.float16)
                          for n in ("gate_proj", "up_proj", "down_proj")})
                b = [host(p + f"self_attn.{n}.bias", np.float32)
                     if p + f"self_attn.{n}.bias" in tensors
                     else np.zeros(w[n].shape[0], np.float32) for n in ("q_proj", "k_proj", "v_proj")]
                layer.fused = self._fused_base(w, b)
                self.layers.append(layer)
                ctx.flush()
                continue
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                bias = p + f"self_attn.{n}.bias"
                layer.proj[n] = Linear(get(p + f"self_attn.{n}.weight", np.float16),
                                       get(bias, np.float32) if bias in tensors else None)
            for n in ("gate_proj", "up_proj", "down_proj"):
                layer.proj[n] = Linear(get(p + f"mlp.{n}.weight", np.float16))
            self.layers.append(layer)
            ctx.flush()
        if verbose:
            print(f"loaded {self.dir.name}: {cfg.layers} layers, hidden {cfg.hidden}, "
                  f"heads {cfg.heads}/{cfg.kv_heads}, vocab {cfg.vocab}"
                  + (f" ({self._clamped} weights clamped to fp16 range)" if self._clamped else ""))

    # ---- LoRA ---------------------------------------------------------------
    def _proj_shape(self, n: str):
        c = self.cfg
        hq, hkv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        return {"q_proj": (hq, c.hidden), "k_proj": (hkv, c.hidden), "v_proj": (hkv, c.hidden),
                "o_proj": (c.hidden, hq), "gate_proj": (c.ffn, c.hidden),
                "up_proj": (c.ffn, c.hidden), "down_proj": (c.hidden, c.ffn)}[n]

    def _fused_base(self, w: Dict[str, np.ndarray], b: Sequence[np.ndarray]) -> Dict[str, owl.Tensor]:
        """Merged frozen weights of one layer from per-projection host arrays."""
        def up(a, dt):
            a = np.ascontiguousarray(a, dtype=dt)
            return self.ctx.tensor(a.shape, dtype=dt, data=a)
        gate, upw = w["gate_proj"], w["up_proj"]
        return {"w_qkv": up(np.concatenate([w["q_proj"], w["k_proj"], w["v_proj"]]), np.float16),
                "b_qkv": up(np.concatenate(list(b)), np.float32),
                "w_o": up(w["o_proj"], np.float16),
                "w_gu": up(np.stack([gate, upw], 1).reshape(-1, gate.shape[1]), np.float16),
                "w_d": up(w["down_proj"], np.float16)}

    @staticmethod
    def _combine_lora(arrs) -> Dict[str, np.ndarray]:
        """Per-projection (A, B) host arrays -> combined fused-layer adapters."""
        A = {n: np.asarray(a, np.float32) for n, (a, _) in arrs.items()}
        B = {n: np.asarray(b, np.float32) for n, (_, b) in arrs.items()}
        R = A["q_proj"].shape[0]
        return {"a_qkv": np.concatenate([A["q_proj"], A["k_proj"], A["v_proj"]]),
                "b_qkv": np.concatenate([B["q_proj"], B["k_proj"], B["v_proj"]]),
                "a_o": A["o_proj"], "b_o": B["o_proj"],
                "a_gu": np.concatenate([A["gate_proj"], A["up_proj"]]),
                "b_gu": np.stack([B["gate_proj"], B["up_proj"]], 1).reshape(-1, R),
                "a_d": A["down_proj"], "b_d": B["down_proj"]}

    def _split_lora(self, c: Dict[str, np.ndarray]):
        """Inverse of _combine_lora: projection name -> (A, B)."""
        R = c["a_o"].shape[0]
        hq = self.cfg.heads * self.cfg.head_dim
        hkv = self.cfg.kv_heads * self.cfg.head_dim
        aq, bq = c["a_qkv"], c["b_qkv"]
        return {"q_proj": (aq[:R], bq[:hq]), "k_proj": (aq[R:2 * R], bq[hq:hq + hkv]),
                "v_proj": (aq[2 * R:], bq[hq + hkv:]), "o_proj": (c["a_o"], c["b_o"]),
                "gate_proj": (c["a_gu"][:R], c["b_gu"][0::2]),
                "up_proj": (c["a_gu"][R:], c["b_gu"][1::2]),
                "down_proj": (c["a_d"], c["b_d"])}

    def _attach_fused(self, layer: Layer, arrs, scale: float, requires_grad: bool) -> None:
        comb = self._combine_lora(arrs)
        layer.flora = {k: self.ctx.tensor(comb[k].shape, data=np.ascontiguousarray(comb[k]),
                                          requires_grad=requires_grad) for k in FUSED_LORA_KEYS}
        c = self.cfg
        f = layer.fused
        layer.q = owl.QwenLayer(c.hidden, c.ffn, c.heads, c.kv_heads, c.eps, c.rope_theta, scale,
                                [layer.ln1, layer.ln2, f["w_qkv"], f["b_qkv"], f["w_o"], f["w_gu"],
                                 f["w_d"]] + [layer.flora[k] for k in FUSED_LORA_KEYS])

    def _fused_layer(self, layer: Layer) -> owl.QwenLayer:
        if layer.q is None:  # no adapter attached: an inert one (B = 0, scale 0)
            arrs = {}
            for n in TARGETS_ALL:
                o, i = self._proj_shape(n)
                arrs[n] = (np.zeros((4, i), np.float32), np.zeros((o, 4), np.float32))
            self._attach_fused(layer, arrs, 0.0, False)
        return layer.q

    def add_lora(self, rank: int = 16, alpha: float = 32.0,
                 targets: Sequence[str] = TARGETS_ALL, seed: int = 0) -> List[owl.Tensor]:
        """Attach fresh adapters (A kaiming-uniform as in PEFT, B zero)."""
        rng = np.random.default_rng(seed)
        self.lora_rank, self.lora_alpha, self.lora_targets = rank, float(alpha), list(targets)
        self.lora_scale = alpha / rank
        if self.fused:
            if sorted(set(targets), key=TARGETS_ALL.index) != TARGETS_ALL:
                raise ValueError("the fused layer needs LoRA on all 7 projections "
                                 "(set OWL_FUSED_LAYER=0 for other targets)")
            if rank > 16 or rank % 4:
                raise ValueError("the fused layer needs a LoRA rank of 4, 8, 12 or 16 "
                                 "(set OWL_FUSED_LAYER=0 for others)")
            self.lora_targets = list(TARGETS_ALL)
        for layer in self.layers:
            arrs = {}
            for n in self.lora_targets:  # same draws as the unfused path
                out_f, in_f = self._proj_shape(n)
                bound = 1.0 / math.sqrt(in_f)  # kaiming_uniform(a=sqrt(5))
                a = rng.uniform(-bound, bound, (rank, in_f)).astype(np.float32)
                arrs[n] = (a, np.zeros((out_f, rank), np.float32))
            if self.fused:
                self._attach_fused(layer, arrs, self.lora_scale, True)
                continue
            for n, (a, b) in arrs.items():
                layer.proj[n].lora = LoraAdapter(
                    self.ctx.tensor(a.shape, data=a, requires_grad=True),
                    self.ctx.tensor(b.shape, data=b, requires_grad=True), alpha / rank)
        return self.lora_parameters()

    def fuse(self) -> None:
        """Switch a model built with separate projections (and per-projection
        adapters, if any) to fused layers, keeping the current adapter values."""
        if self.fused:
            return
        for layer in self.layers:
            P = layer.proj
            w = {n: P[n].weight.numpy().astype(np.float16) for n in TARGETS_ALL}
            b = [P[n].bias.numpy() if P[n].bias is not None else np.zeros(w[n].shape[0], np.float32)
                 for n in ("q_proj", "k_proj", "v_proj")]
            layer.fused = self._fused_base(w, b)
            lo = P["q_proj"].lora
            if lo is not None:
                self.lora_scale = lo.scale
                arrs = {n: (P[n].lora.a.numpy(), P[n].lora.b.numpy()) for n in TARGETS_ALL}
                self._attach_fused(layer, arrs, lo.scale, True)
            layer.proj = {}
        self.lora_targets = list(TARGETS_ALL)
        self.fused = True

    def lora_parameters(self) -> List[owl.Tensor]:
        out = []
        for layer in self.layers:
            if self.fused:
                if layer.flora is not None and layer.flora["a_o"].requires_grad:
                    out += [layer.flora[k] for k in FUSED_LORA_KEYS]
                continue
            for n in self.lora_targets:
                lo = layer.proj[n].lora
                out += [lo.a, lo.b]
        return out

    @staticmethod
    def _peft_name(i: int, n: str) -> str:
        mod = "self_attn" if n in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        return f"base_model.model.model.layers.{i}.{mod}.{n}"

    def lora_named(self) -> Dict[str, owl.Tensor]:
        """PEFT name -> adapter tensor (separate-projection mode only; fused
        layers hold combined tensors: use lora_arrays / set_lora_arrays)."""
        if self.fused:
            raise RuntimeError("lora_named() needs OWL_FUSED_LAYER=0; use lora_arrays()")
        named = {}
        for i, layer in enumerate(self.layers):
            for n in self.lora_targets:
                lo = layer.proj[n].lora
                named[self._peft_name(i, n) + ".lora_A.weight"] = lo.a
                named[self._peft_name(i, n) + ".lora_B.weight"] = lo.b
        return named

    def lora_arrays(self, grad: bool = False) -> Dict[str, np.ndarray]:
        """PEFT name -> adapter values (or gradients) as host arrays."""
        def get(t):
            if not grad:
                return t.numpy()
            g = t.grad
            return g.numpy() if g is not None else np.zeros(t.shape, np.float32)
        out = {}
        for i, layer in enumerate(self.layers):
            if self.fused:
                parts = self._split_lora({k: get(t) for k, t in layer.flora.items()})
            else:
                parts = {n: (get(layer.proj[n].lora.a), get(layer.proj[n].lora.b))
                         for n in self.lora_targets}
            for n in self.lora_targets:
                a, b = parts[n]
                out[self._peft_name(i, n) + ".lora_A.weight"] = np.ascontiguousarray(a)
                out[self._peft_name(i, n) + ".lora_B.weight"] = np.ascontiguousarray(b)
        return out

    def set_lora_arrays(self, w: Dict[str, np.ndarray]) -> None:
        """Upload PEFT-named adapter values into the attached adapters."""
        def look(k):
            v = w.get(k)
            if v is None:
                v = w.get(k.replace(".weight", ".default.weight"))
            if v is None:
                raise KeyError(f"adapter is missing {k}")
            return np.asarray(v, np.float32)
        for i, layer in enumerate(self.layers):
            arrs = {n: (look(self._peft_name(i, n) + ".lora_A.weight"),
                        look(self._peft_name(i, n) + ".lora_B.weight")) for n in self.lora_targets}
            if self.fused:
                comb = self._combine_lora(arrs)
                for k, t in layer.flora.items():
                    t.upload(np.ascontiguousarray(comb[k]))
            else:
                for n, (a, b) in arrs.items():
                    layer.proj[n].lora.a.upload(a)
                    layer.proj[n].lora.b.upload(b)

    def save_lora(self, out_dir: Path) -> None:
        """Write a PEFT adapter directory."""
        from peft import LoraConfig
        from safetensors.numpy import save_file

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(self.lora_arrays(), str(out_dir / "adapter_model.safetensors"))
        cfg = LoraConfig(task_type="CAUSAL_LM", r=self.lora_rank, lora_alpha=self.lora_alpha,
                         lora_dropout=0.0, target_modules=self.lora_targets, bias="none")
        cfg.base_model_name_or_path = self.model_name
        cfg.save_pretrained(str(out_dir))

    def load_lora(self, path: Path) -> None:
        """Load a PEFT adapter (rank/alpha/targets from its config)."""
        from safetensors.numpy import load_file

        path = Path(path)
        c = json.loads((path / "adapter_config.json").read_text())
        targets = c["target_modules"]
        if isinstance(targets, str):
            targets = [targets]
        self.add_lora(int(c["r"]), float(c["lora_alpha"]), sorted(targets, key=TARGETS_ALL.index))
        self.set_lora_arrays(load_file(str(path / "adapter_model.safetensors")))

    # ---- forward / backward -------------------------------------------------
    def _layer(self, layer: Layer, h: owl.Tensor, T: int, B: int = 1,
               recompute: bool = False) -> owl.Tensor:
        """One decoder layer. recompute=True (checkpoint backward pass): the
        layer's output value is never read, only its graph, so the last
        projection's GEMM is skipped."""
        if self.fused:
            return self._fused_layer(layer).forward(h, owl.RowLayout(
                self.ctx, np.tile(np.arange(T), B), np.repeat(np.arange(1, B + 1) * T, T)))
        cfg = self.cfg
        hd = cfg.head_dim
        rep = cfg.heads // cfg.kv_heads
        p = layer.proj
        n = owl.rms_norm(h, layer.ln1, cfg.eps)
        q = owl.rope(p["q_proj"](n), cfg.heads, hd, T, cfg.rope_theta)
        k = owl.rope(p["k_proj"](n), cfg.kv_heads, hd, T, cfg.rope_theta)
        v = p["v_proj"](n)
        qs = owl.heads_split(q, B, T, cfg.heads, hd)
        ks = owl.heads_split(k, B, T, cfg.kv_heads, hd, rep)
        vs = owl.heads_split(v, B, T, cfg.kv_heads, hd, rep)
        # Attention in fp32: Qwen's q.k products reach ~3e5, past fp16 range,
        # and these bmms are ~1% of the layer's FLOPs.
        with owl.matmul_precision_scope("fp32"):
            scores = owl.reshape(owl.bmm(qs, ks, trans_b=True), (B * cfg.heads * T, T))
        probs = owl.reshape(owl.softmax(scores, causal=True, seq=T, scale=hd ** -0.5),
                            (B * cfg.heads, T, T))
        # P V precision is configurable (probs are in [0, 1]); fp32 by default.
        with owl.matmul_precision_scope(ATTN_PV_PRECISION):
            att = owl.heads_merge(owl.bmm(probs, vs), B, T, cfg.heads, hd)
        h = owl.add(h, p["o_proj"](att))
        n2 = owl.rms_norm(h, layer.ln2, cfg.eps)
        f = owl.silu_mul(p["gate_proj"](n2), p["up_proj"](n2))
        return owl.add(h, p["down_proj"](f, skip_output=recompute))

    def _labels(self, labels: Sequence[int]) -> owl.Tensor:
        # Uploaded before the forward pass: an upload waits for queued GPU work.
        shifted = np.full(len(labels), -1, np.int32)
        lab = np.asarray(labels, np.int64)[1:]
        shifted[:-1] = np.where(lab < 0, -1, lab)
        return self.ctx.tensor(shifted.shape, dtype=np.int32, data=shifted)

    def _head_loss(self, h: owl.Tensor, lab_t: owl.Tensor, norm_count: int) -> owl.Tensor:
        logits = owl.matmul(owl.rms_norm(h, self.norm, self.cfg.eps), self.lm_head, trans_b=True)
        return owl.cross_entropy_masked(logits, lab_t, norm_count)

    def _inputs(self, ids: Sequence[int]) -> List[owl.Tensor]:
        """Run every layer, keeping only each layer's input (detached)."""
        ids_t = self.ctx.tensor((len(ids),), dtype=np.int32, data=np.asarray(ids, np.int32))
        hs = [owl.embedding(self.embed, ids_t)]
        if self.fused:
            lay = owl.RowLayout.causal(self.ctx, [len(ids)])
            for layer in self.layers:
                hs.append(self._fused_layer(layer).forward(hs[-1], lay))
                self.ctx.submit()
            return hs
        for layer in self.layers:
            hs.append(self._layer(layer, hs[-1], len(ids)).detach())
            self.ctx.submit()  # GPU runs this layer while the CPU records the next
        return hs

    def loss(self, ids: Sequence[int], labels: Sequence[int], norm_count: int) -> float:
        """Mean next-token loss (no gradients).

        labels follow the Hugging Face convention (-100 = ignored, unshifted):
        position t is trained to predict labels[t + 1]. The summed loss over
        trained positions is divided by norm_count.
        """
        lab_t = self._labels(labels)
        hs = self._inputs(ids)
        loss = self._head_loss(hs[-1], lab_t, norm_count)
        return float(loss.numpy().sum())

    def batch_loss(self, seqs, norm_count: int, pad_id: int = 0) -> float:
        """loss() summed over several (ids, labels) sequences run as one padded batch."""
        if self.fused:
            ids_t, lay, rows_t, tgts_t = self._pack_rows(seqs)
            h = owl.embedding(self.embed, ids_t)
            for layer in self.layers:
                h = self._fused_layer(layer).forward(h, lay)
                self.ctx.submit()
            if rows_t is None:
                return 0.0
            return float(self._packed_head_loss(h, rows_t, tgts_t, norm_count).numpy().sum())
        ids_t, T, rows_t, tgts_t = self._pack(seqs, pad_id)
        h = owl.embedding(self.embed, ids_t)
        for layer in self.layers:
            h = self._layer(layer, h, T, len(seqs)).detach()
            self.ctx.submit()
        if rows_t is None:
            return 0.0
        return float(self._packed_head_loss(h, rows_t, tgts_t, norm_count).numpy().sum())

    def _pack(self, seqs, pad_id: int = 0):
        """Pad sequences to one [B*T] id batch, plus the flat row index and the
        target of every position that has a label (HF labels: position t is
        trained to predict labels[t + 1]). Rows/targets are None without labels."""
        B = len(seqs)
        T = max(len(i) for i, _ in seqs)
        ids = np.full((B, T), pad_id, np.int32)
        rows, tgts = [], []
        for b, (i, l) in enumerate(seqs):
            ids[b, :len(i)] = i
            lab = np.asarray(l, np.int64)[1:]
            t = np.nonzero(lab >= 0)[0]
            rows.append(b * T + t)
            tgts.append(lab[t])
        rows = np.concatenate(rows).astype(np.int32)
        tgts = np.concatenate(tgts).astype(np.int32)
        ids_t = self.ctx.tensor((B * T,), dtype=np.int32, data=ids.reshape(-1))
        if len(rows) == 0:
            return ids_t, T, None, None
        return (ids_t, T, self.ctx.tensor(rows.shape, dtype=np.int32, data=rows),
                self.ctx.tensor(tgts.shape, dtype=np.int32, data=tgts))

    def _pack_rows(self, seqs):
        """Fused-layer batch: token ids, RowLayout, trained rows and targets
        (rows/targets None without labels). See pack_rows."""
        toks, pos, kend, rows, tgts = pack_rows(seqs, SHARE_PREFIX)
        ids_t = self.ctx.tensor(toks.shape, dtype=np.int32, data=toks.astype(np.int32))
        lay = owl.RowLayout(self.ctx, pos, kend)
        if len(rows) == 0:
            return ids_t, lay, None, None
        return (ids_t, lay, self.ctx.tensor(rows.shape, dtype=np.int32, data=rows.astype(np.int32)),
                self.ctx.tensor(tgts.shape, dtype=np.int32, data=tgts.astype(np.int32)))

    def _packed_head_loss(self, h, rows_t, tgts_t, norm_count: int) -> owl.Tensor:
        """Loss over the labelled rows only (the prompt is most of each
        sequence): one [labelled rows, vocab] head for the whole pack."""
        hs = owl.rms_norm(owl.gather_rows(h, rows_t), self.norm, self.cfg.eps)
        logits = owl.matmul(hs, self.lm_head, trans_b=True)
        return owl.cross_entropy_masked(logits, tgts_t, norm_count)

    def next_logits(self, ids: Sequence[int]) -> np.ndarray:
        """Logits for the token after ids (only the last position is projected)."""
        T = len(ids)
        h = self._inputs(ids)[-1]
        pick = np.zeros((1, T), np.float32)
        pick[0, -1] = 1.0
        last = owl.matmul(self.ctx.tensor(pick.shape, data=pick), h)
        last = owl.rms_norm(last, self.norm, self.cfg.eps)
        return owl.matmul(last, self.lm_head, trans_b=True).numpy()[0]

    def _step_kv(self, ids: Sequence[int], kv_caches, pos0: int) -> np.ndarray:
        """Run T tokens through all layers using temporary FP16 KV caches; return last logits."""
        c = self.cfg
        T = len(ids)
        id_t = self.ctx.tensor((T,), dtype=np.int32, data=np.asarray(ids, np.int32))
        h = owl.embedding(self.embed, id_t)
        scale = 1.0 / math.sqrt(c.head_dim)
        for layer, (kc, vc) in zip(self.layers, kv_caches):
            if self.fused:
                h = self._fused_layer(layer).forward_kv(h, kc, vc, pos0)
            else:
                xn = owl.rms_norm(h, layer.ln1, c.eps)
                P = layer.proj
                q = P["q_proj"](xn)
                k = P["k_proj"](xn)
                v = P["v_proj"](xn)
                owl.rope_pos_(q, c.heads, c.head_dim, pos0, c.rope_theta, 0)
                owl.rope_pos_(k, c.kv_heads, c.head_dim, pos0, c.rope_theta, 0)
                owl.kv_cache_write_(k, v, kc, vc, pos0)
                att = owl.attn_kv(q, kc, vc, c.heads, c.kv_heads, c.head_dim, pos0, scale)
                h = owl.add(h, P["o_proj"](att))
                xn2 = owl.rms_norm(h, layer.ln2, c.eps)
                f = owl.silu_mul(P["gate_proj"](xn2), P["up_proj"](xn2))
                h = owl.add(h, P["down_proj"](f))
        last = owl.slice_rows(h, T - 1, 1) if T > 1 else h
        last = owl.rms_norm(last, self.norm, c.eps)
        return owl.matmul_gguf(last, self.lm_head, c.vocab, c.hidden, 1).numpy()[0]

    def generate_kv(self, ids: Sequence[int], max_new: int = 80,
                    stop: Sequence[int] = (), select_token=None) -> List[int]:
        """Fast KV-cached generation (temporary FP16 cache allocated per call)."""
        c = self.cfg
        max_seq = len(ids) + max_new + 1
        kv_col = c.kv_heads * c.head_dim
        kv_caches = [
            (self.ctx.zeros((max_seq, kv_col), dtype=np.float16),
             self.ctx.zeros((max_seq, kv_col), dtype=np.float16))
            for _ in self.layers
        ]
        stops = set(stop)
        logits = self._step_kv(ids, kv_caches, 0)
        pos = len(ids)
        out: List[int] = []
        for _ in range(max_new):
            nxt = int(select_token(logits, out)) if select_token is not None else int(np.argmax(logits))
            if nxt in stops:
                break
            out.append(nxt)
            if len(out) >= max_new:
                break
            logits = self._step_kv([nxt], kv_caches, pos)
            pos += 1
        return out

    def generate(self, ids: Sequence[int], max_new: int = 80,
                 stop: Sequence[int] = ()) -> List[int]:
        """Greedy decoding with KV cache."""
        return self.generate_kv(ids, max_new, stop=stop)

    # Activation bytes one layer keeps for backward, per token (measured
    # estimate for fp32 activations; scales with hidden/ffn size).
    def _layer_bytes_per_token(self) -> int:
        c = self.cfg
        return 4 * (14 * c.hidden + 6 * c.kv_heads * c.head_dim * (c.heads // c.kv_heads)
                    + 5 * c.ffn)

    def keep_layers(self, T: int, budget_mb: float) -> int:
        """How many final layers can keep their activations (no recompute)."""
        per_layer = T * (self._layer_bytes_per_token() + 8 * self.cfg.heads * T)
        return max(0, min(len(self.layers), int(budget_mb * 2**20 // per_layer)))

    def loss_backward(self, ids: Sequence[int], labels: Sequence[int], norm_count: int,
                      sync: bool = True, keep_mb: float = 0.0):
        """Loss plus LoRA gradients (accumulated into .grad).

        Layers are gradient-checkpointed: the forward keeps only each layer's
        input and backward recomputes one layer at a time. With keep_mb > 0 the
        last layers that fit in that many MiB of activations keep their graph
        instead, skipping their recompute (about a third of their cost).

        Returns the loss as a float, or with sync=False as a GPU tensor whose
        sum is the loss (no CPU/GPU synchronisation inside the step)."""
        if self.fused:
            losses = self.batch_loss_backward([(ids, labels)], norm_count, keep_mb)
            loss = losses[0] if losses else self.ctx.zeros((1,))
            return float(loss.numpy().sum()) if sync else loss
        T = len(ids)
        L = len(self.layers)
        keep = self.keep_layers(T, keep_mb) if keep_mb > 0 else 0
        lab_t = self._labels(labels)
        ids_t = self.ctx.tensor((T,), dtype=np.int32, data=np.asarray(ids, np.int32))
        hs = [owl.embedding(self.embed, ids_t)]
        for layer in self.layers[: L - keep]:
            hs.append(self._layer(layer, hs[-1], T).detach())
            self.ctx.submit()
        x = hs[-1].detach(requires_grad=L - keep > 0)
        h = x
        for layer in self.layers[L - keep:]:
            h = self._layer(layer, h, T)
            self.ctx.submit()
        loss = self._head_loss(h, lab_t, norm_count)
        loss.backward()
        # Drop the kept layers' graph (and the logits) before recomputing the rest.
        loss = loss.detach()
        del h
        g = x.grad if L - keep > 0 else None
        del x
        for i in reversed(range(L - keep)):
            x = hs[i].detach(requires_grad=i > 0)
            y = self._layer(self.layers[i], x, T, recompute=True)
            y.backward(g)
            g = x.grad if i > 0 else None
            del y, x
            hs.pop()
            self.ctx.submit()
        return float(loss.numpy().sum()) if sync else loss


    def batch_loss_backward(self, seqs, norm_count: int, keep_mb: float = 0.0,
                            pad_id: int = 0):
        """loss_backward for several sequences at once (packed into one [B*T]
        batch, padded at the end to the longest; padding is causal-masked out of
        the real tokens and has no labels). Same gradients as calling
        loss_backward per sequence, with B-times larger matmuls. Returns the
        summed loss as a GPU tensor list (sum of .numpy() sums)."""
        if self.fused:
            return self._fused_loss_backward(seqs, norm_count, keep_mb)
        B = len(seqs)
        L = len(self.layers)
        ids_t, T, rows_t, tgts_t = self._pack(seqs, pad_id)
        keep = self.keep_layers(T, keep_mb / B) if keep_mb > 0 else 0
        hs = [owl.embedding(self.embed, ids_t)]
        for layer in self.layers[: L - keep]:
            hs.append(self._layer(layer, hs[-1], T, B).detach())
            self.ctx.submit()
        x = hs[-1].detach(requires_grad=L - keep > 0)
        h = x
        for layer in self.layers[L - keep:]:
            h = self._layer(layer, h, T, B)
            self.ctx.submit()
        losses = []
        if rows_t is not None:
            loss = self._packed_head_loss(h, rows_t, tgts_t, norm_count)
            loss.backward()
            losses.append(loss.detach())
            del loss
        del h
        g = x.grad if L - keep > 0 else None
        del x
        for i in reversed(range(L - keep)):
            x = hs[i].detach(requires_grad=i > 0)
            y = self._layer(self.layers[i], x, T, B, recompute=True)
            y.backward(g)
            g = x.grad if i > 0 else None
            del y, x
            hs.pop()
            self.ctx.submit()
        return losses


    def store_levels(self, tokens: int, keep_mb: float) -> List[int]:
        """Fused mode: the QwenLayer.forward store level of each layer for a
        pack of `tokens` rows. Every layer keeps its low-rank products (level
        1, 7*rank floats per token). keep_mb MiB go first to gate/up
        activations (level 2, 2*ffn halves per token: skips the largest GEMM
        of the backward recompute), then to the rest of the forward (level 3:
        no recompute)."""
        cfg = self.cfg
        L = len(self.layers)
        H, F, hd = cfg.hidden, cfg.ffn, cfg.head_dim
        hq, hkv = cfg.heads * hd, cfg.kv_heads * hd
        gu = tokens * 4 * F
        # n16, q|k|v (fp16), attention out (fp16), h_mid, n2_16, rstds, lse
        rest = tokens * (2 * H + 2 * (hq + 2 * hkv) + 2 * hq + 4 * H + 2 * H + 8 + 4 * cfg.heads)
        budget = max(0.0, keep_mb) * 2**20
        n_gu = min(L, int(budget // gu))
        n_full = min(n_gu, int((budget - n_gu * gu) // rest))
        return [3 if i >= L - n_full else 2 if i >= L - n_gu else 1 for i in range(L)]

    def stored_layers(self, tokens: int, keep_mb: float) -> int:
        """Fused mode: how many layers keep their gate/up activations."""
        return sum(v >= 2 for v in self.store_levels(tokens, keep_mb))

    def _fused_loss_backward(self, seqs, norm_count, keep_mb):
        L = len(self.layers)
        ids_t, lay, rows_t, tgts_t = self._pack_rows(seqs)
        levels = self.store_levels(lay.M, keep_mb)
        qs = [self._fused_layer(layer) for layer in self.layers]
        hs = [owl.embedding(self.embed, ids_t)]
        for i, q in enumerate(qs):
            hs.append(q.forward(hs[-1], lay, store=levels[i]))
            self.ctx.submit()  # GPU runs this layer while the CPU records the next
        losses = []
        if rows_t is None:
            for q in qs:
                q.drop()
            return losses
        x = hs.pop().detach(requires_grad=True)
        loss = self._packed_head_loss(x, rows_t, tgts_t, norm_count)
        loss.backward()
        losses.append(loss.detach())
        g = x.grad
        del loss, x
        for i in reversed(range(L)):
            g = qs[i].backward(hs[i], g, lay, need_dx=i > 0)
            hs.pop()
            self.ctx.submit()
        return losses

def count_targets(labels: Sequence[int]) -> int:
    """Number of trained positions in one HF-style label sequence."""
    return int((np.asarray(labels[1:]) >= 0).sum())
