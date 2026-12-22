"""GGUF v2/v3 inference engine with GPU KV cache and LoRA overlay for OwlCompute.

Supports Q4_K, Q6_K, Q8_0, F16, and F32 quantized weights stored directly in
VRAM (no host dequantization), causal GQA KV-cache attention, and on-the-fly
PEFT or GGUF LoRA adapters. Works with Qwen2/Qwen2.5, Llama/Llama-3, Mistral,
and SmolLM architectures.
"""
from __future__ import annotations

import json
import math
import mmap
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import owlcompute as owl

# GGML tensor type IDs
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14

# (block_elements, block_bytes)
GGML_BLOCK_INFO = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_Q8_0: (32, 34),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
}

# GGUF metadata value types
_GGUF_TYPE_FMT = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


@dataclass
class GGUFTensorInfo:
    name: str
    shape: Tuple[int, ...]  # row-major (reversed from GGUF's inner-first dims)
    ggml_type: int
    offset: int             # byte offset relative to data_offset
    nbytes: int


class GGUFFile:
    """Zero-dependency mmap reader for GGUF v2/v3 files."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.meta: Dict[str, object] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:  # numpy views of the mapping are still alive; GC unmaps later
                pass
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> Tuple[str, int]:
        n, pos = self._read_u64(pos)
        s = self._mm[pos:pos + n].decode("utf-8", errors="replace")
        return s, pos + n

    def _read_val(self, vtype: int, pos: int):
        if vtype == 8:  # STRING
            return self._read_str(pos)
        if vtype == 9:  # ARRAY
            elem_type = struct.unpack_from("<I", self._mm, pos)[0]
            pos += 4
            count, pos = self._read_u64(pos)
            if elem_type in _GGUF_TYPE_FMT:
                fmt = _GGUF_TYPE_FMT[elem_type]
                sz = struct.calcsize(fmt)
                vals = list(struct.unpack_from(f"<{count}{fmt[1:]}", self._mm, pos))
                return vals, pos + count * sz
            if elem_type == 8:  # strings (vocab and merges: hundreds of thousands)
                mm, u64, vals = self._mm, struct.Struct("<Q").unpack_from, []
                for _ in range(count):
                    end = pos + 8 + u64(mm, pos)[0]
                    vals.append(mm[pos + 8:end].decode("utf-8", errors="replace"))
                    pos = end
                return vals, pos
            vals = []
            for _ in range(count):
                v, pos = self._read_val(elem_type, pos)
                vals.append(v)
            return vals, pos
        fmt = _GGUF_TYPE_FMT[vtype]
        return struct.unpack_from(fmt, self._mm, pos)[0], pos + struct.calcsize(fmt)

    def _parse(self) -> None:
        mm = self._mm
        if mm[:4] != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path}")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        pos = 24
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            val, pos = self._read_val(vtype, pos)
            self.meta[key] = val

        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            ndim = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            dims_gguf = struct.unpack_from(f"<{ndim}Q", mm, pos)
            pos += 8 * ndim
            gtype, offset = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            shape = tuple(reversed(dims_gguf))
            numel = 1
            for d in shape:
                numel *= d
            if gtype in GGML_BLOCK_INFO:
                blck, bsz = GGML_BLOCK_INFO[gtype]
                nbytes = (numel // blck) * bsz
            else:
                nbytes = 0
            self.tensors[name] = GGUFTensorInfo(name, shape, gtype, offset, nbytes)

        align = int(self.meta.get("general.alignment", 32))
        self.data_offset = (pos + align - 1) // align * align

    def raw_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        return memoryview(self._mm)[start:start + info.nbytes]

    def f32_array(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        raw = self.raw_bytes(name)
        if info.ggml_type == GGML_F32:
            return np.frombuffer(raw, dtype=np.float32).reshape(info.shape).copy()
        if info.ggml_type == GGML_F16:
            return np.frombuffer(raw, dtype=np.float16).reshape(info.shape).astype(np.float32)
        raise ValueError(f"Expected F32/F16 for {name}, got ggml_type={info.ggml_type}")


def dequant_row_q8_0(row_bytes: np.ndarray) -> np.ndarray:
    """Dequantize one row of GGML Q8_0 blocks (34 bytes / 32 elements) to float32."""
    b = row_bytes.reshape(-1, 34)
    d = b[:, :2].view(np.float16).astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)


def dequant_row_q4_k(row_bytes: np.ndarray) -> np.ndarray:
    """Dequantize one row of GGML Q4_K super-blocks (144 bytes / 256 elements) to float32."""
    b = row_bytes.reshape(-1, 144)
    nb = b.shape[0]
    d = b[:, 0:2].view(np.float16).astype(np.float32).reshape(nb, 1)
    dmin = b[:, 2:4].view(np.float16).astype(np.float32).reshape(nb, 1)
    sc = b[:, 4:16].astype(np.uint32)
    qs = b[:, 16:144]
    out = np.empty((nb, 256), dtype=np.float32)
    for ch in range(4):
        j0, j1 = 2 * ch, 2 * ch + 1
        if j0 < 4:
            s0 = (sc[:, j0] & 63).astype(np.float32)[:, None]
            m0 = (sc[:, j0 + 4] & 63).astype(np.float32)[:, None]
            s1 = (sc[:, j1] & 63).astype(np.float32)[:, None]
            m1 = (sc[:, j1 + 4] & 63).astype(np.float32)[:, None]
        else:
            s0 = ((sc[:, j0 + 4] & 15) | ((sc[:, j0 - 4] >> 6) << 4)).astype(np.float32)[:, None]
            m0 = ((sc[:, j0 + 4] >> 4) | ((sc[:, j0] >> 6) << 4)).astype(np.float32)[:, None]
            s1 = ((sc[:, j1 + 4] & 15) | ((sc[:, j1 - 4] >> 6) << 4)).astype(np.float32)[:, None]
            m1 = ((sc[:, j1 + 4] >> 4) | ((sc[:, j1] >> 6) << 4)).astype(np.float32)[:, None]
        qchunk = qs[:, ch * 32:(ch + 1) * 32]
        out[:, ch * 64:ch * 64 + 32] = d * s0 * (qchunk & 0xF).astype(np.float32) - dmin * m0
        out[:, ch * 64 + 32:ch * 64 + 64] = d * s1 * (qchunk >> 4).astype(np.float32) - dmin * m1
    return out.reshape(-1)


def dequant_row_q5_k(row_bytes: np.ndarray) -> np.ndarray:
    """Dequantize GGML Q5_K super-blocks (176 bytes / 256 elements) to float32."""
    b = row_bytes.reshape(-1, 176)
    nb = b.shape[0]
    d = b[:, 0:2].view(np.float16).astype(np.float32).reshape(nb, 1)
    dmin = b[:, 2:4].view(np.float16).astype(np.float32).reshape(nb, 1)
    sc = b[:, 4:16].astype(np.uint32)
    qh = b[:, 16:48].astype(np.uint32)
    qs = b[:, 48:176].astype(np.uint32)
    out = np.empty((nb, 256), dtype=np.float32)
    for ch in range(4):
        j0, j1 = 2 * ch, 2 * ch + 1
        if j0 < 4:
            s0, m0 = sc[:, j0] & 63, sc[:, j0 + 4] & 63
            s1, m1 = sc[:, j1] & 63, sc[:, j1 + 4] & 63
        else:
            s0 = (sc[:, j0 + 4] & 15) | ((sc[:, j0 - 4] >> 6) << 4)
            m0 = (sc[:, j0 + 4] >> 4) | ((sc[:, j0] >> 6) << 4)
            s1 = (sc[:, j1 + 4] & 15) | ((sc[:, j1 - 4] >> 6) << 4)
            m1 = (sc[:, j1 + 4] >> 4) | ((sc[:, j1] >> 6) << 4)
        q = qs[:, ch * 32:(ch + 1) * 32]
        lo = (q & 0xF) + (((qh >> (2 * ch)) & 1) << 4)
        hi = (q >> 4) + (((qh >> (2 * ch + 1)) & 1) << 4)
        out[:, ch * 64:ch * 64 + 32] = d * s0[:, None] * lo - dmin * m0[:, None]
        out[:, ch * 64 + 32:ch * 64 + 64] = d * s1[:, None] * hi - dmin * m1[:, None]
    return out.reshape(-1)


def dequant_row_q6_k(row_bytes: np.ndarray) -> np.ndarray:
    """Dequantize one row of GGML Q6_K super-blocks (210 bytes / 256 elements) to float32."""
    b = row_bytes.reshape(-1, 210)
    nb = b.shape[0]
    ql = b[:, 0:128].astype(np.uint32)
    qh = b[:, 128:192].astype(np.uint32)
    scales = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].view(np.float16).astype(np.float32).reshape(nb, 1)
    out = np.empty((nb, 256), dtype=np.float32)
    for h in range(2):
        ql0 = ql[:, h * 64:h * 64 + 32]
        ql1 = ql[:, h * 64 + 32:h * 64 + 64]
        qhv = qh[:, h * 32:h * 32 + 32]
        q1 = ((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)).astype(np.int32) - 32
        sc = scales[:, h * 8:h * 8 + 8]
        # is = 0 for l=0..15, 1 for l=16..31
        for half_l, sl in ((0, slice(0, 16)), (1, slice(16, 32))):
            out[:, h * 128 + sl.start:h * 128 + sl.stop] = d * sc[:, half_l + 0:half_l + 1] * q1[:, sl]
            out[:, h * 128 + 32 + sl.start:h * 128 + 32 + sl.stop] = d * sc[:, half_l + 2:half_l + 3] * q2[:, sl]
            out[:, h * 128 + 64 + sl.start:h * 128 + 64 + sl.stop] = d * sc[:, half_l + 4:half_l + 5] * q3[:, sl]
            out[:, h * 128 + 96 + sl.start:h * 128 + 96 + sl.stop] = d * sc[:, half_l + 6:half_l + 7] * q4[:, sl]
    return out.reshape(-1)


def sample_top_p(logits: np.ndarray, temperature: float, top_p: float,
                 rng: np.random.Generator) -> int:
    """Nucleus sampling without sorting the vocabulary.

    Tokens with p <= (1 - top_p) / vocab hold less than 1 - top_p together, so the nucleus lies
    entirely among the rest: usually a few hundred candidates instead of 150-250K."""
    z = np.asarray(logits, dtype=np.float32)
    p = np.exp((z - z.max()) / np.float32(temperature))
    total = float(p.sum(dtype=np.float64))
    idx = np.flatnonzero(p > max(0.0, 1.0 - top_p) * total / p.size)
    q = p[idx].astype(np.float64)
    order = np.argsort(-q)
    cdf = np.cumsum(q[order])
    cut = min(int(np.searchsorted(cdf, top_p * total)) + 1, order.size)
    r = rng.random() * cdf[cut - 1]
    pick = min(int(np.searchsorted(cdf[:cut], r, side="right")), cut - 1)
    return int(idx[order[pick]])


class GGUFLinear:
    """Quantized linear projection on GPU with optional bias and LoRA overlay."""

    def __init__(self, ctx: owl.Context, gf: GGUFFile, w_name: str,
                 b_name: Optional[str] = None):
        info = gf.tensors[w_name]
        self.N, self.K = info.shape
        self.ggml_type = info.ggml_type
        raw = gf.raw_bytes(w_name)
        if self.ggml_type == GGML_F32:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(self.N, self.K)
            self.w = ctx.tensor((self.N, self.K), dtype=np.float32, data=arr)
        elif self.ggml_type == GGML_F16:
            arr = np.frombuffer(raw, dtype=np.float16).reshape(self.N, self.K)
            self.w = ctx.tensor((self.N, self.K), dtype=np.float16, data=arr)
        elif self.ggml_type in (GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K):
            arr = np.frombuffer(raw, dtype=np.int8)
            self.w = ctx.tensor((arr.size,), dtype=np.int8, data=arr)
        else:
            raise ValueError(f"Unsupported GGUF tensor type {self.ggml_type} for {w_name}")
        self.bias: Optional[owl.Tensor] = None
        if b_name and b_name in gf.tensors:
            self.bias = ctx.tensor((self.N,), dtype=np.float32, data=gf.f32_array(b_name))
        self.lora_a: Optional[owl.Tensor] = None  # [R, K] fp32
        self.lora_b: Optional[owl.Tensor] = None  # [N, R] fp32
        self.lora_scale: float = 0.0

    def set_lora(self, ctx: owl.Context, a: np.ndarray, b: np.ndarray, scale: float) -> None:
        self.lora_a = ctx.tensor(a.shape, dtype=np.float32, data=a.astype(np.float32, copy=False))
        self.lora_b = ctx.tensor(b.shape, dtype=np.float32, data=b.astype(np.float32, copy=False))
        self.lora_scale = float(scale)

    def clear_lora(self) -> None:
        self.lora_a = None
        self.lora_b = None
        self.lora_scale = 0.0

    @classmethod
    def from_array(cls, ctx: owl.Context, w_arr: np.ndarray, ggml_type: int,
                   b_arr: Optional[np.ndarray] = None) -> "GGUFLinear":
        obj = cls.__new__(cls)
        obj.N, obj.K = int(w_arr.shape[0]), int(w_arr.shape[1])
        obj.ggml_type = int(ggml_type)
        dt = np.float16 if ggml_type == GGML_F16 else np.float32
        arr = np.ascontiguousarray(w_arr, dtype=dt)
        obj.w = ctx.tensor((obj.N, obj.K), dtype=dt, data=arr)
        obj.bias = (ctx.tensor((obj.N,), dtype=np.float32, data=np.ascontiguousarray(b_arr, np.float32))
                    if b_arr is not None else None)
        obj.lora_a = None
        obj.lora_b = None
        obj.lora_scale = 0.0
        return obj

    def __call__(self, x: owl.Tensor) -> owl.Tensor:
        y = owl.matmul_gguf(x, self.w, self.N, self.K, self.ggml_type, self.bias)
        if self.lora_a is not None and self.lora_b is not None:
            ax = owl.matmul(x, self.lora_a, trans_b=True)
            y = owl.lora_add(y, ax, self.lora_b, self.lora_scale)
        return y


def _peek_arch(path: str | Path) -> str:
    """general.architecture without parsing the vocabulary (writers put it first)."""
    with Path(path).open("rb") as f:
        head = f.read(4096)
    key = b"general.architecture"
    if head[:4] == b"GGUF" and head[24:52] == struct.pack("<Q", len(key)) + key:
        vtype, n = struct.unpack_from("<IQ", head, 52)
        if vtype == 8 and 64 + n <= len(head):
            return head[64:64 + n].decode("utf-8", errors="replace")
    with GGUFFile(path) as gf:
        return str(gf.meta.get("general.architecture", ""))


class GGUFLayer:
    def __init__(self, ctx: owl.Context, gf: GGUFFile, idx: int, max_seq: int,
                 kv_heads: int, head_dim: int):
        p = f"blk.{idx}"
        self.ln1 = ctx.tensor(gf.tensors[f"{p}.attn_norm.weight"].shape,
                              data=gf.f32_array(f"{p}.attn_norm.weight"))
        self.ln2 = ctx.tensor(gf.tensors[f"{p}.ffn_norm.weight"].shape,
                              data=gf.f32_array(f"{p}.ffn_norm.weight"))
        self.wq = GGUFLinear(ctx, gf, f"{p}.attn_q.weight", f"{p}.attn_q.bias")
        self.wk = GGUFLinear(ctx, gf, f"{p}.attn_k.weight", f"{p}.attn_k.bias")
        self.wv = GGUFLinear(ctx, gf, f"{p}.attn_v.weight", f"{p}.attn_v.bias")
        self.wo = GGUFLinear(ctx, gf, f"{p}.attn_output.weight", f"{p}.attn_output.bias")
        self.wgate = GGUFLinear(ctx, gf, f"{p}.ffn_gate.weight")
        self.wup = GGUFLinear(ctx, gf, f"{p}.ffn_up.weight")
        self.wdown = GGUFLinear(ctx, gf, f"{p}.ffn_down.weight")
        self.k_cache = ctx.zeros((max_seq, kv_heads * head_dim), dtype=np.float16)
        self.v_cache = ctx.zeros((max_seq, kv_heads * head_dim), dtype=np.float16)
        qn_name = f"{p}.attn_q_norm.weight"
        kn_name = f"{p}.attn_k_norm.weight"
        self.q_norm = ctx.tensor(gf.tensors[qn_name].shape, data=gf.f32_array(qn_name)) if qn_name in gf.tensors else None
        self.k_norm = ctx.tensor(gf.tensors[kn_name].shape, data=gf.f32_array(kn_name)) if kn_name in gf.tensors else None


class GGUFModel:
    """Llama / Qwen2 / Mistral GGUF model runner with GPU KV cache & LoRA overlay.

    Qwen3.5 hybrid files (arch `qwen35`) transparently return a Qwen35GGUFModel instead."""

    def __new__(cls, ctx=None, gguf_path=None, *args, **kwargs):
        if cls is GGUFModel and gguf_path is not None:
            arch = _peek_arch(gguf_path)
            if arch == "qwen35":
                from owlcompute.qwen35 import Qwen35GGUFModel
                return super().__new__(Qwen35GGUFModel)
        return super().__new__(cls)

    def __init__(self, ctx: owl.Context, gguf_path: str | Path, max_seq: int = 2048,
                 verbose: bool = True):
        self.ctx = ctx
        self.max_seq = max_seq
        self.pos = 0
        t0 = time.perf_counter()
        with GGUFFile(gguf_path) as gf:
            arch = str(gf.meta.get("general.architecture", "llama"))
            self.arch = arch
            self.n_layers = int(gf.meta[f"{arch}.block_count"])
            self.hidden = int(gf.meta[f"{arch}.embedding_length"])
            self.heads = int(gf.meta[f"{arch}.attention.head_count"])
            self.kv_heads = int(gf.meta.get(f"{arch}.attention.head_count_kv", self.heads))
            self.head_dim = int(gf.meta.get(f"{arch}.attention.key_length",
                                            self.hidden // self.heads))
            self.eps = float(gf.meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
            self.theta = float(gf.meta.get(f"{arch}.rope.freq_base", 10000.0))
            # Qwen2/Qwen3/Gemma use NeoX rotate-half (mode=0); Llama/Mistral GGUF use interleaved (mode=1)
            self.rope_mode = 0 if arch in ("qwen2", "qwen2moe", "qwen3", "qwen3moe", "gemma", "gemma2") else 1
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.eos_id = int(gf.meta.get("tokenizer.ggml.eos_token_id", 2))
            self.bos_id = int(gf.meta.get("tokenizer.ggml.bos_token_id", 1))
            self.tokens: List[str] = list(gf.meta.get("tokenizer.ggml.tokens", []))

            # Embedding table: keep raw bytes for CPU row lookup (or F16 GPU table)
            emb_info = gf.tensors["token_embd.weight"]
            self.vocab = emb_info.shape[0]
            self._emb_type = emb_info.ggml_type
            self._emb_bytes = np.frombuffer(gf.raw_bytes("token_embd.weight"), dtype=np.uint8).copy()
            self._emb_gpu = None
            if emb_info.ggml_type == GGML_F16:
                self._emb_gpu = ctx.tensor(emb_info.shape, dtype=np.float16,
                                           data=self._emb_bytes.view(np.float16).reshape(emb_info.shape))

            # Output head (tied to token_embd if output.weight is absent)
            out_name = "output.weight" if "output.weight" in gf.tensors else "token_embd.weight"
            self.lm_head = GGUFLinear(ctx, gf, out_name)
            self.final_norm = ctx.tensor(gf.tensors["output_norm.weight"].shape,
                                         data=gf.f32_array("output_norm.weight"))
            self.layers = [
                GGUFLayer(ctx, gf, i, max_seq, self.kv_heads, self.head_dim)
                for i in range(self.n_layers)
            ]
            # Build C++ zero-overhead decode runner when embedding is Q4_K or F16 (tied or separate)
            self._runner: Optional[owl.GGUFRunner] = None
            self._has_lora = False
            if self._emb_type in (GGML_Q4_K, GGML_F16):
                if self._emb_type == GGML_F16:
                    emb_t = self._emb_gpu
                else:
                    emb_t = self.lm_head.w if out_name == "token_embd.weight" else ctx.tensor(
                        (self._emb_bytes.size,), dtype=np.int8, data=self._emb_bytes.view(np.int8))
                    self._emb_q4k_gpu = emb_t
                ffn = self.layers[0].wgate.N
                r = owl.GGUFRunner(
                    ctx, self.n_layers, self.hidden, ffn, self.heads, self.kv_heads,
                    self.head_dim, self.vocab, self.eps, self.theta, self.rope_mode,
                    emb_t, self._emb_type, self.final_norm, self.lm_head.w, self.lm_head.ggml_type,
                )
                for i, L in enumerate(self.layers):
                    r.set_layer(
                        i,
                        [L.ln1, L.ln2, L.wq.w, L.wq.bias, L.wk.w, L.wk.bias, L.wv.w, L.wv.bias,
                         L.wo.w, L.wo.bias, L.wgate.w, L.wup.w, L.wdown.w, L.k_cache, L.v_cache,
                         L.q_norm, L.k_norm],
                        [L.wq.ggml_type, L.wk.ggml_type, L.wv.ggml_type, L.wo.ggml_type,
                         L.wgate.ggml_type, L.wup.ggml_type, L.wdown.ggml_type],
                    )
                self._runner = r
        alloc, _ = ctx.memory()
        if verbose:
            print(f"[owl-gguf] loaded {Path(gguf_path).name} ({self.arch}, {self.n_layers}L, "
                  f"H={self.hidden}, heads={self.heads}/{self.kv_heads}, vocab={self.vocab}) "
                  f"in {time.perf_counter() - t0:.2f}s, VRAM {alloc / 2**30:.2f} GiB", flush=True)

    _RUNNER_SLOTS = {
        "wq": 0, "wk": 1, "wv": 2, "wo": 3, "wgate": 4, "wup": 5, "wdown": 6,
    }

    def _apply_lora_layer(self, idx: int, attr: str, a: np.ndarray, b: np.ndarray, sc: float) -> bool:
        self._prefix_ids = ()
        lin = getattr(self.layers[idx], attr)
        lin.set_lora(self.ctx, a, b, sc)
        if self._runner is not None and attr in self._RUNNER_SLOTS:
            self._runner.set_lora(idx, self._RUNNER_SLOTS[attr], lin.lora_a, lin.lora_b, sc)
            return True
        return False

    def clear_lora(self) -> None:
        """Detach all LoRA adapters from every layer and the C++ runner."""
        self._prefix_ids = ()
        for i, layer in enumerate(self.layers):
            for attr, slot in self._RUNNER_SLOTS.items():
                lin = getattr(layer, attr, None)
                if lin is not None:
                    lin.clear_lora()
                if self._runner is not None:
                    self._runner.set_lora(i, slot, None, None, 0.0)
            for extra in ("wqkv", "wz", "wout"):
                lin = getattr(layer, extra, None)
                if lin is not None:
                    lin.clear_lora()
        self._has_lora = False

    @classmethod
    def from_hf(cls, ctx: owl.Context, model: str | Path, max_seq: int = 2048,
                verbose: bool = True) -> "GGUFModel":
        """Load a HuggingFace safetensors Qwen2/Qwen3 checkpoint directly in FP16 with KV cache."""
        from safetensors import safe_open
        import torch
        from owlcompute.qwen import QwenConfig, resolve_model_dir

        t0 = time.perf_counter()
        model_dir = resolve_model_dir(str(model))
        cfg = QwenConfig.from_dir(model_dir)
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files in {model_dir}")
        tensors = {}
        for f in files:
            h = safe_open(str(f), framework="pt")
            for k in h.keys():
                tensors[k] = (h, k)

        def arr(name: str, fp16: bool = True) -> np.ndarray:
            h, k = tensors[name]
            t = h.get_tensor(k).float()
            if fp16:
                t = t.clamp(-65000, 65000).to(torch.float16)
            return np.ascontiguousarray(t.numpy())

        m = cls.__new__(cls)
        m.ctx = ctx
        m.max_seq = int(max_seq)
        m.pos = 0
        m.arch = "qwen3" if "model.layers.0.self_attn.q_norm.weight" in tensors else "qwen2"
        m.n_layers = cfg.layers
        m.hidden = cfg.hidden
        m.heads = cfg.heads
        m.kv_heads = cfg.kv_heads
        m.head_dim = cfg.head_dim
        m.eps = cfg.eps
        m.theta = cfg.rope_theta
        m.rope_mode = 0
        m.scale = 1.0 / math.sqrt(cfg.head_dim)
        m.vocab = cfg.vocab
        m._emb_type = GGML_F16
        m._emb_bytes = None
        emb_np = arr("model.embed_tokens.weight", fp16=True)
        m._emb_gpu = ctx.tensor(emb_np.shape, dtype=np.float16, data=emb_np)
        if cfg.tied or "lm_head.weight" not in tensors:
            m.lm_head = GGUFLinear.from_array(ctx, emb_np, GGML_F16)
            m.lm_head.w = m._emb_gpu
        else:
            m.lm_head = GGUFLinear.from_array(ctx, arr("lm_head.weight", fp16=True), GGML_F16)
        m.final_norm = ctx.tensor((cfg.hidden,), dtype=np.float32,
                                  data=arr("model.norm.weight", fp16=False))

        m.layers = []
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            L = GGUFLayer.__new__(GGUFLayer)
            L.ln1 = ctx.tensor((cfg.hidden,), dtype=np.float32,
                               data=arr(p + "input_layernorm.weight", fp16=False))
            L.ln2 = ctx.tensor((cfg.hidden,), dtype=np.float32,
                               data=arr(p + "post_attention_layernorm.weight", fp16=False))
            for proj, attr in (("q_proj", "wq"), ("k_proj", "wk"), ("v_proj", "wv"), ("o_proj", "wo")):
                wn = f"{p}self_attn.{proj}.weight"
                bn = f"{p}self_attn.{proj}.bias"
                b = arr(bn, fp16=False) if bn in tensors else None
                setattr(L, attr, GGUFLinear.from_array(ctx, arr(wn, fp16=True), GGML_F16, b))
            for proj, attr in (("gate_proj", "wgate"), ("up_proj", "wup"), ("down_proj", "wdown")):
                setattr(L, attr, GGUFLinear.from_array(
                    ctx, arr(f"{p}mlp.{proj}.weight", fp16=True), GGML_F16))
            L.k_cache = ctx.zeros((m.max_seq, cfg.kv_heads * cfg.head_dim), dtype=np.float16)
            L.v_cache = ctx.zeros((m.max_seq, cfg.kv_heads * cfg.head_dim), dtype=np.float16)
            qn = p + "self_attn.q_norm.weight"
            kn = p + "self_attn.k_norm.weight"
            L.q_norm = ctx.tensor(tensors[qn][0].get_tensor(qn).shape, dtype=np.float32,
                                  data=arr(qn, fp16=False)) if qn in tensors else None
            L.k_norm = ctx.tensor(tensors[kn][0].get_tensor(kn).shape, dtype=np.float32,
                                  data=arr(kn, fp16=False)) if kn in tensors else None
            m.layers.append(L)

        m._has_lora = False
        r = owl.GGUFRunner(
            ctx, m.n_layers, m.hidden, cfg.ffn, m.heads, m.kv_heads, m.head_dim, m.vocab,
            m.eps, m.theta, m.rope_mode, m._emb_gpu, GGML_F16, m.final_norm, m.lm_head.w,
            GGML_F16,
        )
        for i, L in enumerate(m.layers):
            r.set_layer(
                i,
                [L.ln1, L.ln2, L.wq.w, L.wq.bias, L.wk.w, L.wk.bias, L.wv.w, L.wv.bias,
                 L.wo.w, L.wo.bias, L.wgate.w, L.wup.w, L.wdown.w, L.k_cache, L.v_cache,
                 L.q_norm, L.k_norm],
                [L.wq.ggml_type, L.wk.ggml_type, L.wv.ggml_type, L.wo.ggml_type,
                 L.wgate.ggml_type, L.wup.ggml_type, L.wdown.ggml_type],
            )
        m._runner = r
        m.eos_id = int(json.loads((model_dir / "config.json").read_text(encoding="utf-8")).get("eos_token_id", 151645)
                       if not isinstance(json.loads((model_dir / "config.json").read_text(encoding="utf-8")).get("eos_token_id", 151645), list)
                       else json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["eos_token_id"][0])
        m.bos_id = 1
        m.tokens = []
        alloc, _ = ctx.memory()
        if verbose:
            print(f"[owl-hf] loaded {model_dir.name} ({m.arch}, {m.n_layers}L, H={m.hidden}, "
                  f"heads={m.heads}/{m.kv_heads}, vocab={m.vocab}) in {time.perf_counter() - t0:.2f}s, "
                  f"VRAM {alloc / 2**30:.2f} GiB", flush=True)
        return m

    def load_lora(self, path: str | Path, scale: Optional[float] = None) -> int:
        """Overlay a PEFT directory or GGUF LoRA adapter onto all matching linear layers."""
        p = Path(path)
        applied = 0
        all_on_runner = self._runner is not None
        if p.is_file() and p.suffix == ".gguf":
            with GGUFFile(p) as lf:
                alpha = float(lf.meta.get("adapter.lora.alpha", 1.0))
                pairs: Dict[str, Dict[str, np.ndarray]] = {}
                for name in lf.tensors:
                    if name.endswith(".lora_a"):
                        base = name[:-7]
                        pairs.setdefault(base, {})["a"] = lf.f32_array(name)
                    elif name.endswith(".lora_b"):
                        base = name[:-7]
                        pairs.setdefault(base, {})["b"] = lf.f32_array(name)
                for base, ab in pairs.items():
                    if "a" not in ab or "b" not in ab:
                        continue
                    resolved = self._resolve_gguf_target(base)
                    if resolved is None:
                        continue
                    idx, attr, lin = resolved
                    a, b = ab["a"], ab["b"]
                    # GGUF stores lora_a as [R, K] and lora_b as [N, R] (or transposed)
                    if a.shape == (lin.K, b.shape[1]):
                        a = a.T
                    if b.shape == (a.shape[0], lin.N):
                        b = b.T
                    sc = scale if scale is not None else (alpha / a.shape[0])
                    if not self._apply_lora_layer(idx, attr, a, b, sc):
                        all_on_runner = False
                    applied += 1
        else:
            from safetensors.numpy import load_file
            cfg = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
            r = int(cfg["r"])
            sc = scale if scale is not None else float(cfg["lora_alpha"]) / r
            st = load_file(str(p / "adapter_model.safetensors"))
            mapping = {
                "self_attn.q_proj": "wq", "self_attn.k_proj": "wk",
                "self_attn.v_proj": "wv", "self_attn.o_proj": "wo",
                "linear_attn.in_proj_qkv": "wqkv", "linear_attn.in_proj_z": "wz",
                "linear_attn.out_proj": "wout",
                "mlp.gate_proj": "wgate", "mlp.up_proj": "wup", "mlp.down_proj": "wdown",
            }
            for i, layer in enumerate(self.layers):
                for hf_name, attr in mapping.items():
                    if not hasattr(layer, attr):
                        continue
                    ka = f"base_model.model.model.layers.{i}.{hf_name}.lora_A.weight"
                    kb = f"base_model.model.model.layers.{i}.{hf_name}.lora_B.weight"
                    if ka in st and kb in st:
                        if not self._apply_lora_layer(i, attr, st[ka], st[kb], sc):
                            all_on_runner = False
                        applied += 1
        if applied > 0:
            self._has_lora = not all_on_runner
        return applied

    def _resolve_gguf_target(self, base: str) -> Optional[Tuple[int, str, GGUFLinear]]:
        parts = base.split(".")
        if len(parts) < 3 or parts[0] != "blk":
            return None
        idx = int(parts[1])
        if idx >= len(self.layers):
            return None
        table = {
            "attn_q": "wq", "attn_k": "wk", "attn_v": "wv", "attn_output": "wo",
            "ffn_gate": "wgate", "ffn_up": "wup", "ffn_down": "wdown",
        }
        attr = table.get(parts[2])
        lin = getattr(self.layers[idx], attr, None) if attr else None
        return (idx, attr, lin) if lin is not None else None

    def _resolve_gguf_linear(self, base: str) -> Optional[GGUFLinear]:
        resolved = self._resolve_gguf_target(base)
        return resolved[2] if resolved is not None else None

    # Tokens whose cache entries generate() may reuse; anything else that resets the cache
    # (or changes the weights) clears it.
    _prefix_ids: Sequence[int] = ()

    def reset_cache(self) -> None:
        self.pos = 0
        self._prefix_ids = ()

    def _reuse_prefix(self, ids: Sequence[int]) -> int:
        """Rewind to the longest cached prefix of ids and return its length (< len(ids))."""
        n, limit = 0, min(len(self._prefix_ids), len(ids) - 1)
        while n < limit and self._prefix_ids[n] == ids[n]:
            n += 1
        # Later positions are about to be overwritten, even if this call then fails.
        self._prefix_ids = list(self._prefix_ids[:n])
        self.pos = n
        return n

    def _remember_prompt(self, ids: Sequence[int]) -> None:
        """Called right after the prompt is prefilled."""
        self._prefix_ids = list(ids)

    def _remember_output(self, out: Sequence[int]) -> None:
        """Generated tokens that were fed back are cached too (positions 0 .. pos - 1)."""
        n = len(self._prefix_ids)
        self._prefix_ids = list(self._prefix_ids) + list(out[:max(0, self.pos - n)])

    def _embed(self, ids: Sequence[int]) -> owl.Tensor:
        if self._emb_gpu is not None:
            id_t = self.ctx.tensor((len(ids),), dtype=np.int32, data=np.asarray(ids, dtype=np.int32))
            return owl.embedding(self._emb_gpu, id_t)
        blck, bsz = GGML_BLOCK_INFO[self._emb_type]
        row_bytes = (self.hidden // blck) * bsz
        rows = np.empty((len(ids), self.hidden), dtype=np.float32)
        for i, tid in enumerate(ids):
            rb = self._emb_bytes[tid * row_bytes:(tid + 1) * row_bytes]
            if self._emb_type == GGML_F32:
                rows[i] = rb.view(np.float32)
            elif self._emb_type == GGML_Q8_0:
                rows[i] = dequant_row_q8_0(rb)
            elif self._emb_type == GGML_Q4_K:
                rows[i] = dequant_row_q4_k(rb)
            elif self._emb_type == GGML_Q6_K:
                rows[i] = dequant_row_q6_k(rb)
            else:
                raise ValueError(f"Unsupported embedding type {self._emb_type}")
        return self.ctx.tensor((len(ids), self.hidden), dtype=np.float32, data=rows)

    def forward(self, ids: Sequence[int]) -> np.ndarray:
        """Run prefill (len(ids) > 1) or single-token decode (len(ids) == 1); returns last logits."""
        T = len(ids)
        pos0 = self.pos
        if pos0 + T > self.max_seq:
            raise RuntimeError(f"Sequence length {pos0 + T} exceeds max_seq={self.max_seq}")
        if self._runner is not None and not self._has_lora and T > 1:
            if T <= 1024:
                logits = self._runner.prefill(ids, pos0, self.vocab)
                self.pos += T
                return logits
            logits = None
            for off in range(0, T, 512):
                chunk = ids[off:off + 512]
                logits = self._runner.prefill(chunk, self.pos, self.vocab)
                self.pos += len(chunk)
            return logits
        if self._runner is not None and not self._has_lora:
            logits = self._runner.decode_logits(ids[0], pos0, self.vocab)
            self.pos += 1
            return logits
        h = self._embed(ids)
        for layer in self.layers:
            xn = owl.rms_norm(h, layer.ln1, self.eps)
            q = layer.wq(xn)
            k = layer.wk(xn)
            v = layer.wv(xn)
            if layer.q_norm is not None and layer.k_norm is not None:
                q = owl.rms_norm(q.reshape((T * self.heads, self.head_dim)), layer.q_norm, self.eps).reshape((T, self.heads * self.head_dim))
                k = owl.rms_norm(k.reshape((T * self.kv_heads, self.head_dim)), layer.k_norm, self.eps).reshape((T, self.kv_heads * self.head_dim))
            owl.rope_pos_(q, self.heads, self.head_dim, pos0, self.theta, self.rope_mode)
            owl.rope_pos_(k, self.kv_heads, self.head_dim, pos0, self.theta, self.rope_mode)
            owl.kv_cache_write_(k, v, layer.k_cache, layer.v_cache, pos0)
            att = owl.attn_kv(q, layer.k_cache, layer.v_cache, self.heads, self.kv_heads,
                              self.head_dim, pos0, self.scale)
            h = owl.add(h, layer.wo(att))
            xn2 = owl.rms_norm(h, layer.ln2, self.eps)
            f = owl.silu_mul(layer.wgate(xn2), layer.wup(xn2))
            h = owl.add(h, layer.wdown(f))
        self.pos += T
        h_last = owl.slice_rows(h, T - 1, 1) if T > 1 else h
        h_last = owl.rms_norm(h_last, self.final_norm, self.eps)
        logits = self.lm_head(h_last)
        return logits.numpy()[0]

    def decode_greedy(self, token_id: int) -> int:
        """Fast C++ single-token greedy decode step (1 command buffer, 4-byte download)."""
        if self._runner is not None and not self._has_lora:
            nxt = self._runner.decode_greedy(token_id, self.pos)
            self.pos += 1
            return nxt
        logits = self.forward([token_id])
        return int(np.argmax(logits))

    def decode_greedy_batch(self, first_token_id: int, n_tokens: int) -> List[int]:
        """GPU-chained greedy decode for n_tokens (zero CPU-GPU sync between tokens)."""
        if self._runner is not None and not self._has_lora:
            ids = self._runner.decode_greedy_batch(first_token_id, self.pos, n_tokens)
            self.pos += n_tokens
            return ids
        res: List[int] = []
        tok = first_token_id
        for _ in range(n_tokens):
            tok = self.decode_greedy(tok)
            res.append(tok)
        return res

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int = 128,
                 temperature: float = 0.0, top_p: float = 0.9,
                 stop_ids: Optional[Sequence[int]] = None,
                 on_token: Optional[Callable[[int], None]] = None,
                 select_token: Optional[Callable[[np.ndarray, List[int]], int]] = None
                 ) -> Tuple[List[int], float, float]:
        """Generate tokens with KV cache. Returns (new_ids, prefill_tok_s, decode_tok_s).

        A prompt that starts like the previous call's (a growing chat, a shared system prompt)
        only prefills the part that differs."""
        stops = set(stop_ids) if stop_ids is not None else {self.eos_id}
        t0 = time.perf_counter()
        reused = self._reuse_prefix(prompt_ids)
        n_prefill = len(prompt_ids) - reused
        logits = self.forward(prompt_ids[reused:])
        t_pre = time.perf_counter() - t0
        self._remember_prompt(prompt_ids)

        out: List[int] = []
        t_dec0 = time.perf_counter()
        rng = np.random.default_rng()
        use_fast_greedy = (
            select_token is None and temperature <= 0.0
            and self._runner is not None and not self._has_lora
        )
        if select_token is not None:
            nxt = int(select_token(logits, out))
        else:
            nxt = int(np.argmax(logits)) if temperature <= 0.0 else -1

        if use_fast_greedy and on_token is None:
            # GPU-chained batch greedy decode (16-token chunks when checking stops, else full batch)
            if nxt not in stops and max_new_tokens > 0:
                out.append(nxt)
                chunk = 16 if stops else max_new_tokens - 1
                while len(out) < max_new_tokens:
                    n_step = min(chunk, max_new_tokens - len(out), self.max_seq - self.pos)
                    if n_step <= 0:
                        break
                    batch = self.decode_greedy_batch(nxt, n_step)
                    stopped = False
                    for tid in batch:
                        if tid in stops:
                            stopped = True
                            break
                        out.append(tid)
                        nxt = tid
                    if stopped:
                        break
            t_dec = time.perf_counter() - t_dec0
            self._remember_output(out)
            pre_tps = n_prefill / max(t_pre, 1e-9)
            dec_tps = max(len(out) - 1, 1) / max(t_dec, 1e-9)
            return out, pre_tps, dec_tps

        for _ in range(max_new_tokens):
            if select_token is None and temperature > 0.0:
                nxt = sample_top_p(logits, temperature, top_p, rng)
            if nxt in stops:
                break
            out.append(nxt)
            if on_token is not None:
                on_token(nxt)
            if len(out) >= max_new_tokens or self.pos >= self.max_seq:
                break
            if use_fast_greedy:
                nxt = self.decode_greedy(nxt)
            elif select_token is not None and self._runner is not None and not self._has_lora:
                logits = self._runner.decode_logits(nxt, self.pos, self.vocab)
                self.pos += 1
                nxt = int(select_token(logits, out))
            else:
                logits = self.forward([nxt])
                if select_token is not None:
                    nxt = int(select_token(logits, out))
                elif temperature <= 0.0:
                    nxt = int(np.argmax(logits))
        t_dec = time.perf_counter() - t_dec0
        self._remember_output(out)
        pre_tps = n_prefill / max(t_pre, 1e-9)
        dec_tps = max(len(out) - 1, 1) / max(t_dec, 1e-9)
        return out, pre_tps, dec_tps
