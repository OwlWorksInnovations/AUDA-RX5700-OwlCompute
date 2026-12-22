"""Qwen3.5 (arch `qwen35`) GGUF runner: hybrid Gated DeltaNet linear attention + gated full attention.

Layer i is full attention when (i + 1) % full_attention_interval == 0, else Gated DeltaNet:
  DeltaNet: qkv = conv1d_silu(x Wqkv) -> L2-normed q,k; delta-rule recurrence with
            g = A * softplus(x Walpha + dt), beta = sigmoid(x Wbeta); gated RMSNorm with z = x Wgate.
  Attention: q_proj yields (query | gate) per head; QK RMSNorm; partial NeoX RoPE on the first
             rope.dimension_count dims; output *= sigmoid(gate).
The GGUF converter folds HF's (1 + w) RMSNorm offset into the weights and stores ssm_a = -exp(A_log).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

import owlcompute as owl
from owlcompute.gguf import GGML_Q4_K, GGML_Q6_K, GGUFFile, GGUFLinear, GGUFModel

ARCH = "qwen35"


def _dequant(gf: GGUFFile, name: str) -> np.ndarray:
    from owlcompute import gguf as G
    info = gf.tensors[name]
    if info.ggml_type in (G.GGML_F32, G.GGML_F16):
        return gf.f32_array(name)
    raw = np.frombuffer(gf.raw_bytes(name), dtype=np.uint8)
    fn = {G.GGML_Q8_0: G.dequant_row_q8_0, G.GGML_Q4_K: G.dequant_row_q4_k,
          G.GGML_Q5_K: G.dequant_row_q5_k, G.GGML_Q6_K: G.dequant_row_q6_k}[info.ggml_type]
    return fn(raw).reshape(info.shape)


class _DeltaLayer:
    def __init__(self, ctx: owl.Context, gf: GGUFFile, p: str, conv_ch: int, nv: int):
        f = gf.f32_array
        self.ln1 = ctx.tensor(f(f"{p}.attn_norm.weight").shape, data=f(f"{p}.attn_norm.weight"))
        self.ln2 = ctx.tensor(f(f"{p}.post_attention_norm.weight").shape, data=f(f"{p}.post_attention_norm.weight"))
        self.wqkv = GGUFLinear(ctx, gf, f"{p}.attn_qkv.weight")
        self.wz = GGUFLinear(ctx, gf, f"{p}.attn_gate.weight")
        self.walpha = GGUFLinear(ctx, gf, f"{p}.ssm_alpha.weight")
        self.wbeta = GGUFLinear(ctx, gf, f"{p}.ssm_beta.weight")
        self.wout = GGUFLinear(ctx, gf, f"{p}.ssm_out.weight")
        self.conv_w = ctx.tensor((conv_ch, 4), data=f(f"{p}.ssm_conv1d.weight"))
        self.a = ctx.tensor((nv,), data=f(f"{p}.ssm_a"))
        self.dt = ctx.tensor((nv,), data=f(f"{p}.ssm_dt.bias"))
        self.norm = ctx.tensor((128,), data=f(f"{p}.ssm_norm.weight"))
        # fp32 [alpha rows; beta rows] for the decode kernel that fuses both projections
        wa = _dequant(gf, f"{p}.ssm_alpha.weight")
        wb = _dequant(gf, f"{p}.ssm_beta.weight")
        self.wab = ctx.tensor((2 * nv, wa.shape[1]), data=np.concatenate([wa, wb]).astype(np.float32))
        self.wgate = GGUFLinear(ctx, gf, f"{p}.ffn_gate.weight")
        self.wup = GGUFLinear(ctx, gf, f"{p}.ffn_up.weight")
        self.wdown = GGUFLinear(ctx, gf, f"{p}.ffn_down.weight")
        self.conv_ch, self.nv = conv_ch, nv
        self.reset(ctx)

    def reset(self, ctx: owl.Context) -> None:
        self.conv_state = ctx.zeros((3, self.conv_ch))
        self.ssm_state = ctx.zeros((self.nv, 128, 128), dtype=np.float16)


class _AttnLayer:
    def __init__(self, ctx: owl.Context, gf: GGUFFile, p: str, max_seq: int, kv_dim: int):
        f = gf.f32_array
        self.ln1 = ctx.tensor(f(f"{p}.attn_norm.weight").shape, data=f(f"{p}.attn_norm.weight"))
        self.ln2 = ctx.tensor(f(f"{p}.post_attention_norm.weight").shape, data=f(f"{p}.post_attention_norm.weight"))
        self.wq = GGUFLinear(ctx, gf, f"{p}.attn_q.weight")
        self.wk = GGUFLinear(ctx, gf, f"{p}.attn_k.weight")
        self.wv = GGUFLinear(ctx, gf, f"{p}.attn_v.weight")
        self.wo = GGUFLinear(ctx, gf, f"{p}.attn_output.weight")
        self.q_norm = ctx.tensor(f(f"{p}.attn_q_norm.weight").shape, data=f(f"{p}.attn_q_norm.weight"))
        self.k_norm = ctx.tensor(f(f"{p}.attn_k_norm.weight").shape, data=f(f"{p}.attn_k_norm.weight"))
        self.wgate = GGUFLinear(ctx, gf, f"{p}.ffn_gate.weight")
        self.wup = GGUFLinear(ctx, gf, f"{p}.ffn_up.weight")
        self.wdown = GGUFLinear(ctx, gf, f"{p}.ffn_down.weight")
        self.k_cache = ctx.zeros((max_seq, kv_dim), dtype=np.float16)
        self.v_cache = ctx.zeros((max_seq, kv_dim), dtype=np.float16)


class Qwen35GGUFModel(GGUFModel):
    """Qwen3.5 hybrid model. Created automatically by GGUFModel(...) for arch == 'qwen35'."""

    def __init__(self, ctx: owl.Context, gguf_path: str | Path, max_seq: int = 2048,
                 verbose: bool = True):
        self.ctx = ctx
        self.max_seq = max_seq
        self.pos = 0
        self._runner = None
        self._has_lora = False
        t0 = time.perf_counter()
        with GGUFFile(gguf_path) as gf:
            m = gf.meta
            self.arch = ARCH
            self.n_layers = int(m[f"{ARCH}.block_count"])
            self.hidden = int(m[f"{ARCH}.embedding_length"])
            self.heads = int(m[f"{ARCH}.attention.head_count"])
            self.kv_heads = int(m[f"{ARCH}.attention.head_count_kv"])
            self.head_dim = int(m[f"{ARCH}.attention.key_length"])
            self.rot_dim = int(m.get(f"{ARCH}.rope.dimension_count", self.head_dim))
            self.eps = float(m.get(f"{ARCH}.attention.layer_norm_rms_epsilon", 1e-6))
            self.theta = float(m.get(f"{ARCH}.rope.freq_base", 1e7))
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.nk = int(m[f"{ARCH}.ssm.group_count"])
            self.nv = int(m[f"{ARCH}.ssm.time_step_rank"])
            dk = int(m[f"{ARCH}.ssm.state_size"])
            dv = int(m[f"{ARCH}.ssm.inner_size"]) // self.nv
            if dk != 128 or dv != 128 or int(m[f"{ARCH}.ssm.conv_kernel"]) != 4:
                raise ValueError("qwen35 kernels assume 128-dim DeltaNet heads and conv kernel 4")
            interval = int(m.get(f"{ARCH}.full_attention_interval", 4))
            self.eos_id = int(m.get("tokenizer.ggml.eos_token_id", 2))
            self.bos_id = int(m.get("tokenizer.ggml.bos_token_id", self.eos_id))
            self.tokens: List[str] = list(m.get("tokenizer.ggml.tokens", []))

            emb = gf.tensors["token_embd.weight"]
            self.vocab = emb.shape[0]
            self._emb_type = emb.ggml_type
            self._emb_bytes = np.frombuffer(gf.raw_bytes("token_embd.weight"), dtype=np.uint8).copy()
            self._emb_gpu = None
            out_name = "output.weight" if "output.weight" in gf.tensors else "token_embd.weight"
            self.lm_head = GGUFLinear(ctx, gf, out_name)
            self.final_norm = ctx.tensor(gf.tensors["output_norm.weight"].shape,
                                         data=gf.f32_array("output_norm.weight"))
            conv_ch = (2 * self.nk + self.nv) * 128
            self.layers = []
            for i in range(self.n_layers):
                p = f"blk.{i}"
                if (i + 1) % interval == 0:
                    self.layers.append(_AttnLayer(ctx, gf, p, max_seq, self.kv_heads * self.head_dim))
                else:
                    self.layers.append(_DeltaLayer(ctx, gf, p, conv_ch, self.nv))
            self._build_runner(gf, out_name)
        alloc, _ = ctx.memory()
        if verbose:
            n_attn = sum(isinstance(L, _AttnLayer) for L in self.layers)
            print(f"[owl-gguf] loaded {Path(gguf_path).name} (qwen35 hybrid, {self.n_layers}L = "
                  f"{self.n_layers - n_attn} DeltaNet + {n_attn} attn, H={self.hidden}, "
                  f"vocab={self.vocab}) in {time.perf_counter() - t0:.2f}s, "
                  f"VRAM {alloc / 2**30:.2f} GiB", flush=True)

    def _build_runner(self, gf: GGUFFile, out_name: str) -> None:
        if self._emb_type not in (GGML_Q4_K, GGML_Q6_K):
            return
        if out_name == "token_embd.weight":
            emb_t = self.lm_head.w
        else:
            emb_t = self.ctx.tensor((self._emb_bytes.size,), dtype=np.int8,
                                    data=self._emb_bytes.view(np.int8))
        self._emb_q_gpu = emb_t
        ffn = next(L.wgate.N for L in self.layers)
        dims = [self.n_layers, self.hidden, ffn, self.heads, self.kv_heads, self.head_dim,
                self.rot_dim, self.vocab, self.nk, self.nv]
        r = owl.Qwen35Runner(self.ctx, dims, self.eps, self.theta, emb_t, self._emb_type,
                             self.final_norm, self.lm_head.w, self.lm_head.ggml_type)
        for i, L in enumerate(self.layers):
            common = [L.ln1, L.ln2, L.wgate.w, L.wup.w, L.wdown.w]
            ctypes_ = [L.wgate.ggml_type, L.wup.ggml_type, L.wdown.ggml_type]
            if isinstance(L, _AttnLayer):
                r.set_layer(i, True, common + [L.wq.w, L.wk.w, L.wv.w, L.wo.w, L.q_norm, L.k_norm,
                                               L.k_cache, L.v_cache],
                            ctypes_ + [L.wq.ggml_type, L.wk.ggml_type, L.wv.ggml_type, L.wo.ggml_type])
            else:
                r.set_layer(i, False, common + [L.wqkv.w, L.wz.w, L.walpha.w, L.wbeta.w, L.wout.w,
                                                L.conv_w, L.a, L.dt, L.norm, L.conv_state,
                                                L.ssm_state, L.wab],
                            ctypes_ + [L.wqkv.ggml_type, L.wz.ggml_type, L.walpha.ggml_type,
                                       L.wbeta.ggml_type, L.wout.ggml_type])
        self._runner = r

    def _fast(self) -> bool:
        return self._runner is not None and not self._has_lora

    # DeltaNet state is recurrent, so it cannot be rewound to an arbitrary position: keep one GPU
    # snapshot taken right after the last prompt and reuse it when the next prompt extends it.
    def _reuse_prefix(self, ids: Sequence[int]) -> int:
        n = len(self._prefix_ids)
        if self._fast() and 0 < n < len(ids) and list(ids[:n]) == self._prefix_ids:
            self._runner.restore_state()
            self.pos = n
            return n
        self.reset_cache()
        return 0

    def _remember_prompt(self, ids: Sequence[int]) -> None:
        if self._fast():
            self._runner.snapshot_state()
            self._prefix_ids = list(ids)

    def _remember_output(self, out: Sequence[int]) -> None:
        pass

    def reset_cache(self) -> None:
        self.pos = 0
        self._prefix_ids = ()
        if self._runner is not None:
            self._runner.reset_state()  # zero conv/SSM state in place (runner holds the buffers)
        else:
            for L in self.layers:
                if isinstance(L, _DeltaLayer):
                    L.reset(self.ctx)

    def decode_greedy(self, token_id: int) -> int:
        if self._fast():
            return self.decode_greedy_batch(token_id, 1)[0]
        return int(np.argmax(self.forward([token_id])))

    def decode_greedy_batch(self, first_token_id: int, n_tokens: int) -> List[int]:
        if not self._fast():
            return super().decode_greedy_batch(first_token_id, n_tokens)
        ids = self._runner.decode_greedy_batch(first_token_id, self.pos, n_tokens)
        self.pos += n_tokens
        return ids

    _RUNNER_SLOTS = {
        "wq": 0, "wk": 1, "wv": 2, "wo": 3,
        "wqkv": 0, "wz": 1, "wout": 3,
        "wgate": 4, "wup": 5, "wdown": 6,
    }

    def _resolve_gguf_target(self, base: str):
        parts = base.split(".")
        if len(parts) < 3 or parts[0] != "blk" or int(parts[1]) >= len(self.layers):
            return None
        idx = int(parts[1])
        table = {"attn_q": "wq", "attn_k": "wk", "attn_v": "wv", "attn_output": "wo",
                 "attn_qkv": "wqkv", "attn_gate": "wz", "ssm_out": "wout",
                 "ffn_gate": "wgate", "ffn_up": "wup", "ffn_down": "wdown"}
        attr = table.get(parts[2])
        lin = getattr(self.layers[idx], attr, None) if attr else None
        return (idx, attr, lin) if lin is not None else None

    def _resolve_gguf_linear(self, base: str) -> Optional[GGUFLinear]:
        resolved = self._resolve_gguf_target(base)
        return resolved[2] if resolved is not None else None

    def _delta(self, L: _DeltaLayer, xn: owl.Tensor) -> owl.Tensor:
        conv = owl.conv1d_silu_(L.wqkv(xn), L.conv_w, L.conv_state)
        o = owl.deltanet_(conv, L.walpha(xn), L.wbeta(xn), L.a, L.dt, L.ssm_state, self.nk, self.nv)
        owl.gated_rmsnorm_(o, L.wz(xn), L.norm, self.eps)
        return L.wout(o)

    def _attn(self, L: _AttnLayer, xn: owl.Tensor, pos0: int) -> owl.Tensor:
        T = xn.shape[0]
        D = self.head_dim
        q, gate = owl.qgate_split(L.wq(xn), self.heads, D)
        q = owl.rms_norm(q.reshape((T * self.heads, D)), L.q_norm, self.eps).reshape((T, self.heads * D))
        k = owl.rms_norm(L.wk(xn).reshape((T * self.kv_heads, D)), L.k_norm, self.eps)
        k = k.reshape((T, self.kv_heads * D))
        v = L.wv(xn)
        owl.rope_pos_(q, self.heads, D, pos0, self.theta, 0, self.rot_dim)
        owl.rope_pos_(k, self.kv_heads, D, pos0, self.theta, 0, self.rot_dim)
        owl.kv_cache_write_(k, v, L.k_cache, L.v_cache, pos0)
        att = owl.attn_kv(q, L.k_cache, L.v_cache, self.heads, self.kv_heads, D, pos0, self.scale)
        owl.sigmoid_mul_(att, gate)
        return L.wo(att)

    def forward(self, ids: Sequence[int]) -> np.ndarray:
        T = len(ids)
        pos0 = self.pos
        if pos0 + T > self.max_seq:
            raise RuntimeError(f"Sequence length {pos0 + T} exceeds max_seq={self.max_seq}")
        if self._fast() and T <= 1024:
            logits = (self._runner.decode_logits(ids[0], pos0) if T == 1
                      else self._runner.prefill(ids, pos0))
            self.pos += T
            return logits
        h = self._embed(ids)
        for L in self.layers:
            xn = owl.rms_norm(h, L.ln1, self.eps)
            mix = self._delta(L, xn) if isinstance(L, _DeltaLayer) else self._attn(L, xn, pos0)
            h = owl.add(h, mix)
            xn2 = owl.rms_norm(h, L.ln2, self.eps)
            h = owl.add(h, L.wdown(owl.silu_mul(L.wgate(xn2), L.wup(xn2))))
        self.pos += T
        h_last = owl.slice_rows(h, T - 1, 1) if T > 1 else h
        logits = self.lm_head(owl.rms_norm(h_last, self.final_norm, self.eps))
        return logits.numpy()[0]

    def forward_all(self, ids: Sequence[int]) -> np.ndarray:
        """Like forward() but returns logits for every position (validation helper)."""
        T = len(ids)
        pos0 = self.pos
        h = self._embed(ids)
        for L in self.layers:
            xn = owl.rms_norm(h, L.ln1, self.eps)
            mix = self._delta(L, xn) if isinstance(L, _DeltaLayer) else self._attn(L, xn, pos0)
            h = owl.add(h, mix)
            xn2 = owl.rms_norm(h, L.ln2, self.eps)
            h = owl.add(h, L.wdown(owl.silu_mul(L.wgate(xn2), L.wup(xn2))))
        self.pos += T
        return self.lm_head(owl.rms_norm(h, self.final_norm, self.eps)).numpy()
