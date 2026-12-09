"""NumPy fp32 reference forward for Qwen3.5 (hybrid Gated DeltaNet + gated attention) GGUFs.

Slow but exact; used to validate the GPU path. Usage:
    python tests/qwen35_ref.py model.gguf hf_ref.npz
where hf_ref.npz holds `ids` and `logits` from HF transformers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from owlcompute.gguf import (GGML_F16, GGML_F32, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,  # noqa: E402
                             GGML_Q8_0, GGUFFile, dequant_row_q4_k, dequant_row_q5_k,
                             dequant_row_q6_k, dequant_row_q8_0)

_DQ = {GGML_Q4_K: dequant_row_q4_k, GGML_Q5_K: dequant_row_q5_k,
       GGML_Q6_K: dequant_row_q6_k, GGML_Q8_0: dequant_row_q8_0}


def load_w(gf: GGUFFile, name: str) -> np.ndarray:
    info = gf.tensors[name]
    if info.ggml_type in (GGML_F32, GGML_F16):
        return gf.f32_array(name)
    raw = np.frombuffer(gf.raw_bytes(name), dtype=np.uint8)
    return _DQ[info.ggml_type](raw).reshape(info.shape)


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def forward(path: str, ids) -> np.ndarray:
    gf = GGUFFile(path)
    m = gf.meta
    A = "qwen35"
    L = int(m[f"{A}.block_count"])
    eps = float(m[f"{A}.attention.layer_norm_rms_epsilon"])
    nh, nkv = int(m[f"{A}.attention.head_count"]), int(m[f"{A}.attention.head_count_kv"])
    hd = int(m[f"{A}.attention.key_length"])
    rd = int(m[f"{A}.rope.dimension_count"])
    theta = float(m[f"{A}.rope.freq_base"])
    dk = int(m[f"{A}.ssm.state_size"])
    nk = int(m[f"{A}.ssm.group_count"])
    nv = int(m[f"{A}.ssm.time_step_rank"])
    dv = int(m[f"{A}.ssm.inner_size"]) // nv
    kc = int(m[f"{A}.ssm.conv_kernel"])
    T = len(ids)
    emb = load_w(gf, "token_embd.weight")
    h = emb[np.asarray(ids)].astype(np.float32)
    pos = np.arange(T)
    inv = 1.0 / theta ** (np.arange(0, rd, 2) / rd)
    ang = pos[:, None] * inv[None]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(x):  # x [T, H, hd], NeoX on first rd dims
        r = x[..., :rd]
        a, b = r[..., :rd // 2], r[..., rd // 2:]
        c, s = cos[:, None], sin[:, None]
        return np.concatenate([a * c - b * s, b * c + a * s, x[..., rd:]], -1)

    for i in range(L):
        p = f"blk.{i}"
        xn = rms(h, gf.f32_array(f"{p}.attn_norm.weight"), eps)
        if f"{p}.attn_qkv.weight" in gf.tensors:
            qkv = xn @ load_w(gf, f"{p}.attn_qkv.weight").T          # [T, 2*nk*dk + nv*dv]
            z = xn @ load_w(gf, f"{p}.attn_gate.weight").T            # [T, nv*dv]
            b = xn @ load_w(gf, f"{p}.ssm_beta.weight").T             # [T, nv]
            a = xn @ load_w(gf, f"{p}.ssm_alpha.weight").T            # [T, nv]
            cw = gf.f32_array(f"{p}.ssm_conv1d.weight")               # [C, kc]
            pad = np.concatenate([np.zeros((kc - 1, qkv.shape[1]), np.float32), qkv], 0)
            conv = sum(pad[j:j + T] * cw[:, j] for j in range(kc))
            conv = silu(conv)
            q = conv[:, :nk * dk].reshape(T, nk, dk)
            k = conv[:, nk * dk:2 * nk * dk].reshape(T, nk, dk)
            v = conv[:, 2 * nk * dk:].reshape(T, nv, dv)
            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
            k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
            if nv != nk:
                q = np.repeat(q, nv // nk, 1)
                k = np.repeat(k, nv // nk, 1)
            q = q / np.sqrt(dk)
            beta = 1.0 / (1.0 + np.exp(-b))
            g = gf.f32_array(f"{p}.ssm_a")[None] * softplus(a + gf.f32_array(f"{p}.ssm_dt.bias")[None])
            S = np.zeros((nv, dk, dv), np.float32)
            o = np.zeros((T, nv, dv), np.float32)
            for t in range(T):
                S *= np.exp(g[t])[:, None, None]
                mem = np.einsum("hkv,hk->hv", S, k[t])
                delta = (v[t] - mem) * beta[t][:, None]
                S += k[t][:, :, None] * delta[:, None, :]
                o[t] = np.einsum("hkv,hk->hv", S, q[t])
            o = rms(o, gf.f32_array(f"{p}.ssm_norm.weight"), eps) * silu(z.reshape(T, nv, dv))
            h = h + o.reshape(T, -1) @ load_w(gf, f"{p}.ssm_out.weight").T
        else:
            qg = (xn @ load_w(gf, f"{p}.attn_q.weight").T).reshape(T, nh, 2 * hd)
            q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
            k = (xn @ load_w(gf, f"{p}.attn_k.weight").T).reshape(T, nkv, hd)
            v = (xn @ load_w(gf, f"{p}.attn_v.weight").T).reshape(T, nkv, hd)
            q = rope(rms(q, gf.f32_array(f"{p}.attn_q_norm.weight"), eps))
            k = rope(rms(k, gf.f32_array(f"{p}.attn_k_norm.weight"), eps))
            rep = nh // nkv
            k, v = np.repeat(k, rep, 1), np.repeat(v, rep, 1)
            sc = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)
            sc = sc + np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            att = np.einsum("hts,shd->thd", sc, v).reshape(T, -1)
            att = att * (1.0 / (1.0 + np.exp(-gate)))
            h = h + att @ load_w(gf, f"{p}.attn_output.weight").T
        xn = rms(h, gf.f32_array(f"{p}.post_attention_norm.weight"), eps)
        f = silu(xn @ load_w(gf, f"{p}.ffn_gate.weight").T) * (xn @ load_w(gf, f"{p}.ffn_up.weight").T)
        h = h + f @ load_w(gf, f"{p}.ffn_down.weight").T
    h = rms(h, gf.f32_array("output_norm.weight"), eps)
    out = "output.weight" if "output.weight" in gf.tensors else "token_embd.weight"
    return h @ (emb if out == "token_embd.weight" else load_w(gf, out)).T


if __name__ == "__main__":
    ref = np.load(sys.argv[2])
    lg = forward(sys.argv[1], ref["ids"].tolist())
    hf = ref["logits"]
    for t in range(len(lg)):
        c = np.corrcoef(lg[t], hf[t])[0, 1]
        print(f"t={t:2d} corr={c:.5f} argmax ours={lg[t].argmax()} hf={hf[t].argmax()}")
    np.save(Path(sys.argv[2]).with_name("gguf_ref_logits.npy"), lg)
