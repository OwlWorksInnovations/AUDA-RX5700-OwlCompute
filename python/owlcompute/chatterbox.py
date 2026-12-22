"""Chatterbox Turbo on the GPU, straight from the ONNX export.

``SpeechLM`` is the GPT-2 style model that turns text into speech tokens. Many lines
(even of different prompt lengths) are decoded together using per-slot KV caches and
per-slot position tracking. ``ChatterboxTurbo`` is the whole pipeline; the decoder that
turns tokens into sound runs through ``onnx_run.Runner``.
"""
from __future__ import annotations

import struct

import numpy as np

from . import Context, gather_rows, matmul, matmul_precision_scope
from . import onnx_lite


def dequantize_t(g: onnx_lite.Graph, node: onnx_lite.Node) -> np.ndarray:
    """MatMulNBits weight (8 bit, blockwise) as float32 [N, K] (transposed layout)."""
    a = node.attrs
    if a["bits"] != 8:
        raise ValueError("only 8-bit MatMulNBits weights are supported")
    N, K, B = a["N"], a["K"], a["block_size"]
    q = g.weights[node.inputs[1]].reshape(N, -1, B).astype(np.float32)
    s = g.weights[node.inputs[2]].reshape(N, -1, 1)
    zp = g.weights[node.inputs[3]].reshape(N, -1, 1) if len(node.inputs) > 3 and node.inputs[3] else 128
    return np.ascontiguousarray(((q - np.asarray(zp, np.float32)) * s).reshape(N, -1)[:, :K])


def dequantize(g: onnx_lite.Graph, node: onnx_lite.Node) -> np.ndarray:
    """MatMulNBits weight (8 bit, blockwise) as float32 [K, N]."""
    return dequantize_t(g, node).T.copy()


class SpeechLM:
    HEAD_DIM = 64

    def __init__(self, ctx: Context, path):
        g = onnx_lite.load(path)
        self.ctx = ctx
        quant = {n.outputs[0].split("/MatMul/")[0].lstrip("/").replace("model/", "", 1): n
                 for n in g.nodes if n.op == "MatMulNBits"}
        self.n_layers = sum(k.endswith("fc1") for k in quant)
        up = lambda a: ctx.tensor(a.shape, np.float32, data=np.ascontiguousarray(a, np.float32))
        half = lambda a: ctx.tensor(a.shape, np.float16, data=np.ascontiguousarray(a, np.float16))
        w = g.weights
        self.layers = []
        for i in range(self.n_layers):
            p, dt = "model.layers.%d." % i, lambda k: dequantize_t(g, quant["layers.%d/%s" % (i, k)])
            bias = lambda k: w[p + k + ".Add.bias"]
            self.layers.append(dict(
                ln1=(up(w[p + "ln_1_layernorm.weight"]), up(w[p + "ln_1_layernorm.bias"])),
                ln2=(up(w[p + "ln_2_layernorm.weight"]), up(w[p + "ln_2_layernorm.bias"])),
                # Transposed [N, K] fp16 weights: coalesced 128-bit loads in matmul_f16p32t/gemm_ql0t
                # and direct wave32 matmul_f16_vec for M == 1.
                qkv=half(np.concatenate([dt("attn/%s_proj" % k) for k in "qkv"], 0)),
                qkv_b=up(np.concatenate([bias("attn.%s_proj" % k) for k in "qkv"])),
                o=half(dt("attn/o_proj")), o_b=up(bias("attn.o_proj")),
                f1=half(dt("mlp/fc1")), f1_b=up(bias("mlp.fc1")),
                f2=half(dt("mlp/fc2")), f2_b=up(bias("mlp.fc2"))))
        self.width = self.layers[0]["ln1"][0].shape[0]
        last = [n for n in g.nodes if n.op == "LayerNormalization"][-1]
        self.ln = (up(w[last.inputs[1]]), up(w[last.inputs[2]]))
        head = dequantize_t(g, quant["lm_head"])
        self.vocab = head.shape[0]
        # The fast matmul kernels want output widths that are a multiple of 64.
        self.head = half(np.pad(head, ((0, -self.vocab % 64), (0, 0))))
        wpe = next(n for n in g.nodes if "/wpe/" in n.outputs[0])
        if wpe.op == "GatherBlockQuantized":
            a = wpe.attrs
            q = w[wpe.inputs[0]].astype(np.float32)
            rows = q.shape[0]
            s = w[wpe.inputs[2]].reshape(rows, -1, 1)
            zp = np.asarray(w[wpe.inputs[3]], np.float32).reshape(rows, -1, 1) if len(wpe.inputs) > 3 and wpe.inputs[3] else 0
            self.wpe = ((q.reshape(rows, -1, a["block_size"]) - zp) * s).reshape(rows, -1)
        else:
            self.wpe = np.array(w[wpe.inputs[0]])
        self.wpe_gpu = half(self.wpe)
        self.caches = None
        self._dummy = ctx.tensor((1,), np.float32, data=np.zeros(1, np.float32))

    def free(self):
        """Release the key/value caches; the next ``reserve`` makes them again."""
        self.caches = None

    def reserve(self, slots: int, length: int) -> None:
        if self.caches is None or self.slots < slots or self.length < length:
            self.caches = None
            self.slots, self.length = slots, length
            self.caches = [tuple(self.ctx.zeros((slots, length, self.width), np.float16)
                                 for _ in "kv") for _ in range(self.n_layers)]

    def _linear(self, x, w_t, M: int, bias=None):
        """x [M, K] (fp32 for M==1, fp16 for M>1) @ w_t^T [K, N] -> [M, N] fp32."""
        N, K = w_t.shape
        if M == 1 and (K & 3) == 0:
            out = self.ctx.tensor((1, N), np.float32)
            bt = bias if bias is not None else self._dummy
            self.ctx.debug_dispatch(
                "matmul_f16_vec", [x, w_t, out, bt],
                struct.pack("<4i", 1, N, K, int(bias is not None)),
                (-(-N // 8), 1))
            return out
        return matmul(x, w_t, trans_b=True)

    def _res_ln(self, h, x_res, bias, ln_w, ln_b, M: int, C: int, has_res: bool, out_f16: bool):
        """Optional in-place h += x_res + bias, then LayerNorm(h) -> fp16 or fp32."""
        y = self.ctx.tensor((M, C), np.float16 if out_f16 else np.float32)
        xr = x_res if has_res else self._dummy
        br = bias if has_res else self._dummy
        self.ctx.debug_dispatch(
            "bias_res_ln_f16", [h, xr, br, ln_w, ln_b, y],
            struct.pack("<4if", M, C, int(has_res), int(out_f16), 1e-5),
            (M,))
        return y

    def _run_layers(self, h, x_ln, slot, pos_t, B: int, T: int, C: int, max_kend: int) -> np.ndarray:
        M = B * T
        H = C // self.HEAD_DIM
        ctx = self.ctx
        out_f16 = (M > 1)
        out_dt = np.float16 if out_f16 else np.float32
        use_split = (M * H < 72 and max_kend >= 128)
        splits = min(8, max(2, 72 // max(1, M * H))) if use_split else 1
        kv_has_bias = int(M > 1)  # M == 1 fuses qkv_b inside matmul_f16_vec
        kv_push = struct.pack("<4i", T, C, self.length, kv_has_bias)
        attn_push = struct.pack("<5i", T, C, self.length, kv_has_bias, int(out_f16))
        if use_split:
            sp_push = struct.pack("<6i", T, C, self.length, kv_has_bias, splits, H)
            rd_push = struct.pack("<4i", H, splits, C, int(out_f16))

        with matmul_precision_scope("fp16p"):
            for li, (L, (kc, vc)) in enumerate(zip(self.layers, self.caches)):
                qkv = self._linear(x_ln, L["qkv"], M, bias=(L["qkv_b"] if M == 1 else None))
                ctx.debug_dispatch("kv_write_batch", [qkv, slot, kc, vc, pos_t, L["qkv_b"]], kv_push, (M,))
                a = ctx.tensor((M, C), out_dt)
                if use_split:
                    po = ctx.tensor((M * splits * H, self.HEAD_DIM), np.float32)
                    pml = ctx.tensor((M * splits * H, 2), np.float32)
                    ctx.debug_dispatch("attn_kv_batch_split",
                                       [qkv, slot, kc, vc, po, pml, pos_t, L["qkv_b"]],
                                       sp_push, (splits, H, M))
                    ctx.debug_dispatch("attn_kv_batch_reduce", [po, pml, a], rd_push, (M, H))
                else:
                    ctx.debug_dispatch("attn_kv_batch",
                                       [qkv, slot, kc, vc, a, pos_t, L["qkv_b"]],
                                       attn_push, (M, H))
                o_out = self._linear(a, L["o"], M)
                x_ln2 = self._res_ln(h, o_out, L["o_b"], *L["ln2"], M, C, True, out_f16)
                f1_out = self._linear(x_ln2, L["f1"], M)
                f1_cols = L["f1"].shape[0]
                y_gelu = ctx.tensor((M, f1_cols), out_dt)
                ctx.debug_dispatch(
                    "bias_gelu_f16", [f1_out, L["f1_b"], y_gelu],
                    struct.pack("<3i", M, f1_cols, int(out_f16)),
                    (-(-(M * (f1_cols // 2)) // 256),))
                f2_out = self._linear(y_gelu, L["f2"], M)
                if li + 1 < self.n_layers:
                    x_ln = self._res_ln(h, f2_out, L["f2_b"], *self.layers[li + 1]["ln1"], M, C, True, out_f16)
                elif T == 1:
                    x_ln = self._res_ln(h, f2_out, L["f2_b"], *self.ln, M, C, True, out_f16)
                else:
                    self._res_ln(h, f2_out, L["f2_b"], *self.ln, M, C, True, out_f16)
                    idx = np.arange(B, dtype=np.int32) * T + T - 1
                    h_last = gather_rows(h, ctx.tensor((B,), np.int32, data=idx))
                    x_ln = self._res_ln(h_last, None, None, *self.ln, B, C, False, B > 1)
                    return self._linear(x_ln, self.head, B).numpy()[:, :self.vocab]
            return self._linear(x_ln, self.head, M).numpy()[:, :self.vocab]

    def forward_tokens(self, tok_ids, slots, pos0, emb_gpu) -> np.ndarray:
        """Single-step decode (T=1) directly from int32 token IDs on GPU (zero float upload/flush)."""
        tok_arr = np.asarray(tok_ids, np.int32).reshape(-1)
        B = len(tok_arr)
        C = self.width
        ctx = self.ctx
        if isinstance(pos0, (int, np.integer)):
            pos_arr = np.full(B, int(pos0), np.int32)
            max_kend = int(pos0) + 1
        else:
            pos_arr = np.asarray(pos0, np.int32).reshape(B)
            max_kend = int(pos_arr.max()) + 1
        tok_t = ctx.tensor((B,), np.int32, data=tok_arr)
        slot = ctx.tensor((B,), np.int32, data=np.asarray(slots, np.int32))
        pos_t = ctx.tensor((B,), np.int32, data=pos_arr)
        out_f16 = (B > 1)
        h = ctx.tensor((B, C), np.float32)
        x_ln = ctx.tensor((B, C), np.float16 if out_f16 else np.float32)
        ctx.debug_dispatch(
            "embed_wpe_ln_f16",
            [tok_t, pos_t, emb_gpu, self.wpe_gpu, self.layers[0]["ln1"][0], self.layers[0]["ln1"][1], h, x_ln],
            struct.pack("<3if", B, C, int(out_f16), 1e-5), (B,))
        return self._run_layers(h, x_ln, slot, pos_t, B, 1, C, max_kend)

    def forward(self, x: np.ndarray, slots, pos0) -> np.ndarray:
        """x [B, T, C] embeddings for cache rows ``slots`` at ``pos0`` (int or int[B]) -> last logits [B, vocab]."""
        B, T, C = x.shape
        M = B * T
        ctx = self.ctx
        if isinstance(pos0, (int, np.integer)):
            p0 = int(pos0)
            rows = (x + self.wpe[p0:p0 + T]).reshape(M, C).astype(np.float32)
            pos_arr = np.full(B, p0, np.int32)
            max_kend = p0 + T
        else:
            pos_arr = np.asarray(pos0, np.int32).reshape(B)
            idx_pos = pos_arr[:, None] + np.arange(T, dtype=np.int32)[None, :]
            rows = (x + self.wpe[idx_pos]).reshape(M, C).astype(np.float32)
            max_kend = int(pos_arr.max()) + T

        h = ctx.tensor(rows.shape, data=rows)
        slot = ctx.tensor((B,), np.int32, data=np.asarray(slots, np.int32))
        pos_t = ctx.tensor((B,), np.int32, data=pos_arr)
        x_ln = self._res_ln(h, None, None, *self.layers[0]["ln1"], M, C, False, M > 1)
        return self._run_layers(h, x_ln, slot, pos_t, B, T, C, max_kend)


def _load_embed_table(path):
    """If embed_tokens.onnx is a single Gather over a weight table, return it as float32 ndarray."""
    try:
        g = onnx_lite.load(path)
        if len(g.nodes) == 1 and g.nodes[0].op == "Gather" and g.nodes[0].attrs.get("axis", 0) == 0:
            wname = g.nodes[0].inputs[0]
            if wname in g.weights and g.weights[wname].ndim == 2:
                return np.ascontiguousarray(g.weights[wname], np.float32)
    except Exception:
        pass
    return None


class ChatterboxTurbo:
    """Text to 24 kHz speech in the voice of a reference recording.

    ``folder`` holds ``tokenizer.json`` and ``onnx/`` (the ONNX export of Chatterbox Turbo).
    Text embedding and the one-off analysis of the reference run on the CPU;
    everything that runs per line is on the GPU.
    """
    RATE, START, STOP, SILENCE = 24000, 6561, 6562, 4299

    def __init__(self, folder, ctx: Context = None, precision: str = "fp32", batch: int = 24):
        import onnxruntime as ort
        from pathlib import Path
        from tokenizers import Tokenizer
        from .onnx_run import Runner
        folder = Path(folder)
        onnx = folder / "onnx"
        cpu = lambda name: ort.InferenceSession(str(onnx / (name + ".onnx")), providers=["CPUExecutionProvider"])
        self.ctx = ctx or Context()
        self.batch = batch
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.encoder = cpu("speech_encoder")
        self._emb_table = _load_embed_table(onnx / "embed_tokens.onnx")
        self._emb_gpu = (self.ctx.tensor(self._emb_table.shape, np.float16,
                                         data=np.ascontiguousarray(self._emb_table, np.float16))
                         if self._emb_table is not None else None)
        self.embed = None if self._emb_table is not None else cpu("embed_tokens")
        self.lm = SpeechLM(self.ctx, onnx / "language_model_quantized.onnx")
        self.decoder = Runner(self.ctx, onnx / "conditional_decoder.onnx", precision=precision)

    def _embed(self, ids: np.ndarray) -> np.ndarray:
        if self._emb_table is not None:
            return self._emb_table[ids]
        return self.embed.run(None, {"input_ids": np.asarray(ids, np.int64)})[0]

    def voice(self, audio: np.ndarray):
        """Analyse a mono 24 kHz float recording (5 to 15 seconds)."""
        return self.encoder.run(None, {"audio_values": np.asarray(audio, np.float32).reshape(1, -1)})

    def tokens(self, voice, texts, temperature=0.0, seed=0, penalty=1.2):
        """Speech tokens per text; None where the model never stopped."""
        ids = [self.tok.encode(t).ids for t in texts]
        out = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        for start in range(0, len(order), self.batch):
            chunk = order[start:start + self.batch]
            res = self._decode(voice[0], [ids[i] for i in chunk], temperature, seed, penalty)
            for i, h in zip(chunk, res):
                out[i] = h
        return out

    def _decode(self, prompt, ids, temperature, seed, penalty):
        rng = np.random.default_rng(seed)
        B = len(ids)
        prompt_len = prompt.shape[1]
        max_len = max(len(t) for t in ids)
        cap = 60 + 5 * max_len
        self.lm.reserve(B, prompt_len + max_len + cap + 1)

        # Prefill: group equal-length prompts in chunks of 4 into their assigned slots.
        logits = np.empty((B, self.lm.vocab), np.float32)
        pos = np.empty(B, np.int32)
        by_len = {}
        for slot_i, seq in enumerate(ids):
            by_len.setdefault(len(seq), []).append(slot_i)
        for slen, group in by_len.items():
            emb = self._embed(np.array([ids[s] for s in group], np.int64))
            x = np.concatenate([np.repeat(prompt, len(group), 0), emb], 1)
            n = x.shape[1]
            for i in range(0, len(group), 4):
                sub_slots = group[i:i + 4]
                logits[sub_slots] = self.lm.forward(x[i:i + 4], sub_slots, 0)
            for s in group:
                pos[s] = n

        # Unified variable-length decode: ALL lines step together regardless of prompt length!
        hist, live, done = [[self.START] for _ in ids], list(range(B)), set()
        caps = [60 + 5 * len(t) for t in ids]
        for step in range(cap):
            nxt = []
            for r, j in enumerate(live):
                z, h = logits[r].copy(), hist[j]
                z[h] = np.where(z[h] < 0, z[h] * penalty, z[h] / penalty)
                if temperature:
                    z = z / temperature + rng.gumbel(size=z.shape)
                tok = int(z.argmax())
                nxt.append(tok)
                if tok == self.STOP:
                    done.add(j)
                else:
                    h.append(tok)
            next_live, next_tok = [], []
            for j, t in zip(live, nxt):
                if t != self.STOP and step + 1 < caps[j]:
                    next_live.append(j)
                    next_tok.append(t)
            live, nxt = next_live, next_tok
            if not live:
                break
            if self._emb_gpu is not None and self.lm.width <= 1024:
                logits = self.lm.forward_tokens(nxt, live, pos[live], self._emb_gpu)
            else:
                logits = self.lm.forward(self._embed(np.array(nxt, np.int64)[:, None]), live, pos[live])
            pos[live] += 1
        return [h[1:] if j in done else None for j, h in enumerate(hist)]

    def sound(self, voice, tokens) -> np.ndarray:
        ids = np.concatenate([voice[1], np.array([list(tokens) + [self.SILENCE] * 3], np.int64)], 1)
        return self.decoder.run(speech_tokens=ids, speaker_embeddings=voice[2], speaker_features=voice[3])[0].reshape(-1)

    def sounds(self, voice, tokens_list, batch: int = 4):
        """Synthesise multiple token sequences in length-sorted batches (pads with SILENCE and trims)."""
        out = [None] * len(tokens_list)
        valid = sorted([(len(h), i) for i, h in enumerate(tokens_list) if h])
        for start in range(0, len(valid), batch):
            group = [i for _, i in valid[start:start + batch]]
            if len(group) == 1:
                out[group[0]] = self.sound(voice, tokens_list[group[0]])
                continue
            B = len(group)
            lens = [len(tokens_list[i]) + 3 for i in group]
            max_l = max(lens)
            tok_mat = np.full((B, max_l), self.SILENCE, np.int64)
            for r, i in enumerate(group):
                h = list(tokens_list[i])
                tok_mat[r, :len(h)] = h
            ids = np.concatenate([np.repeat(voice[1], B, 0), tok_mat], 1)
            emb = np.repeat(voice[2], B, 0)
            feat = np.repeat(voice[3], B, 0)
            wavs = self.decoder.run(speech_tokens=ids, speaker_embeddings=emb, speaker_features=feat)[0]
            wavs = wavs.reshape(B, -1)
            samples_per_tok = wavs.shape[1] / float(max_l)
            for r, i in enumerate(group):
                n_samp = min(wavs.shape[1], int(round(lens[r] * samples_per_tok)))
                out[i] = wavs[r, :n_samp].copy()
        return out
