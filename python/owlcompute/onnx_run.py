"""Run a static ONNX graph on the RX 5700.

Heavy float work runs on the GPU, shape arithmetic and small constants in NumPy. An operation
without a kernel is computed in NumPy as well, so results stay right and only get slower;
``Runner.fallbacks`` counts those. ``Runner(None, ...)`` runs everything on the CPU, which is
the reference the GPU is tested against.
"""
from __future__ import annotations

import collections
import math
import struct

import numpy as np

from . import layer_norm, matmul, matmul_precision_scope
from . import onnx_lite

_BINARY = {
    "Add": (0, np.add), "Sub": (1, np.subtract), "Mul": (2, np.multiply),
    "Div": (3, np.divide), "Pow": (4, np.power),
    "Greater": (5, np.greater), "GreaterOrEqual": (6, np.greater_equal),
    "Equal": (7, np.equal), "Less": (8, np.less), "LessOrEqual": (9, np.less_equal),
    "Min": (10, np.minimum), "Max": (11, np.maximum),
}
_BOOL_BINARY = {"Greater", "GreaterOrEqual", "Equal", "Less", "LessOrEqual"}
_UNARY = {
    "Sin": 0, "Cos": 1, "Tanh": 2, "Softplus": 3, "Erf": 4, "Sigmoid": 5,
    "LeakyRelu": 6, "Elu": 7, "Exp": 8, "Abs": 9, "Floor": 10, "Clip": 11,
    "Not": 12, "Sqrt": 13, "Neg": 14, "Reciprocal": 15,
}
_ALPHA = {"LeakyRelu": 0.01, "Elu": 1.0}
_PAD_MODE = {"constant": 0, "reflect": 1, "edge": 2}
_REDUCE_OP = {"ReduceSum": 0, "ReduceMax": 1, "ReduceL2": 2, "ReduceMean": 3}


class GpuArray:
    """A float32 tensor on the device with an ONNX shape."""
    __slots__ = ("t", "shape", "is_bool")

    def __init__(self, t, shape, is_bool: bool = False):
        self.t = t
        self.shape = tuple(int(d) for d in shape)
        self.is_bool = is_bool

    def numpy(self):
        arr = self.t.numpy().reshape(self.shape)
        return (arr != 0.0) if self.is_bool else arr


def _strides(shape):
    out, n = [], 1
    for d in reversed(shape):
        out.append(n)
        n *= d
    return out[::-1]


def _collapse(dims, *strides):
    """Merge neighbouring dimensions that are contiguous in every operand; pad to 5."""
    out = []
    for i, d in enumerate(dims):
        if d == 1:
            continue
        cur = [d] + [s[i] for s in strides]
        if out and all(p == c * d for p, c in zip(out[-1][1:], cur[1:])):
            out[-1] = [out[-1][0] * d] + cur[1:]
        else:
            out.append(cur)
    if len(out) > 5:
        raise NotImplementedError("more than 5 independent dimensions")
    out = [[1] + [0] * len(strides)] * (5 - len(out)) + out
    return [[r[c] for r in out] for c in range(1 + len(strides))]


def _scalar_val(g, name):
    """If name is a 1-element float constant in g.weights, return its float value, else None."""
    if name in g.weights:
        a = g.weights[name]
        if a.size == 1 and a.dtype.kind in "fiu":
            return float(a.reshape(-1)[0])
    return None


def _fuse_graph(g: onnx_lite.Graph) -> None:
    """Fuse multi-node SiLU, GELU (erf), and Snake activations in-place.
    Only fuses when intermediate outputs have a single consumer and are not graph outputs.
    """
    nodes = g.nodes
    if not nodes:
        return
    uses = collections.Counter()
    for n in nodes:
        for inp in n.inputs:
            if inp:
                uses[inp] += 1
    for o in g.outputs:
        uses[o] += 1

    prod = {n.outputs[0]: idx for idx, n in enumerate(nodes) if n.outputs}
    dead_idx = set()
    repl = {}  # idx -> replacement Node

    for i, n in enumerate(nodes):
        if i in dead_idx:
            continue
        # 1. SiLU: y = Mul(x, Sigmoid(x))
        if n.op == "Mul" and len(n.inputs) == 2:
            a, b = n.inputs
            for x_in, s_in in ((a, b), (b, a)):
                si = prod.get(s_in)
                if si is not None and si not in dead_idx and uses[s_in] == 1:
                    sn = nodes[si]
                    if sn.op == "Sigmoid" and sn.inputs[0] == x_in:
                        fn = onnx_lite.Node()
                        fn.op, fn.name, fn.domain = "FusedSiLU", n.name, ""
                        fn.inputs, fn.outputs, fn.attrs = [x_in], list(n.outputs), {}
                        repl[i] = fn
                        dead_idx.add(si)
                        break
            if i in repl:
                continue

        # 2. Exact GELU: 0.5 * x * (1 + Erf(x / sqrt(2)))
        if n.op == "Mul" and len(n.inputs) == 2:
            def _match_erf_plus_one(t_name):
                ti = prod.get(t_name)
                if ti is None or ti in dead_idx or uses[t_name] != 1:
                    return None
                tn = nodes[ti]
                if tn.op != "Add" or len(tn.inputs) != 2:
                    return None
                for e_in, one_in in ((tn.inputs[0], tn.inputs[1]), (tn.inputs[1], tn.inputs[0])):
                    v1 = _scalar_val(g, one_in)
                    if v1 is None or abs(v1 - 1.0) > 1e-5:
                        continue
                    ei = prod.get(e_in)
                    if ei is None or ei in dead_idx or uses[e_in] != 1 or nodes[ei].op != "Erf":
                        continue
                    d_in = nodes[ei].inputs[0]
                    di = prod.get(d_in)
                    if di is None or di in dead_idx or uses[d_in] != 1:
                        continue
                    dn = nodes[di]
                    if dn.op == "Div" and len(dn.inputs) == 2:
                        vs = _scalar_val(g, dn.inputs[1])
                        if vs is not None and abs(vs - math.sqrt(2.0)) < 1e-4:
                            return dn.inputs[0], (ti, ei, di)
                    elif dn.op == "Mul" and len(dn.inputs) == 2:
                        for xi, ci in ((dn.inputs[0], dn.inputs[1]), (dn.inputs[1], dn.inputs[0])):
                            vs = _scalar_val(g, ci)
                            if vs is not None and abs(vs - (1.0 / math.sqrt(2.0))) < 1e-4:
                                return xi, (ti, ei, di)
                return None

            a, b = n.inputs
            matched = None
            for half_x, add_t in ((a, b), (b, a)):
                hi = prod.get(half_x)
                m = _match_erf_plus_one(add_t)
                if m is not None and hi is not None and hi not in dead_idx and uses[half_x] == 1:
                    hn = nodes[hi]
                    if hn.op == "Mul" and len(hn.inputs) == 2:
                        for xi, ci in ((hn.inputs[0], hn.inputs[1]), (hn.inputs[1], hn.inputs[0])):
                            vh = _scalar_val(g, ci)
                            if xi == m[0] and vh is not None and abs(vh - 0.5) < 1e-5:
                                matched = (xi, m[1] + (hi,))
                                break
                if matched:
                    break
            if not matched:
                for prod_t, c_in in ((a, b), (b, a)):
                    vh = _scalar_val(g, c_in)
                    pi = prod.get(prod_t)
                    if vh is not None and abs(vh - 0.5) < 1e-5 and pi is not None and pi not in dead_idx and uses[prod_t] == 1:
                        pn = nodes[pi]
                        if pn.op == "Mul" and len(pn.inputs) == 2:
                            for xi, add_t in ((pn.inputs[0], pn.inputs[1]), (pn.inputs[1], pn.inputs[0])):
                                m = _match_erf_plus_one(add_t)
                                if m is not None and m[0] == xi:
                                    matched = (xi, m[1] + (pi,))
                                    break
                    if matched:
                        break
            if matched:
                fn = onnx_lite.Node()
                fn.op, fn.name, fn.domain = "FusedGeluErf", n.name, ""
                fn.inputs, fn.outputs, fn.attrs = [matched[0]], list(n.outputs), {}
                repl[i] = fn
                dead_idx.update(matched[1])
                continue

        # 3. Snake / SnakeBeta: y = Add(x, Div(Pow(Sin(Mul(x, alpha)), 2), beta))
        if n.op == "Add" and len(n.inputs) == 2:
            a, b = n.inputs
            for x_in, d_in in ((a, b), (b, a)):
                di = prod.get(d_in)
                if di is None or di in dead_idx or uses[d_in] != 1:
                    continue
                dn = nodes[di]
                is_div = dn.op == "Div" and len(dn.inputs) == 2
                is_mul = dn.op == "Mul" and len(dn.inputs) == 2
                if not (is_div or is_mul):
                    continue
                cand = [(dn.inputs[0], dn.inputs[1], True)] if is_div else [
                    (dn.inputs[0], dn.inputs[1], False), (dn.inputs[1], dn.inputs[0], False)
                ]
                fused_snake = False
                for sq_in, b_in, div_mode in cand:
                    if b_in not in g.weights:
                        continue
                    qi = prod.get(sq_in)
                    if qi is None or qi in dead_idx or uses[sq_in] != 1:
                        continue
                    qn = nodes[qi]
                    if qn.op == "Pow" and len(qn.inputs) == 2:
                        vp = _scalar_val(g, qn.inputs[1])
                        if vp is None or abs(vp - 2.0) > 1e-5:
                            continue
                        sin_in = qn.inputs[0]
                    elif qn.op == "Mul" and len(qn.inputs) == 2 and qn.inputs[0] == qn.inputs[1]:
                        sin_in = qn.inputs[0]
                    else:
                        continue
                    si = prod.get(sin_in)
                    if si is None or si in dead_idx or uses[sin_in] != 1 or nodes[si].op != "Sin":
                        continue
                    m_in = nodes[si].inputs[0]
                    mi = prod.get(m_in)
                    if mi is None or mi in dead_idx or uses[m_in] != 1 or nodes[mi].op != "Mul":
                        continue
                    mn = nodes[mi]
                    a_in = None
                    if mn.inputs[0] == x_in and mn.inputs[1] in g.weights:
                        a_in = mn.inputs[1]
                    elif mn.inputs[1] == x_in and mn.inputs[0] in g.weights:
                        a_in = mn.inputs[0]
                    if a_in is None:
                        continue
                    inv_b_name = b_in
                    if div_mode:
                        inv_b_name = b_in + "#inv"
                        if inv_b_name not in g.weights:
                            g.weights[inv_b_name] = (1.0 / np.asarray(g.weights[b_in], np.float32)).astype(np.float32)
                    fn = onnx_lite.Node()
                    fn.op, fn.name, fn.domain = "FusedSnake", n.name, ""
                    fn.inputs, fn.outputs, fn.attrs = [x_in, a_in, inv_b_name], list(n.outputs), {}
                    repl[i] = fn
                    dead_idx.update((di, qi, si, mi))
                    fused_snake = True
                    break
                if fused_snake:
                    break

    if repl:
        g.nodes = [repl.get(i, n) for i, n in enumerate(nodes) if i not in dead_idx]


class Runner:
    HOST_LIMIT = 4096        # float arrays up to this size stay on the CPU when nothing else is on the GPU
    KEEP = 1 << 30           # buffers kept for the next run; inputs of other lengths cannot reuse them
    CONV_ROWS = 1 << 24      # im2col elements per matmul

    def __init__(self, ctx, path, seed=0, precision="fp16p"):
        self.ctx = ctx
        self.precision = precision    # "fp16p" or "fp32" matmuls and convolutions
        self.g = onnx_lite.load(path)
        _fuse_graph(self.g)
        self.seed = seed
        self.const = {}
        self.half = {}
        self.fallbacks = collections.Counter()
        self.sent = {}
        self._zero1 = None
        last = {}
        for i, n in enumerate(self.g.nodes):
            for x in n.inputs:
                last[x] = i
        keep = set(self.g.outputs)
        self.dead = collections.defaultdict(list)
        for x, i in last.items():
            if x and x not in keep and x not in self.g.weights:
                self.dead[i].append(x)

    # --- moving data -------------------------------------------------------------------------
    def _dummy(self):
        if self._zero1 is None:
            self._zero1 = self.ctx.tensor((1,), data=np.zeros(1, np.float32))
        return self._zero1

    def up(self, a):
        if isinstance(a, GpuArray):
            return a
        if id(a) in self.sent:
            return self.sent[id(a)][1]
        src = a
        is_bool = isinstance(src, np.ndarray) and src.dtype == np.bool_
        a = np.ascontiguousarray(a, np.float32)
        y = GpuArray(self.ctx.tensor((max(1, a.size),), data=a.reshape(-1) if a.size else np.zeros(1, "f")),
                     np.shape(src), is_bool=is_bool)
        self.sent[id(src)] = src, y    # masks and constants are used many times in one run
        return y

    def weight(self, name):
        if name not in self.const:
            self.const[name] = self.up(self.g.weights[name])
        return self.const[name]

    def half_weight(self, name, make):
        if name not in self.half:
            a = np.ascontiguousarray(make(), np.float32 if self.precision == "fp32" else np.float16)
            self.half[name] = self.ctx.tensor(a.shape, a.dtype, data=a)
        return self.half[name]

    def new(self, shape, is_bool: bool = False):
        return GpuArray(self.ctx.tensor((max(1, math.prod(shape)),)), shape, is_bool=is_bool)

    def dispatch(self, name, arrays, push, n):
        if n <= 0:
            return
        g = -(-n // 256)
        self.ctx.debug_dispatch(name, [a.t for a in arrays], push, (min(g, 65280), -(-g // 65280)))

    # --- GPU kernels -------------------------------------------------------------------------
    def binary(self, op, a, b, is_bool: bool = False):
        a, b = self.up(a), self.up(b)
        shape = np.broadcast_shapes(a.shape, b.shape)
        st = []
        for x in (a, b):
            s = (1,) * (len(shape) - len(x.shape)) + x.shape
            st.append([0 if d == 1 else k for d, k in zip(s, _strides(s))])
        y, n = self.new(shape, is_bool=is_bool), math.prod(shape)
        dims, sa, sb = _collapse(shape, *st)
        self.dispatch("nd_binary", [a, b, y], struct.pack("<17i", n, op, *dims, *sa, *sb), n)
        return y

    def where(self, cond, a, b):
        cond, a, b = self.up(cond), self.up(a), self.up(b)
        shape = np.broadcast_shapes(cond.shape, a.shape, b.shape)
        st = []
        for x in (cond, a, b):
            s = (1,) * (len(shape) - len(x.shape)) + x.shape
            st.append([0 if d == 1 else k for d, k in zip(s, _strides(s))])
        y, n = self.new(shape), math.prod(shape)
        dims, sc, sa, sb = _collapse(shape, *st)
        self.dispatch("where_nd", [cond, a, b, y], struct.pack("<21i", n, *dims, *sc, *sa, *sb), n)
        return y

    def copy(self, x, y, dims, ss, ds, src=0, dst=0):
        n = math.prod(dims)
        if n:
            dims, ss, ds = _collapse(dims, ss, ds)
            self.dispatch("nd_copy", [x, y], struct.pack("<18i", n, src, dst, *dims, *ss, *ds), n)
        return y

    def transpose(self, x, perm):
        shape = [x.shape[p] for p in perm]
        st = _strides(x.shape)
        return self.copy(x, self.new(shape, is_bool=x.is_bool), shape, [st[p] for p in perm], _strides(shape))

    def _cumsum_last(self, x_t, outer, L):
        y_t = self.ctx.tensor((max(1, outer * L),))
        n_blocks = -(-L // 1024)
        if n_blocks <= 1:
            self.ctx.debug_dispatch(
                "cumsum_scan", [x_t, y_t, self._dummy()],
                struct.pack("<3i", L, 1, 0), (1, outer))
            return y_t
        bsums = self.ctx.tensor((outer * n_blocks,))
        self.ctx.debug_dispatch(
            "cumsum_scan", [x_t, y_t, bsums],
            struct.pack("<3i", L, n_blocks, 1), (n_blocks, outer))
        scanned = self._cumsum_last(bsums, outer, n_blocks)
        self.ctx.debug_dispatch(
            "cumsum_add", [y_t, scanned],
            struct.pack("<2i", L, n_blocks), (n_blocks, outer))
        return y_t

    def cumsum(self, x, axis):
        x = self.up(x)
        nd = len(x.shape)
        ax = int(axis) % nd
        if ax == nd - 1:
            L = x.shape[-1]
            outer = math.prod(x.shape[:-1])
            return GpuArray(self._cumsum_last(x.t, outer, L), x.shape)
        # Move target axis to last, scan, move back.
        perm = [i for i in range(nd) if i != ax] + [ax]
        inv = [0] * nd
        for i, p in enumerate(perm):
            inv[p] = i
        xt = self.transpose(x, perm)
        L = xt.shape[-1]
        outer = math.prod(xt.shape[:-1])
        yt = GpuArray(self._cumsum_last(xt.t, outer, L), xt.shape)
        return self.transpose(yt, inv)

    def conv(self, x, name, bias, attrs, transposed):
        w = self.g.weights[name]
        B, C, L = x.shape
        group = attrs.get("group", 1)
        K, stride = w.shape[2], (attrs.get("strides") or [1])[0]
        dil, pads = (attrs.get("dilations") or [1])[0], attrs.get("pads") or [0, 0]

        # Direct GPU path for grouped / depthwise Conv1d (eliminates CPU fallback!).
        if group != 1:
            if transposed:
                raise NotImplementedError("grouped transposed convolution")
            C_out = w.shape[0]
            out = (L + pads[0] + pads[1] - dil * (K - 1) - 1) // stride + 1
            y = self.new((B, C_out, out))
            wt = self.weight(name).t
            bt = bias.t if bias is not None else self._dummy()
            self.ctx.debug_dispatch(
                "conv1d_group", [x.t, wt, bt, y.t],
                struct.pack("<10i", C, L, C_out, out, K, stride, dil, pads[0], group, int(bias is not None)),
                (-(-out // 256), C_out, B))
            return y

        if not transposed and K == 1 and stride == 1 and pads[0] == 0 and pads[1] == 0:
            # Pointwise 1x1 conv: direct matmul(W [N, C], X [C, L]) with zero im2col & zero transpose!
            N = w.shape[0]
            if B == 1 and (self.precision == "fp32" or (L % 64) == 0):
                W = self.half_weight(name + "#pw", lambda: np.ascontiguousarray(w.reshape(N, C)))
                p = GpuArray(matmul(W, x.t.reshape((C, L))), (1, N, L))
                if bias is not None:
                    p = self.binary(0, p, GpuArray(bias.t, (1, N, 1)))
                return p

        # Implicit-GEMM direct Conv1d (group == 1, not transposed): zero im2col buffer, zero transpose!
        if not transposed and group == 1:
            C_out = w.shape[0]
            out = (L + pads[0] + pads[1] - dil * (K - 1) - 1) // stride + 1
            if out <= 65535 * 64:
                wkey = name + "#kcn"
                if wkey not in self.const:
                    self.const[wkey] = self.up(np.ascontiguousarray(w.transpose(2, 1, 0), np.float32))
                y = self.new((B, C_out, out))
                bt = bias.t if bias is not None else self._dummy()
                shader = "conv1d_implicit_f16" if (self.precision == "fp16p" and C >= 16 and C_out >= 16) else "conv1d_implicit_f32"
                self.ctx.debug_dispatch(
                    shader, [x.t, self.const[wkey].t, bt, y.t],
                    struct.pack("<9i", C, L, C_out, out, K, stride, dil, pads[0], int(bias is not None)),
                    (-(-out // 64), -(-C_out // 64), B))
                return y

        if transposed:
            out = (L - 1) * stride + dil * (K - 1) + 1 - pads[0] - pads[1]
            # Phase-split ConvTranspose1d (dil == 1, stride > 1): Sx fewer FLOPs & S^2x smaller im2col!
            if stride > 1 and dil == 1:
                N = w.shape[1]
                M = (K + stride - 1) // stride
                q0 = pads[0] // stride
                q_end = (out - 1 + pads[0]) // stride + 1
                Q_total = q_end - q0

                def _pack_tphase():
                    pad_k = M * stride - K
                    wp = np.pad(w, ((0, 0), (0, 0), (0, pad_k))) if pad_k else w
                    return np.ascontiguousarray(
                        wp.reshape(C, N, M, stride).transpose(2, 0, 3, 1)).reshape(M * C, stride * N)

                W = self.half_weight(name + "#tphase", _pack_tphase)
                cols = M * C
                y = self.new((B, N, out))
                bt = bias.t if bias is not None else self._dummy()
                q_step = min(65535 * 32, max(64, self.CONV_ROWS // cols // 64 * 64))
                for b in range(B):
                    xb = x if B == 1 else self.copy(x, self.new((1, C, L)), [C * L], [1], [1], src=b * C * L)
                    for dq in range(0, Q_total, q_step):
                        q_cur = q0 + dq
                        q_rows = min(q_step, Q_total - dq)
                        col = self.ctx.tensor((q_rows, cols))
                        self.ctx.debug_dispatch(
                            "im2col1d_tphase", [xb.t, col],
                            struct.pack("<5i", q_rows, C, L, M, q_cur),
                            (-(-q_rows // 32), -(-C // 8), M))
                        p = matmul(col, W)
                        t_start = max(0, q_cur * stride - pads[0])
                        t_end = min(out, (q_cur + q_rows) * stride - pads[0])
                        t_count = t_end - t_start
                        if t_count > 0:
                            self.ctx.debug_dispatch(
                                "col2out_tphase", [p, bt, y.t],
                                struct.pack("<9i", t_count, N, stride, pads[0], q_cur, t_start,
                                            out, b * N * out, int(bias is not None)),
                                (-(-t_count // 256), N))
                return y

            if B != 1:
                raise NotImplementedError("batched dilated transposed convolution")
            W = self.half_weight(name, lambda: np.ascontiguousarray(w.transpose(2, 0, 1)).reshape(K * C, -1))
        else:
            out = (L + pads[0] + pads[1] - dil * (K - 1) - 1) // stride + 1
            W = self.half_weight(name, lambda: np.ascontiguousarray(w.transpose(2, 1, 0)).reshape(K * C, -1))

        N, cols = W.shape[1], K * C
        y = self.new((B, N, out))
        bt = bias.t if bias is not None else self._dummy()
        step = min(65535 * 32, max(128, self.CONV_ROWS // cols // 128 * 128))
        for b in range(B):
            xb = x if B == 1 else self.copy(x, self.new((1, C, L)), [C * L], [1], [1], src=b * C * L)
            for t0 in range(0, out, step):
                rows = min(step, out - t0)
                col = self.ctx.tensor((rows, cols))
                self.ctx.debug_dispatch(
                    "im2col1d", [xb.t, col],
                    struct.pack("<9i", rows, C, L, K, stride, dil, pads[0], int(transposed), t0),
                    (-(-rows // 32), -(-C // 8), K))
                p = matmul(col, W)
                # Fused 32x32 LDS-tiled transpose [rows, N] -> [N, out] + bias add!
                self.ctx.debug_dispatch(
                    "transpose_bias_2d", [p, bt, y.t],
                    struct.pack("<5i", rows, N, out, b * N * out + t0, int(bias is not None)),
                    (-(-N // 32), -(-rows // 32)))
        return y

    def attention(self, n, v):
        q, k, val = (self.up(x) for x in v[:3])
        mask = v[5] if len(v) > 5 else None
        if isinstance(mask, np.ndarray) and mask.base is not None and 0 in mask.strides:
            view = mask[tuple(slice(0, 1) if s == 0 else slice(None) for s in mask.strides)]
            key = (view.__array_interface__["data"][0], view.shape)   # an Expand: send it once, unexpanded
            if key not in self.sent:
                self.sent[key] = mask, self.up(view)
            mask = self.sent[key][1]
        if len(q.shape) != 3 or q.shape[2] != n.attrs["num_heads"] * 64:
            raise NotImplementedError("attention shape")
        B, T, C = q.shape
        H, S = C // 64, k.shape[1]
        st = [0] * 4
        if mask is not None:
            s = (1,) * (4 - len(mask.shape)) + tuple(mask.shape)
            st = [0 if d == 1 else z for d, z in zip(s, _strides(s))]
        y = self.new(q.shape)
        mt = self.up(mask).t if mask is not None else self._dummy()
        push = struct.pack("<8if", T, S, C, int(mask is not None), *st, n.attrs.get("scale", 0.125))
        if T >= 8:
            shader = "mha_bias_flash_f16" if self.precision == "fp16p" else "mha_bias_flash_f32"
            self.ctx.debug_dispatch(shader, [q.t, k.t, val.t, mt, y.t], push, (-(-T // 64), H, B))
        else:
            self.ctx.debug_dispatch("mha_bias", [q.t, k.t, val.t, mt, y.t], push, (T, H, B))
        return y

    def gpu(self, n, v):
        """Result of the node on the GPU, or NotImplemented."""
        op, x = n.op, v[0]
        w = self.g.weights
        if op in _BINARY:
            return self.binary(_BINARY[op][0], v[0], v[1], is_bool=(op in _BOOL_BINARY))
        if op in _UNARY:
            x, y = self.up(x), self.new(x.shape, is_bool=(op == "Not"))
            c = math.prod(y.shape)
            if op == "Clip":
                lo = float(np.asarray(v[1]).reshape(-1)[0]) if len(v) > 1 and v[1] is not None else -3.402823466e38
                hi = float(np.asarray(v[2]).reshape(-1)[0]) if len(v) > 2 and v[2] is not None else 3.402823466e38
                self.dispatch("nd_unary", [x, y], struct.pack("<2i2f", c, _UNARY[op], lo, hi), c)
            else:
                alpha = float(n.attrs.get("alpha", _ALPHA.get(op, 0.0)))
                self.dispatch("nd_unary", [x, y], struct.pack("<2i2f", c, _UNARY[op], alpha, 0.0), c)
            return y
        if op == "FusedSiLU":
            x, y = self.up(x), self.new(x.shape)
            c = math.prod(y.shape)
            d = GpuArray(self._dummy(), (1,))
            self.dispatch("act_fused", [x, d, d, y], struct.pack("<6i", c, 0, 1, 1, 0, 0), c)
            return y
        if op == "FusedGeluErf":
            x, y = self.up(x), self.new(x.shape)
            c = math.prod(y.shape)
            d = GpuArray(self._dummy(), (1,))
            self.dispatch("act_fused", [x, d, d, y], struct.pack("<6i", c, 1, 1, 1, 0, 0), c)
            return y
        if op == "FusedSnake" and len(x.shape) == 3:
            x, y = self.up(x), self.new(x.shape)
            a_w = self.weight(n.inputs[1])
            b_w = self.weight(n.inputs[2])
            B, C, L = x.shape
            c = B * C * L
            a_st = 1 if math.prod(a_w.shape) == C else 0
            b_st = 1 if math.prod(b_w.shape) == C else 0
            self.dispatch("act_fused", [x, a_w, b_w, y], struct.pack("<6i", c, 2, C, L, a_st, b_st), c)
            return y
        if op == "Where":
            return self.where(v[0], v[1], v[2])
        if op == "MatMul":
            if n.inputs[1] in w and w[n.inputs[1]].ndim == 2 and len(x.shape) >= 2:
                x, W = self.up(x), w[n.inputs[1]]
                y = matmul(x.t.reshape((math.prod(x.shape[:-1]), W.shape[0])), self.half_weight(n.inputs[1], lambda: W))
                return GpuArray(y, x.shape[:-1] + (W.shape[1],))
            a, b = self.up(v[0]), self.up(v[1])
            if len(a.shape) >= 2 and len(b.shape) == 2:
                y = matmul(a.t.reshape((math.prod(a.shape[:-1]), a.shape[-1])), b.t.reshape(b.shape))
                return GpuArray(y, a.shape[:-1] + (b.shape[1],))
            return NotImplemented
        if op == "Gemm":
            a = self.up(v[0])
            ta, tb = bool(n.attrs.get("transA", 0)), bool(n.attrs.get("transB", 0))
            alpha, beta = float(n.attrs.get("alpha", 1.0)), float(n.attrs.get("beta", 1.0))
            if n.inputs[1] in w and not ta:
                W_np = w[n.inputs[1]]
                if tb:
                    W_gpu = self.half_weight(n.inputs[1] + "#T", lambda: np.ascontiguousarray(W_np.T))
                    N_out = W_np.shape[0]
                else:
                    W_gpu = self.half_weight(n.inputs[1], lambda: W_np)
                    N_out = W_np.shape[1]
                y = GpuArray(matmul(a.t.reshape(a.shape), W_gpu), (a.shape[0], N_out))
            else:
                b = self.up(v[1])
                y = GpuArray(matmul(a.t.reshape(a.shape), b.t.reshape(b.shape), trans_a=ta, trans_b=tb),
                             (a.shape[1] if ta else a.shape[0], b.shape[0] if tb else b.shape[1]))
            if alpha != 1.0:
                y = self.binary(2, y, np.array(alpha, np.float32))
            if len(v) > 2 and v[2] is not None:
                c = self.up(v[2])
                if beta != 1.0:
                    c = self.binary(2, c, np.array(beta, np.float32))
                y = self.binary(0, y, c)
            return y
        if op == "LayerNormalization" and n.attrs.get("axis", -1) in (-1, len(x.shape) - 1):
            x = self.up(x)
            y = layer_norm(x.t.reshape((math.prod(x.shape[:-1]), x.shape[-1])), self.weight(n.inputs[1]).t, self.weight(n.inputs[2]).t,
                           n.attrs.get("epsilon", 1e-5))
            return GpuArray(y, x.shape)
        if op in ("Conv", "ConvTranspose") and len(x.shape) == 3:
            bias = self.weight(n.inputs[2]) if len(n.inputs) > 2 and n.inputs[2] else None
            return self.conv(self.up(x), n.inputs[1], bias, n.attrs, op == "ConvTranspose")
        if op == "MultiHeadAttention":
            return self.attention(n, v)
        if op == "STFT":
            x = self.up(x)
            step = int(np.asarray(v[1]).reshape(-1)[0])
            win = v[2] if len(v) > 2 else None
            size = int(win.shape[0]) if win is not None else int(np.asarray(v[3]).reshape(-1)[0])
            B = x.shape[0]
            L = math.prod(x.shape[1:])
            n_frames = (L - size) // step + 1
            onesided = bool(n.attrs.get("onesided", 1))
            out_bins = (size // 2 + 1) if onesided else size
            log2_n = int(round(math.log2(size))) if (size > 0 and (size & (size - 1)) == 0) else -1
            wt = self.up(win).t if win is not None else self._dummy()
            y = self.new((B, n_frames, out_bins, 2))
            self.ctx.debug_dispatch(
                "stft_rfft", [x.t, wt, y.t],
                struct.pack("<7i", L, size, step, n_frames, out_bins, int(win is not None), log2_n),
                (n_frames, B))
            return y
        if not isinstance(x, GpuArray) and op != "Concat":
            return NotImplemented
        if op == "Cast":
            to_dt = _TYPES[n.attrs["to"]]
            if to_dt == np.float32:
                return GpuArray(x.t, x.shape, is_bool=False)
            if to_dt == np.bool_:
                return GpuArray(x.t, x.shape, is_bool=True)
            return NotImplemented
        if op == "CumSum":
            return self.cumsum(x, int(np.asarray(v[1]).reshape(-1)[0]))
        if op in _REDUCE_OP:
            axes = v[1] if len(v) > 1 and v[1] is not None else n.attrs.get("axes")
            keepdims = bool(n.attrs.get("keepdims", 1))
            nd = len(x.shape)
            if axes is None:
                ax_list = list(range(nd))
            else:
                ax_list = sorted({int(a) % nd for a in np.asarray(axes).reshape(-1)})
            # Single contiguous block of axes can be reduced in one dispatch.
            if ax_list and ax_list == list(range(ax_list[0], ax_list[-1] + 1)):
                outer = math.prod(x.shape[:ax_list[0]])
                rlen = math.prod(x.shape[ax_list[0]:ax_list[-1] + 1])
                inner = math.prod(x.shape[ax_list[-1] + 1:])
                if keepdims:
                    out_shape = tuple(1 if i in ax_list else d for i, d in enumerate(x.shape))
                else:
                    out_shape = tuple(d for i, d in enumerate(x.shape) if i not in ax_list)
                y = self.new(out_shape)
                self.ctx.debug_dispatch(
                    "reduce_nd", [x.t, y.t],
                    struct.pack("<4i", outer, rlen, inner, _REDUCE_OP[op]),
                    (inner, outer))
                return y
            return NotImplemented
        if op in ("Reshape", "Unsqueeze", "Squeeze"):
            return GpuArray(x.t, _shape_op(n, x.shape, v), is_bool=x.is_bool)
        if op == "Transpose":
            return self.transpose(x, n.attrs.get("perm") or list(range(len(x.shape)))[::-1])
        if op == "Expand":
            s = np.broadcast_shapes(x.shape, tuple(int(d) for d in v[1]))
            p = (1,) * (len(s) - len(x.shape)) + x.shape
            return self.copy(x, self.new(s, is_bool=x.is_bool), s,
                             [0 if d == 1 else k for d, k in zip(p, _strides(p))], _strides(s))
        if op == "Tile":
            reps = [int(c) for c in v[1]]
            s = [d * c for d, c in zip(x.shape, reps)]
            inter, ss, st = [], [], _strides(x.shape)
            for d, c, k in zip(x.shape, reps, st):
                if c != 1:
                    inter += [c, d]
                    ss += [0, k]
                else:
                    inter.append(d)
                    ss.append(k)
            return self.copy(x, self.new(s, is_bool=x.is_bool), inter, ss, _strides(inter))
        if op == "Concat":
            xs = [self.up(a) for a in v]
            ax = n.attrs["axis"] % len(xs[0].shape)
            s = list(xs[0].shape)
            s[ax] = sum(a.shape[ax] for a in xs)
            y, at, ds = self.new(s, is_bool=xs[0].is_bool), 0, _strides(s)
            for a in xs:
                self.copy(a, y, a.shape, _strides(a.shape), ds, dst=at * ds[ax])
                at += a.shape[ax]
            return y
        if op == "Slice":
            s, src, st = list(x.shape), 0, _strides(x.shape)
            axes = v[3] if len(v) > 3 and v[3] is not None else range(len(v[1]))
            steps = v[4] if len(v) > 4 and v[4] is not None else [1] * len(v[1])
            for a, b, e, k in zip(axes, v[1], v[2], steps):
                a = int(a) % len(s)
                b, e, k = slice(int(b), int(e), int(k)).indices(x.shape[a])
                s[a], src = len(range(b, e, k)), src + b * st[a]
                st[a] *= k
            return self.copy(x, self.new(s, is_bool=x.is_bool), s, st, _strides(s), src=src)
        if op == "Resize" and n.attrs.get("mode") == "nearest":
            f = [int(c) for c in v[2]]
            s = [d * c for d, c in zip(x.shape, f)]
            inter, ss, st = [], [], _strides(x.shape)
            for d, c, k in zip(x.shape, f, st):
                inter += [d, c]
                ss += [k, 0]
            return self.copy(x, self.new(s, is_bool=x.is_bool), inter, ss, _strides(inter))
        if op == "Pad":
            mode_str = n.attrs.get("mode", "constant")
            if mode_str in _PAD_MODE and len(x.shape) <= 5:
                p, r = [int(i) for i in v[1]], len(x.shape)
                if min(p) >= 0:
                    pad_val = 0.0 if (len(v) < 3 or v[2] is None) else float(np.asarray(v[2]).reshape(-1)[0])
                    s = [p[i] + d + p[i + r] for i, d in enumerate(x.shape)]
                    n_el = math.prod(s)
                    y = self.new(s, is_bool=x.is_bool)
                    pad_5 = 5 - r
                    in_dims = [1] * pad_5 + list(x.shape)
                    out_dims = [1] * pad_5 + s
                    pad_pre = [0] * pad_5 + p[:r]
                    in_st = [0] * pad_5 + _strides(x.shape)
                    self.dispatch(
                        "pad_nd", [x, y],
                        struct.pack("<2if20i", n_el, _PAD_MODE[mode_str], pad_val,
                                    *in_dims, *out_dims, *pad_pre, *in_st), n_el)
                    return y
        return NotImplemented

    # --- the graph ---------------------------------------------------------------------------
    def wants_gpu(self, n, v):
        if self.ctx is None:
            return False
        if any(isinstance(x, GpuArray) for x in v):
            return True
        return n.op in ("MatMul", "Gemm", "Conv", "ConvTranspose", "LayerNormalization", "MultiHeadAttention", "STFT") and \
            v[0].dtype == np.float32 and v[0].size > self.HOST_LIMIT

    def run(self, trace=None, **feeds):
        rng = np.random.default_rng(self.seed)
        self.sent.clear()
        env = dict(feeds)
        w = self.g.weights
        with matmul_precision_scope(self.precision), np.errstate(all="ignore"):
            for i, n in enumerate(self.g.nodes):
                v = [None if not x else env[x] if x in env else w[x] for x in n.inputs]
                y = NotImplemented
                if n.op == "Shape":
                    y = np.array(v[0].shape, np.int64)
                elif self.wants_gpu(n, v):
                    try:
                        y = self.gpu(n, v)
                    except NotImplementedError:
                        y = NotImplemented
                    if y is NotImplemented:
                        self.fallbacks[n.op] += 1
                        v = [x.numpy() if isinstance(x, GpuArray) else x for x in v]
                if y is NotImplemented:
                    y = cpu(n, v, rng)
                env[n.outputs[0]] = y
                if trace:
                    trace(i, n, y)
                for x in self.dead.get(i, ()):
                    env.pop(x, None)
            out = [env[o].numpy() if isinstance(env[o], GpuArray) else env[o] for o in self.g.outputs]
        del env, v, y
        self.sent.clear()
        if self.ctx is not None and self.ctx.memory()[1] > self.KEEP:
            self.ctx.trim(self.KEEP)
        return out


def _shape_op(n, shape, v):
    if n.op == "Reshape":
        s = [shape[i] if int(d) == 0 else int(d) for i, d in enumerate(v[1])]
        if -1 in s:
            s[s.index(-1)] = math.prod(shape) // max(1, -math.prod(s))
        return tuple(s)
    axes = v[1] if len(v) > 1 and v[1] is not None else n.attrs.get("axes")
    if n.op == "Squeeze":
        axes = [int(a) % len(shape) for a in axes] if axes is not None else [i for i, d in enumerate(shape) if d == 1]
        return tuple(d for i, d in enumerate(shape) if i not in axes)
    r = len(shape) + len(axes)
    axes, it = {int(a) % r for a in axes}, iter(shape)
    return tuple(1 if i in axes else next(it) for i in range(r))


_TYPES = onnx_lite._DTYPES


def cpu(n, v, rng):
    op, a, x = n.op, n.attrs, v[0] if v else None
    if op in _BINARY:
        if op == "Div" and x.dtype.kind in "iu":
            return (x // v[1]).astype(x.dtype)
        res = np.asarray(_BINARY[op][1](x, v[1]))
        return res if op in _BOOL_BINARY else res.astype(x.dtype)
    if op in ("Reshape", "Unsqueeze", "Squeeze"):
        return np.asarray(x).reshape(_shape_op(n, np.shape(x), v))
    if op == "Gather":
        return np.take(x, v[1], a.get("axis", 0))
    if op == "Concat":
        return np.concatenate(v, a["axis"])
    if op == "Expand":
        return np.broadcast_to(x, np.broadcast_shapes(x.shape, tuple(v[1])))
    if op == "FusedSiLU":
        return (x / (1.0 + np.exp(-x))).astype(np.float32)
    if op == "FusedGeluErf":
        return (0.5 * x * (1.0 + np.vectorize(math.erf, otypes="f")(x * 0.7071067811865475))).astype(np.float32)
    if op == "FusedSnake":
        s = np.sin(x * v[1])
        return (x + (s * s) * v[2]).astype(np.float32)
    if op == "Where":
        return np.where(x, v[1], v[2])
    if op == "Not":
        return np.logical_not(x)
    if op == "Cast":
        return np.asarray(x).astype(_TYPES[a["to"]])
    if op == "Slice":
        axes = v[3] if len(v) > 3 and v[3] is not None else range(len(v[1]))
        steps = v[4] if len(v) > 4 and v[4] is not None else [1] * len(v[1])
        s = [slice(None)] * x.ndim
        for k, b, e, st in zip(axes, v[1], v[2], steps):
            b, e, st = int(b), int(e), int(st)
            s[int(k)] = slice(b, None if st < 0 and e < -x.shape[int(k)] else e, st)
        return x[tuple(s)]
    if op == "Transpose":
        return np.transpose(x, a.get("perm") or None)
    if op == "Range":
        return np.arange(x, v[1], v[2]).astype(x.dtype)
    if op == "ConstantOfShape":
        val = a.get("value")
        val = np.zeros(1, np.float32) if val is None else val
        return np.full(tuple(int(d) for d in x), val.reshape(-1)[0], val.dtype)
    if op == "Constant":
        return next(iter(a.values()))
    if op == "ScatterND":
        y = np.array(x)
        y[tuple(np.moveaxis(v[1], -1, 0))] = v[2]
        return y
    if op == "Tile":
        return np.tile(x, tuple(v[1]))
    if op == "Clip":
        return np.clip(x, v[1] if len(v) > 1 else None, v[2] if len(v) > 2 else None).astype(x.dtype)
    if op == "ReduceMax":
        axes = v[1] if len(v) > 1 and v[1] is not None else a.get("axes")
        return np.max(x, tuple(int(i) for i in axes) if axes is not None else None, keepdims=bool(a.get("keepdims", 1)))
    if op in ("ReduceSum", "ReduceL2", "ReduceMean"):
        axes = v[1] if len(v) > 1 and v[1] is not None else a.get("axes")
        ax = tuple(int(i) for i in axes) if axes is not None else None
        if op == "ReduceMean":
            return np.mean(x, ax, keepdims=bool(a.get("keepdims", 1))).astype(x.dtype)
        y = np.sum(x * x if op == "ReduceL2" else x, ax, keepdims=bool(a.get("keepdims", 1)))
        return (np.sqrt(y) if op == "ReduceL2" else y).astype(x.dtype)
    if op == "CumSum":
        return np.cumsum(x, int(v[1])).astype(x.dtype)
    if op == "Floor":
        return np.floor(x)
    if op == "RandomNormalLike":
        return rng.standard_normal(x.shape, np.float32)
    if op == "RandomUniformLike":
        return (a.get("low", 0.0) + (a.get("high", 1.0) - a.get("low", 0.0)) * rng.random(x.shape, np.float32)).astype("f")
    if op == "MatMul":
        return x @ v[1]
    if op == "Gemm":
        y = a.get("alpha", 1.0) * (x.T if a.get("transA") else x) @ (v[1].T if a.get("transB") else v[1])
        return (y + a.get("beta", 1.0) * v[2]).astype("f") if len(v) > 2 else y.astype("f")
    if op == "Pad":
        p, r = [int(i) for i in v[1]], x.ndim
        pairs = list(zip(p[:r], p[r:]))
        if a.get("mode", "constant") == "constant":
            return np.pad(x, pairs, constant_values=0 if len(v) < 3 or v[2] is None else np.asarray(v[2]).reshape(-1)[0])
        return np.pad(x, pairs, mode={"reflect": "reflect", "edge": "edge"}[a["mode"]])
    if op == "STFT":
        step, win = int(v[1]), v[2]
        size = len(win) if win is not None else int(v[3])
        s = x.reshape(x.shape[0], -1)
        f = np.lib.stride_tricks.sliding_window_view(s, size, 1)[:, ::step] * (1 if win is None else win)
        y = np.fft.rfft(f, axis=-1) if a.get("onesided", 1) else np.fft.fft(f, axis=-1)
        return np.stack([y.real, y.imag], -1).astype("f")
    if op == "Resize":
        for ax, c in enumerate(v[2]):
            x = np.repeat(x, int(c), ax) if c != 1 else x
        return x
    if op in _UNARY:
        k = a.get("alpha", _ALPHA.get(op, 0))
        if op == "Erf":
            return np.vectorize(math.erf, otypes="f")(x)
        return np.asarray({"Sin": np.sin, "Cos": np.cos, "Tanh": np.tanh, "Exp": np.exp, "Abs": np.abs,
                           "Sqrt": np.sqrt, "Neg": np.negative, "Reciprocal": np.reciprocal,
                           "Softplus": lambda z: np.logaddexp(0, z), "Sigmoid": lambda z: 1 / (1 + np.exp(-z)),
                           "LeakyRelu": lambda z: np.where(z < 0, k * z, z),
                           "Elu": lambda z: np.where(z < 0, k * np.expm1(z), z)}[op](x), np.float32)
    if op == "LayerNormalization":
        m = x.mean(-1, keepdims=True)
        return ((x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + a.get("epsilon", 1e-5)) * v[1] + v[2]).astype("f")
    if op == "MultiHeadAttention":
        B, T, C = x.shape
        H = a["num_heads"]
        q, k, z = (t.reshape(B, -1, H, t.shape[2] // H).transpose(0, 2, 1, 3) for t in v[:3])
        s = q @ k.transpose(0, 1, 3, 2) * a.get("scale", 1 / math.sqrt(C // H))
        if len(v) > 5 and v[5] is not None:
            s = s + v[5]
        s = np.exp(s - s.max(-1, keepdims=True))
        return (s / s.sum(-1, keepdims=True) @ z).transpose(0, 2, 1, 3).reshape(B, T, -1).astype("f")
    if op in ("Conv", "ConvTranspose"):
        import torch
        w = torch.from_numpy(np.array(v[1]))
        b = torch.from_numpy(np.array(v[2])) if len(v) > 2 and v[2] is not None else None
        p, st, d = a.get("pads") or [0, 0], (a.get("strides") or [1])[0], (a.get("dilations") or [1])[0]
        t = torch.from_numpy(np.array(x))
        if op == "Conv":
            return torch.conv1d(torch.nn.functional.pad(t, p), w, b, st, 0, d, a.get("group", 1)).numpy()
        y = torch.conv_transpose1d(t, w, b, st, 0, 0, a.get("group", 1), d)
        return y[:, :, p[0]:y.shape[2] - p[1]].numpy()
    raise NotImplementedError(op)
