"""PyTorch-backend YOLOv8 / YOLOv11 GPU runner for OwlCompute (RX 5700 Vulkan).

Provides two modes:
  1. ``compile_torch_model(model, ctx, input_shape=(1, 3, 640, 640))`` (fast):
     Traces the PyTorch model into an optimized NHWC FP16 computation graph
     with fused Conv+BN+SiLU+ResidualSkip, zero-copy channel concat/split
     aliasing, and single-flush execution via ``owl.VisionRunner``.
  2. ``accelerate_torch_model(model, ctx)`` (legacy eager wrapper):
     Replaces individual Conv/Pool/Upsample modules with PyTorch wrappers.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import owlcompute as owl


def _fold_conv_bn(conv: nn.Conv2d, bn: Optional[nn.BatchNorm2d]):
    w = conv.weight.detach().float().cpu().numpy()
    b = (conv.bias.detach().float().cpu().numpy()
         if conv.bias is not None else np.zeros(w.shape[0], dtype=np.float32))
    if bn is not None:
        gamma = bn.weight.detach().float().cpu().numpy()
        beta = bn.bias.detach().float().cpu().numpy()
        mean = bn.running_mean.detach().float().cpu().numpy()
        var = bn.running_var.detach().float().cpu().numpy()
        scale = gamma / np.sqrt(var + bn.eps)
        w = w * scale.reshape(-1, 1, 1, 1)
        b = (b - mean) * scale + beta
    return np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


class OwlConv2d(nn.Module):
    """Drop-in PyTorch module executing Conv2d (+ optional folded BN + SiLU) on RX 5700."""

    def __init__(self, ctx: owl.Context, w_np: np.ndarray, b_np: Optional[np.ndarray],
                 stride: int, pad: int, groups: int = 1, act: int = 0):
        super().__init__()
        self.ctx = ctx
        self.stride = int(stride)
        self.pad = int(pad)
        self.groups = int(groups)
        self.act = int(act)
        self.w_owl = ctx.tensor(w_np.shape, dtype=np.float32, data=w_np)
        self.b_owl = (ctx.tensor(b_np.shape, dtype=np.float32, data=b_np)
                      if b_np is not None else None)
        # Optional LoRA adapter (for 1x1 or general Conv2d: delta_W = scale * B @ A)
        self.lora_a: Optional[owl.Tensor] = None
        self.lora_b: Optional[owl.Tensor] = None
        self.lora_scale: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.detach().float().cpu().contiguous().numpy()
        outs = []
        for n in range(x_np.shape[0]):
            xt = self.ctx.tensor(x_np[n].shape, dtype=np.float32, data=x_np[n])
            yt = owl.conv2d(xt, self.w_owl, self.b_owl, self.stride, self.pad,
                            self.groups, self.act)
            outs.append(yt.numpy())
        return torch.from_numpy(np.stack(outs, axis=0))


class OwlMaxPool2d(nn.Module):
    def __init__(self, ctx: owl.Context, k: int, stride: int, pad: int):
        super().__init__()
        self.ctx = ctx
        self.k = int(k)
        self.stride = int(stride)
        self.pad = int(pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.detach().float().cpu().contiguous().numpy()
        outs = []
        for n in range(x_np.shape[0]):
            xt = self.ctx.tensor(x_np[n].shape, dtype=np.float32, data=x_np[n])
            outs.append(owl.maxpool2d(xt, self.k, self.stride, self.pad).numpy())
        return torch.from_numpy(np.stack(outs, axis=0))


class OwlUpsample2d(nn.Module):
    def __init__(self, ctx: owl.Context, scale: int = 2):
        super().__init__()
        self.ctx = ctx
        self.scale = int(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.detach().float().cpu().contiguous().numpy()
        outs = []
        for n in range(x_np.shape[0]):
            xt = self.ctx.tensor(x_np[n].shape, dtype=np.float32, data=x_np[n])
            outs.append(owl.upsample2d(xt, self.scale).numpy())
        return torch.from_numpy(np.stack(outs, axis=0))


def _match_conv_block(child: nn.Module):
    """Return (conv, bn, act_code) if child is Ultralytics Conv or standalone Conv2d."""
    if (hasattr(child, "conv") and isinstance(child.conv, nn.Conv2d)
            and hasattr(child, "act") and child.conv.dilation == (1, 1)):
        c = child.conv
        if c.stride[0] == c.stride[1] and c.padding[0] == c.padding[1]:
            bn = child.bn if hasattr(child, "bn") and isinstance(child.bn, nn.BatchNorm2d) else None
            act_code = 1 if isinstance(child.act, nn.SiLU) else (
                2 if isinstance(child.act, nn.Sigmoid) else 0)
            if act_code != 0 or isinstance(child.act, nn.Identity):
                if c.groups == 1 or (c.groups == c.in_channels and c.out_channels == c.in_channels):
                    return c, bn, act_code
    if isinstance(child, nn.Conv2d) and child.dilation == (1, 1):
        if (child.stride[0] == child.stride[1] and child.padding[0] == child.padding[1]
                and (child.groups == 1 or (child.groups == child.in_channels
                                           and child.out_channels == child.in_channels))):
            return child, None, 0
    return None


def accelerate_torch_model(model: nn.Module, ctx: owl.Context) -> int:
    """Recursively replace Ultralytics Conv (Conv+BN+SiLU), standalone Conv2d,
    MaxPool2d, and nearest Upsample modules with OwlCompute RX 5700 GPU modules.
    Returns the number of accelerated modules."""
    model.eval()
    count = 0
    for name, child in list(model.named_children()):
        matched = _match_conv_block(child)
        if matched is not None:
            c, bn, act_code = matched
            w_np, b_np = _fold_conv_bn(c, bn)
            setattr(model, name, OwlConv2d(ctx, w_np, b_np, c.stride[0], c.padding[0],
                                           c.groups, act_code))
            count += 1
            continue
        if isinstance(child, nn.MaxPool2d):
            k = child.kernel_size if isinstance(child.kernel_size, int) else child.kernel_size[0]
            s = child.stride if isinstance(child.stride, int) else child.stride[0]
            p = child.padding if isinstance(child.padding, int) else child.padding[0]
            setattr(model, name, OwlMaxPool2d(ctx, k, s, p))
            count += 1
            continue
        if isinstance(child, nn.Upsample) and child.mode == "nearest" and child.scale_factor is not None:
            sf = int(child.scale_factor if isinstance(child.scale_factor, (int, float))
                     else child.scale_factor[0])
            setattr(model, name, OwlUpsample2d(ctx, sf))
            count += 1
            continue
        count += accelerate_torch_model(child, ctx)
    return count


# ---------------------------------------------------------------------------
# Compiled NHWC FP16 Graph Runner (compile_torch_model)
# ---------------------------------------------------------------------------

def _align16(v: int) -> int:
    return ((v + 15) // 16) * 16


@dataclass
class _IRNode:
    kind: str  # "conv2d", "maxpool2d", "upsample2d", "add", "cat", "slice", "nop"
    out_val: int
    shape: Tuple[int, int, int]  # (C, H, W)
    inputs: List[int] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    skip_val: Optional[int] = None


class _TraceGraph:
    def __init__(self, in_c: int, in_h: int, in_w: int):
        self.val_shapes: Dict[int, Tuple[int, int, int]] = {0: (in_c, in_h, in_w)}
        self.nodes: List[_IRNode] = []
        self._next_val = 1

    def new_val(self, shape: Tuple[int, int, int]) -> int:
        v = self._next_val
        self._next_val += 1
        self.val_shapes[v] = shape
        return v

    def add_node(self, kind: str, shape: Tuple[int, int, int], inputs: List[int],
                 **attrs: Any) -> "_TraceTensor":
        v = self.new_val(shape)
        self.nodes.append(_IRNode(kind=kind, out_val=v, shape=shape, inputs=inputs, attrs=attrs))
        return _TraceTensor(self, v, shape)


class _TraceTensor:
    dtype = torch.float32
    device = torch.device("cpu")

    def __init__(self, graph: _TraceGraph, val_id: int, chw: Tuple[int, int, int]):
        self._g = graph
        self._id = val_id
        self._chw = chw
        self.shape = (1, chw[0], chw[1], chw[2])

    @property
    def ndim(self) -> int:
        return 4

    def dim(self) -> int:
        return 4

    def size(self, dim: Optional[int] = None):
        return self.shape if dim is None else self.shape[dim]

    def __add__(self, other):
        if not isinstance(other, _TraceTensor) or other._chw != self._chw:
            raise NotImplementedError(f"Unsupported add operands: {self.shape} vs {type(other)}")
        return self._g.add_node("add", self._chw, [self._id, other._id])

    def __radd__(self, other):
        return self.__add__(other)

    def chunk(self, chunks: int, dim: int = 0) -> Tuple["_TraceTensor", ...]:
        if dim not in (1, -3):
            raise NotImplementedError(f"Trace only supports channel chunk (dim=1), got dim={dim}")
        c, h, w = self._chw
        sizes = [c // chunks + (1 if i < c % chunks else 0) for i in range(chunks)]
        return self.split(sizes, dim=1)

    def split(self, split_size, dim: int = 0) -> Tuple["_TraceTensor", ...]:
        if dim not in (1, -3):
            raise NotImplementedError(f"Trace only supports channel split (dim=1), got dim={dim}")
        c, h, w = self._chw
        if isinstance(split_size, int):
            sizes = []
            rem = c
            while rem > 0:
                take = min(split_size, rem)
                sizes.append(take)
                rem -= take
        else:
            sizes = list(split_size)
        if sum(sizes) != c:
            raise ValueError(f"Split sizes {sizes} do not sum to {c}")
        out = []
        off = 0
        for sz in sizes:
            out.append(self._g.add_node("slice", (sz, h, w), [self._id], off=off, len=sz))
            off += sz
        return tuple(out)

    def __getitem__(self, key):
        if (isinstance(key, tuple) and len(key) >= 2 and key[0] == slice(None)
                and isinstance(key[1], slice) and all(k == slice(None) for k in key[2:])):
            c, h, w = self._chw
            start, stop, step = key[1].indices(c)
            if step != 1:
                raise NotImplementedError("Strided channel slice not supported")
            return self._g.add_node("slice", (stop - start, h, w), [self._id],
                                    off=start, len=stop - start)
        raise NotImplementedError(f"Unsupported slice key: {key}")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.cat:
            tensors = args[0]
            dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            if dim not in (1, -3):
                raise NotImplementedError(f"Trace only supports torch.cat(..., dim=1), got {dim}")
            ts = list(tensors)
            g = ts[0]._g
            h, w = ts[0]._chw[1], ts[0]._chw[2]
            c_tot = sum(t._chw[0] for t in ts)
            return g.add_node("cat", (c_tot, h, w), [t._id for t in ts],
                              c_list=[t._chw[0] for t in ts])
        if func is torch.chunk:
            return args[0].chunk(args[1], dim=kwargs.get("dim", args[2] if len(args) > 2 else 0))
        if func is torch.split:
            return args[0].split(args[1], dim=kwargs.get("dim", args[2] if len(args) > 2 else 0))
        if func is torch.add:
            return args[0].__add__(args[1])
        raise NotImplementedError(f"Unsupported torch op in VisionRunner trace: {func}")


class _TraceConv(nn.Module):
    def __init__(self, w_np: np.ndarray, b_np: np.ndarray, stride: int, pad: int, groups: int,
                 act: int):
        super().__init__()
        self.w_np = w_np
        self.b_np = b_np
        self.stride = int(stride)
        self.pad = int(pad)
        self.groups = int(groups)
        self.act = int(act)

    def forward(self, x: _TraceTensor) -> _TraceTensor:
        c_in, h, w = x._chw
        c_out, _, kh, kw = self.w_np.shape
        ho = (h + 2 * self.pad - kh) // self.stride + 1
        wo = (w + 2 * self.pad - kw) // self.stride + 1
        return x._g.add_node(
            "conv2d", (c_out, ho, wo), [x._id],
            w=self.w_np, b=self.b_np, h=h, w_dim=w, c_in=c_in, c_out=c_out,
            kh=kh, kw=kw, stride=self.stride, pad=self.pad, groups=self.groups, act=self.act,
        )


class _TraceMaxPool(nn.Module):
    def __init__(self, k: int, stride: int, pad: int):
        super().__init__()
        self.k = int(k)
        self.stride = int(stride)
        self.pad = int(pad)

    def forward(self, x: _TraceTensor) -> _TraceTensor:
        c, h, w = x._chw
        ho = (h + 2 * self.pad - self.k) // self.stride + 1
        wo = (w + 2 * self.pad - self.k) // self.stride + 1
        return x._g.add_node("maxpool2d", (c, ho, wo), [x._id],
                             h=h, w_dim=w, c=c, k=self.k, stride=self.stride, pad=self.pad)


class _TraceUpsample(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.scale = int(scale)

    def forward(self, x: _TraceTensor) -> _TraceTensor:
        c, h, w = x._chw
        return x._g.add_node("upsample2d", (c, h * self.scale, w * self.scale), [x._id],
                             h=h, w_dim=w, c=c, scale=self.scale)


def _rewrite_for_trace(model: nn.Module) -> None:
    model.eval()
    for name, child in list(model.named_children()):
        matched = _match_conv_block(child)
        if matched is not None:
            c, bn, act_code = matched
            w_np, b_np = _fold_conv_bn(c, bn)
            setattr(model, name, _TraceConv(w_np, b_np, c.stride[0], c.padding[0],
                                            c.groups, act_code))
            continue
        if isinstance(child, nn.MaxPool2d):
            k = child.kernel_size if isinstance(child.kernel_size, int) else child.kernel_size[0]
            s = child.stride if isinstance(child.stride, int) else child.stride[0]
            p = child.padding if isinstance(child.padding, int) else child.padding[0]
            setattr(model, name, _TraceMaxPool(k, s, p))
            continue
        if isinstance(child, nn.Upsample) and child.mode == "nearest" and child.scale_factor is not None:
            sf = int(child.scale_factor if isinstance(child.scale_factor, (int, float))
                     else child.scale_factor[0])
            setattr(model, name, _TraceUpsample(sf))
            continue
        _rewrite_for_trace(child)


def _flatten_outputs(obj: Any) -> Tuple[List[_TraceTensor], Any]:
    """Flatten nested tuple/list/_TraceTensor into (flat_list, reconstruct_fn)."""
    if isinstance(obj, _TraceTensor):
        return [obj], lambda items: items[0]
    if isinstance(obj, (tuple, list)):
        flat: List[_TraceTensor] = []
        counts = []
        fns = []
        for elem in obj:
            sub_flat, sub_fn = _flatten_outputs(elem)
            counts.append(len(sub_flat))
            fns.append(sub_fn)
            flat.extend(sub_flat)
        cls = type(obj)

        def _reconstruct(items):
            pos = 0
            built = []
            for cnt, fn in zip(counts, fns):
                built.append(fn(items[pos:pos + cnt]))
                pos += cnt
            return cls(built)

        return flat, _reconstruct
    raise NotImplementedError(f"Unsupported model output type: {type(obj)}")


class CompiledVisionModel(nn.Module):
    """Compiled NHWC FP16 GPU model executing in a single Vulkan submit/flush."""

    def __init__(self, runner: owl.VisionRunner, in_shape: Tuple[int, int, int],
                 out_specs: List[Tuple[int, int, int]], reconstruct_fn):
        super().__init__()
        self.runner = runner
        self.in_shape = in_shape
        self.out_specs = out_specs
        self._reconstruct = reconstruct_fn
        total_out = sum(c * h * w for c, h, w in out_specs)
        self._out_flat = np.empty((total_out,), dtype=np.float32)

    def run_numpy(self, x_nchw: np.ndarray) -> Tuple[np.ndarray, ...]:
        self.runner.run(x_nchw, self._out_flat)
        arrays = []
        pos = 0
        for c, h, w in self.out_specs:
            n = c * h * w
            arrays.append(self._out_flat[pos:pos + n].reshape(1, c, h, w).copy())
            pos += n
        return self._reconstruct(arrays)

    def run_gpu_core(self) -> None:
        """Execute compute graph VRAM->VRAM without CPU upload/download."""
        self.runner.run(None, None)

    def forward(self, x: torch.Tensor):
        x_np = x.detach().float().cpu().contiguous().numpy()
        if x_np.ndim == 4:
            if x_np.shape[0] != 1:
                raise NotImplementedError("CompiledVisionModel supports batch=1")
            x_np = x_np[0]
        self.runner.run(x_np, self._out_flat)
        tensors = []
        pos = 0
        for c, h, w in self.out_specs:
            n = c * h * w
            t = torch.from_numpy(self._out_flat[pos:pos + n].reshape(1, c, h, w).copy())
            tensors.append(t)
            pos += n
        return self._reconstruct(tensors)


@dataclass
class _SlotGroup:
    gid: int
    h: int
    w: int
    c_stride: int
    birth: int
    death: int
    phys_buf: int = -1


def compile_torch_model(model: nn.Module, ctx: owl.Context,
                        input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640)) -> CompiledVisionModel:
    """Trace and compile a PyTorch CNN/YOLO model onto an optimized NHWC FP16 VisionRunner."""
    if len(input_shape) != 4 or input_shape[0] != 1:
        raise ValueError(f"compile_torch_model expects (1, C, H, W), got {input_shape}")
    _, in_c, in_h, in_w = input_shape

    traced_mod = copy.deepcopy(model).eval()
    if (_match_conv_block(traced_mod) is not None
            or isinstance(traced_mod, (nn.MaxPool2d, nn.Upsample))):
        traced_mod = nn.Sequential(traced_mod)
    _rewrite_for_trace(traced_mod)
    graph = _TraceGraph(in_c, in_h, in_w)
    x_tr = _TraceTensor(graph, 0, (in_c, in_h, in_w))
    with torch.no_grad():
        raw_out = traced_mod(x_tr)
    out_tensors, reconstruct_fn = _flatten_outputs(raw_out)
    out_val_ids = [t._id for t in out_tensors]
    out_set = set(out_val_ids)

    nodes = graph.nodes
    prod_of: Dict[int, int] = {0: -1}
    for i, nd in enumerate(nodes):
        prod_of[nd.out_val] = i

    def _recompute_uses() -> Dict[int, int]:
        u: Dict[int, int] = {v: 0 for v in graph.val_shapes}
        for nd in nodes:
            if nd.kind == "nop":
                continue
            for iv in nd.inputs:
                u[iv] = u.get(iv, 0) + 1
            if nd.skip_val is not None:
                u[nd.skip_val] = u.get(nd.skip_val, 0) + 1
        for ov in out_val_ids:
            u[ov] = u.get(ov, 0) + 1
        return u

    # Pass 1: Fuse residual `add(a, b)` into single-use conv2d producer.
    uses = _recompute_uses()
    for i, nd in enumerate(nodes):
        if nd.kind != "add":
            continue
        a, b = nd.inputs
        pa, pb = prod_of[a], prod_of[b]
        # Prefer fusing into the later producer so skip is guaranteed live beforehand.
        candidates = [(b, a, pb, pa), (a, b, pa, pb)] if pb > pa else [(a, b, pa, pb), (b, a, pb, pa)]
        for tgt_val, skip_val, p_idx, s_idx in candidates:
            if p_idx < 0 or p_idx < s_idx:
                continue
            p_nd = nodes[p_idx]
            if p_nd.kind == "conv2d" and p_nd.skip_val is None and tgt_val not in out_set and uses[tgt_val] == 1:
                old_out = p_nd.out_val
                p_nd.skip_val = skip_val
                p_nd.out_val = nd.out_val
                prod_of[nd.out_val] = p_idx
                del prod_of[old_out]
                nd.kind = "nop"
                nd.inputs = []
                uses = _recompute_uses()
                break

    # Remove nops and re-index prod_of.
    nodes = [nd for nd in nodes if nd.kind != "nop"]
    prod_of = {0: -1}
    for i, nd in enumerate(nodes):
        prod_of[nd.out_val] = i

    # Pass 2: Zero-copy Channel Concat & Slice/Chunk Aliasing.
    # val_loc[v] = (gid, off_in_group)
    val_loc: Dict[int, Tuple[int, int]] = {}
    groups: Dict[int, _SlotGroup] = {}
    next_gid = 1

    # Reserve group 0 for model input.
    groups[0] = _SlotGroup(0, in_h, in_w, _align16(in_c), birth=-1, death=-1, phys_buf=0)
    val_loc[0] = (0, 0)

    def _new_group(h: int, w: int, c_stride: int) -> int:
        nonlocal next_gid
        gid = next_gid
        next_gid += 1
        groups[gid] = _SlotGroup(gid, h, w, c_stride, birth=len(nodes), death=-1)
        return gid

    # Inspect every `cat` op and build shared SlotGroups where safe.
    slice_users_of: Dict[int, List[int]] = {}
    all_consumers: Dict[int, List[int]] = {v: [] for v in graph.val_shapes}
    for i, nd in enumerate(nodes):
        for iv in nd.inputs:
            all_consumers.setdefault(iv, []).append(i)
        if nd.skip_val is not None:
            all_consumers.setdefault(nd.skip_val, []).append(i)
        if nd.kind == "slice":
            slice_users_of.setdefault(nd.inputs[0], []).append(nd.out_val)

    def _is_direct_producer(v: int) -> bool:
        p = prod_of.get(v, -1)
        return p >= 0 and nodes[p].kind in ("conv2d", "maxpool2d", "upsample2d")

    for i, nd in enumerate(nodes):
        if nd.kind != "cat":
            continue
        c_tot, h, w = nd.shape
        c_stride = _align16(c_tot)
        # Try placing eligible chunks inside a single shared cat buffer.
        # Group consecutive slices covering a single unplaced direct producer (e.g. C2f cv1 chunk(2)).
        cat_gid = _new_group(h, w, c_stride)
        val_loc[nd.out_val] = (cat_gid, 0)

        off = 0
        idx_in = 0
        inputs = nd.inputs
        while idx_in < len(inputs):
            tv = inputs[idx_in]
            tc = graph.val_shapes[tv][0]
            # Check if tv and subsequent inputs are full contiguous slices of one unplaced producer.
            p_tv = prod_of.get(tv, -1)
            if p_tv >= 0 and nodes[p_tv].kind == "slice":
                src = nodes[p_tv].inputs[0]
                src_c = graph.val_shapes[src][0]
                if (src not in val_loc and _is_direct_producer(src)
                        and (off % 16) == 0 and (src_c % 16) == 0):
                    # Check how many consecutive inputs match slices of `src` starting at 0.
                    matched_slices = []
                    cur_src_off = 0
                    k = idx_in
                    while k < len(inputs):
                        sv = inputs[k]
                        sp = prod_of.get(sv, -1)
                        if sp < 0 or nodes[sp].kind != "slice":
                            break
                        snd = nodes[sp]
                        if snd.inputs[0] != src or snd.attrs["off"] != cur_src_off:
                            break
                        if (snd.attrs["off"] % 16) != 0 or (snd.attrs["len"] % 16) != 0:
                            break
                        matched_slices.append((sv, snd.attrs["off"], snd.attrs["len"]))
                        cur_src_off += snd.attrs["len"]
                        k += 1
                    # Verify all slice views of `src` are 16-aligned and cover `src` seamlessly.
                    if cur_src_off == src_c and k > idx_in:
                        # Only coalesce if `src` isn't consumed directly outside those slices.
                        src_cons = all_consumers.get(src, [])
                        slice_prods = {prod_of[sv] for sv, _, _ in matched_slices}
                        if all(c_idx in slice_prods for c_idx in src_cons) and src not in out_set:
                            val_loc[src] = (cat_gid, off)
                            for sv, s_off, _ in matched_slices:
                                val_loc[sv] = (cat_gid, off + s_off)
                            off += src_c
                            idx_in = k
                            continue

            # Direct single input placement into cat slot (16-aligned prevents cross-chunk overlap).
            if tv not in val_loc and _is_direct_producer(tv) and (off % 16) == 0 and (tc % 16) == 0:
                val_loc[tv] = (cat_gid, off)
            off += tc
            idx_in += 1

    # Assign remaining slice views (zero-copy if 16-aligned) and standalone values.
    for i, nd in enumerate(nodes):
        v = nd.out_val
        if v in val_loc:
            continue
        c, h, w = nd.shape
        if nd.kind == "slice":
            src = nd.inputs[0]
            src_gid, src_off = val_loc[src]
            src_stride = groups[src_gid].c_stride
            sl_off = nd.attrs["off"]
            if (sl_off % 16) == 0 and (c % 16 == 0 or src_off + sl_off + _align16(c) <= src_stride):
                val_loc[v] = (src_gid, src_off + sl_off)
                continue
        gid = _new_group(h, w, _align16(c))
        val_loc[v] = (gid, 0)

    # Pass 3: Compute liveness [birth, death] per SlotGroup & allocate reusable physical buffers.
    for i, nd in enumerate(nodes):
        out_gid, _ = val_loc[nd.out_val]
        if out_gid != 0:
            groups[out_gid].birth = min(groups[out_gid].birth, i)
            groups[out_gid].death = max(groups[out_gid].death, i)
        for iv in nd.inputs:
            igid, _ = val_loc[iv]
            if igid != 0:
                groups[igid].death = max(groups[igid].death, i)
        if nd.skip_val is not None:
            sgid, _ = val_loc[nd.skip_val]
            if sgid != 0:
                groups[sgid].death = max(groups[sgid].death, i)
    for ov in out_val_ids:
        ogid, _ = val_loc[ov]
        if ogid != 0:
            groups[ogid].death = len(nodes) + 1

    # Greedy pool reuse over active intervals (exact (h, w, c_stride) or dead >= size).
    pool_bufs: List[Tuple[int, int, int, int]] = []  # (phys_buf, half_elems, dead_at, c_stride)
    # Allocate inside VisionRunner in topological order as needed or pre-allocate here.
    runner = owl.VisionRunner(ctx, in_c, in_h, in_w, sum(c * h * w for t in out_tensors for c, h, w in [t._chw]))

    sorted_groups = sorted((g for gid, g in groups.items() if gid != 0 and g.death >= g.birth),
                           key=lambda g: (g.birth, -(g.h * g.w * g.c_stride)))
    for g in sorted_groups:
        need = g.h * g.w * g.c_stride
        best_idx = -1
        best_elems = 1 << 60
        for idx, (pb, p_elems, p_dead, _) in enumerate(pool_bufs):
            if p_dead < g.birth and p_elems >= need and p_elems < best_elems:
                best_idx = idx
                best_elems = p_elems
        if best_idx >= 0:
            pb, p_elems, _, p_cs = pool_bufs[best_idx]
            g.phys_buf = pb
            pool_bufs[best_idx] = (pb, p_elems, g.death, p_cs)
        else:
            pb = runner.alloc_buf(g.h, g.w, g.c_stride)
            g.phys_buf = pb
            pool_bufs.append((pb, need, g.death, g.c_stride))

    def _resolve(v: int) -> Tuple[int, int, int]:
        gid, off = val_loc[v]
        g = groups[gid]
        return g.phys_buf, off, g.c_stride

    # Lower IR nodes into VisionRunner ops.
    for nd in nodes:
        out_buf, out_off, out_stride = _resolve(nd.out_val)
        if nd.kind == "conv2d":
            in_buf, in_off, in_stride = _resolve(nd.inputs[0])
            if nd.skip_val is not None:
                sk_buf, sk_off, sk_stride = _resolve(nd.skip_val)
            else:
                sk_buf, sk_off, sk_stride = -1, 0, 0
            a = nd.attrs
            runner.add_conv2d(
                in_buf, in_off, in_stride, out_buf, out_off, out_stride,
                sk_buf, sk_off, sk_stride,
                a["h"], a["w_dim"], a["c_in"], a["c_out"], a["kh"], a["kw"],
                a["stride"], a["pad"], a["groups"], a["act"], a["w"], a["b"],
            )
        elif nd.kind == "maxpool2d":
            in_buf, in_off, in_stride = _resolve(nd.inputs[0])
            a = nd.attrs
            runner.add_maxpool2d(
                in_buf, in_off, in_stride, out_buf, out_off, out_stride,
                a["h"], a["w_dim"], a["c"], a["k"], a["stride"], a["pad"],
            )
        elif nd.kind == "upsample2d":
            in_buf, in_off, in_stride = _resolve(nd.inputs[0])
            a = nd.attrs
            runner.add_upsample2d(
                in_buf, in_off, in_stride, out_buf, out_off, out_stride,
                a["h"], a["w_dim"], a["c"], a["scale"],
            )
        elif nd.kind == "add":
            ab, ao, ast = _resolve(nd.inputs[0])
            bb, bo, bst = _resolve(nd.inputs[1])
            c, h, w = nd.shape
            runner.add_add(ab, ao, ast, bb, bo, bst, out_buf, out_off, out_stride, h, w, c)
        elif nd.kind == "slice":
            in_buf, in_off, in_stride = _resolve(nd.inputs[0])
            sl_off = nd.attrs["off"]
            c, h, w = nd.shape
            # If resolved to same location as src + sl_off, skip copy!
            if not (in_buf == out_buf and out_off == in_off + sl_off and out_stride == in_stride):
                runner.add_copy_slice(in_buf, in_off + sl_off, in_stride, out_buf, out_off,
                                      out_stride, h, w, c)
        elif nd.kind == "cat":
            _, h, w = nd.shape
            off = 0
            for iv in nd.inputs:
                ic = graph.val_shapes[iv][0]
                ibuf, ioff, istride = _resolve(iv)
                if not (ibuf == out_buf and ioff == out_off + off and istride == out_stride):
                    runner.add_copy_slice(ibuf, ioff, istride, out_buf, out_off + off,
                                          out_stride, h, w, ic)
                off += ic

    out_specs: List[Tuple[int, int, int]] = []
    dst_offset = 0
    for ov in out_val_ids:
        c, h, w = graph.val_shapes[ov]
        obuf, ooff, ostride = _resolve(ov)
        runner.add_output(obuf, ooff, ostride, h, w, c, dst_offset)
        out_specs.append((c, h, w))
        dst_offset += c * h * w

    return CompiledVisionModel(runner, (in_c, in_h, in_w), out_specs, reconstruct_fn)
