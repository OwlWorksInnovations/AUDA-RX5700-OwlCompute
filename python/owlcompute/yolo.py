"""PyTorch-backend YOLOv8 / YOLOv11 GPU runner for OwlCompute (RX 5700 Vulkan).

Accelerates Ultralytics YOLO (or any PyTorch CNN using Conv2d + BatchNorm2d +
SiLU + MaxPool2d + Upsample) on the RX 5700 by folding Conv+BN into GPU weights
and executing Conv2d (via im2col + packed-fp16/reg128 GEMM or depthwise),
MaxPool2d, and Upsample on OwlCompute.

Usage:
    import owlcompute as owl
    from owlcompute.yolo import accelerate_torch_model

    ctx = owl.Context()
    owl.set_matmul_precision("fp16p")
    # With ultralytics:
    #   from ultralytics import YOLO
    #   y = YOLO("yolov8n.pt")
    #   accelerate_torch_model(y.model, ctx)
    #   results = y("image.jpg")
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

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
        # Supports batch >= 1 by running each NCHW slice on the GPU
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


def accelerate_torch_model(model: nn.Module, ctx: owl.Context) -> int:
    """Recursively replace Ultralytics Conv (Conv+BN+SiLU), standalone Conv2d,
    MaxPool2d, and nearest Upsample modules with OwlCompute RX 5700 GPU modules.
    Returns the number of accelerated modules."""
    model.eval()
    count = 0
    for name, child in list(model.named_children()):
        # Ultralytics Conv block: has .conv (Conv2d), optional .bn (BatchNorm2d), .act (SiLU/Identity)
        if (hasattr(child, "conv") and isinstance(child.conv, nn.Conv2d)
                and hasattr(child, "act") and child.conv.dilation == (1, 1)):
            c = child.conv
            if c.stride[0] == c.stride[1] and c.padding[0] == c.padding[1]:
                bn = child.bn if hasattr(child, "bn") and isinstance(child.bn, nn.BatchNorm2d) else None
                act_code = 1 if isinstance(child.act, nn.SiLU) else (
                    2 if isinstance(child.act, nn.Sigmoid) else 0)
                if act_code != 0 or isinstance(child.act, nn.Identity):
                    w_np, b_np = _fold_conv_bn(c, bn)
                    if c.groups == 1 or (c.groups == c.in_channels and c.out_channels == c.in_channels):
                        setattr(model, name, OwlConv2d(ctx, w_np, b_np, c.stride[0], c.padding[0],
                                                       c.groups, act_code))
                        count += 1
                        continue
        if isinstance(child, nn.Conv2d) and child.dilation == (1, 1):
            if (child.stride[0] == child.stride[1] and child.padding[0] == child.padding[1]
                    and (child.groups == 1 or (child.groups == child.in_channels
                                               and child.out_channels == child.in_channels))):
                w_np, b_np = _fold_conv_bn(child, None)
                setattr(model, name, OwlConv2d(ctx, w_np, b_np, child.stride[0], child.padding[0],
                                               child.groups, 0))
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
