"""Verify OwlCompute vision ops (conv2d 1x1, 3x3, stride-2, depthwise, fused SiLU,
maxpool2d, upsample2d, concat_ch) and PyTorch YOLO-style acceleration against PyTorch CPU."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import owlcompute as owl
from owlcompute.yolo import accelerate_torch_model, compile_torch_model

owl.set_matmul_precision("fp32")
ctx = owl.Context()
torch.manual_seed(0)

class MiniConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class MiniYOLOBlock(nn.Module):
    """YOLOv8/v11-style stem + depthwise + SPPF + FPN upsample + concat."""
    def __init__(self):
        super().__init__()
        self.stem = MiniConv(3, 32, k=3, s=2, p=1)
        self.c1 = MiniConv(32, 64, k=3, s=2, p=1)
        self.dw = MiniConv(64, 64, k=3, s=1, p=1, g=64)
        self.pw = MiniConv(64, 64, k=1, s=1, p=0)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.head = nn.Conv2d(64 + 32, 16, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        s0 = self.stem(x)
        y = self.pw(self.dw(self.c1(s0)))
        y = self.pool(y)
        y = self.up(y)
        return self.head(torch.cat([y, s0], dim=1))

ref_model = MiniYOLOBlock().eval()
# Initialize BN stats to non-trivial values
for m in ref_model.modules():
    if isinstance(m, nn.BatchNorm2d):
        m.running_mean.normal_(0, 0.2)
        m.running_var.uniform_(0.5, 2.0)
        m.weight.data.uniform_(0.5, 1.5)
        m.bias.data.normal_(0, 0.1)

gpu_model = copy.deepcopy(ref_model)
n_acc = accelerate_torch_model(gpu_model, ctx)
print(f"Accelerated {n_acc} PyTorch modules on RX 5700")

x = torch.randn(1, 3, 64, 64)
with torch.no_grad():
    y_ref = ref_model(x).numpy()
    y_gpu = gpu_model(x).numpy()

rel_err = float(np.max(np.abs(y_gpu - y_ref)) / (np.max(np.abs(y_ref)) + 1e-12))
print(f"{'ok ' if rel_err < 1e-4 else 'FAIL'} MiniYOLOBlock (eager wrapper): rel_err={rel_err:.2e}")

compiled_model = compile_torch_model(ref_model, ctx, input_shape=(1, 3, 64, 64))
with torch.no_grad():
    y_comp = compiled_model(x).numpy()
comp_err = float(np.max(np.abs(y_comp - y_ref)) / (np.max(np.abs(y_ref)) + 1e-12))
print(f"{'ok ' if comp_err < 5e-3 else 'FAIL'} MiniYOLOBlock (compiled NHWC FP16): rel_err={comp_err:.2e}")

# Also test concat_ch directly
a = np.random.randn(16, 32, 32).astype(np.float32)
b = np.random.randn(24, 32, 32).astype(np.float32)
c_gpu = owl.concat_ch(ctx.tensor(a.shape, data=a), ctx.tensor(b.shape, data=b)).numpy()
c_ref = np.concatenate([a, b], axis=0)
c_err = float(np.max(np.abs(c_gpu - c_ref)))
print(f"{'ok ' if c_err == 0.0 else 'FAIL'} concat_ch: max_err={c_err:.2e}")

ok = rel_err < 1e-4 and comp_err < 5e-3 and c_err == 0.0
print("all ok" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
