"""OwlCompute Python bindings.

This is a thin ctypes binding over the C++ core.  Every tensor operation is
recorded into a Vulkan command buffer and submitted with ``Context.flush()``
(or implicitly by a host read via ``Tensor.numpy()``).
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

__version__ = "0.1.0"

_FLOAT32 = 0
_INT32 = 1
_FLOAT16 = 2
_INT8 = 3


def _find_library() -> Path:
    env = os.environ.get("OWLCOMPUTE_LIB")
    if env:
        p = Path(env)
        if p.exists():
            return p
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "owlcompute.dll",
        here.parent.parent.parent / "build" / "owlcompute.dll",
        here.parent.parent / "build" / "owlcompute.dll",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise RuntimeError(
        "owlcompute.dll not found. Build the project and set OWLCOMPUTE_LIB, "
        f"or place the DLL next to {here}."
    )


_lib = ctypes.CDLL(str(_find_library()))
_lib.owl_version.restype = ctypes.c_char_p
_lib.owl_last_error.restype = ctypes.c_char_p
_lib.owl_context_create.restype = ctypes.c_void_p
_lib.owl_context_destroy.argtypes = [ctypes.c_void_p]
_lib.owl_device_name.argtypes = [ctypes.c_void_p]
_lib.owl_device_name.restype = ctypes.c_char_p
_lib.owl_device_uuid.argtypes = [ctypes.c_void_p]
_lib.owl_device_uuid.restype = ctypes.c_char_p
_lib.owl_context_flush.argtypes = [ctypes.c_void_p]
_lib.owl_context_flush.restype = ctypes.c_int
_lib.owl_context_submit.argtypes = [ctypes.c_void_p]
_lib.owl_context_submit.restype = ctypes.c_int
if hasattr(_lib, "owl_context_trim"):
    _lib.owl_context_trim.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    _lib.owl_context_trim.restype = ctypes.c_int
_lib.owl_context_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
                                    ctypes.POINTER(ctypes.c_uint64)]
_lib.owl_context_reset_profile.argtypes = [ctypes.c_void_p]
_lib.owl_debug_dispatch.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32,
                                    ctypes.c_uint32, ctypes.c_uint32]
_lib.owl_last_gpu_ms.argtypes = [ctypes.c_void_p]
_lib.owl_last_gpu_ms.restype = ctypes.c_double

_lib.owl_tensor_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
_lib.owl_tensor_create.restype = ctypes.c_void_p
_lib.owl_tensor_from_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64),
                                      ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
_lib.owl_tensor_from_host.restype = ctypes.c_void_p
_lib.owl_tensor_zeros.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int]
_lib.owl_tensor_zeros.restype = ctypes.c_void_p
_lib.owl_tensor_destroy.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_ndim.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_ndim.restype = ctypes.c_int
_lib.owl_tensor_shape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
_lib.owl_tensor_shape.restype = ctypes.c_int
_lib.owl_tensor_numel.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_numel.restype = ctypes.c_int64
_lib.owl_tensor_dtype.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_dtype.restype = ctypes.c_int
_lib.owl_tensor_requires_grad.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_requires_grad.restype = ctypes.c_int
_lib.owl_tensor_upload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
_lib.owl_tensor_download.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
_lib.owl_tensor_zero_grad.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_backward.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_backward_seed.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_tensor_detach.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.owl_tensor_detach.restype = ctypes.c_void_p
_lib.owl_tensor_grad.argtypes = [ctypes.c_void_p]
_lib.owl_tensor_grad.restype = ctypes.c_void_p
_lib.owl_tensor_fill.argtypes = [ctypes.c_void_p, ctypes.c_float]

_lib.owl_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_lib.owl_matmul.restype = ctypes.c_void_p
_lib.owl_bias_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_bias_add.restype = ctypes.c_void_p
_lib.owl_bias_relu.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_bias_relu.restype = ctypes.c_void_p
_lib.owl_relu.argtypes = [ctypes.c_void_p]
_lib.owl_relu.restype = ctypes.c_void_p
_lib.owl_sum_rows.argtypes = [ctypes.c_void_p]
_lib.owl_sum_rows.restype = ctypes.c_void_p
_lib.owl_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_add.restype = ctypes.c_void_p
_lib.owl_mul.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_mul.restype = ctypes.c_void_p
_lib.owl_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
_lib.owl_scale.restype = ctypes.c_void_p
_lib.owl_bmm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
_lib.owl_bmm.restype = ctypes.c_void_p
_lib.owl_softmax.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.owl_softmax.restype = ctypes.c_void_p
_lib.owl_layer_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_float]
_lib.owl_layer_norm.restype = ctypes.c_void_p
_lib.owl_gelu.argtypes = [ctypes.c_void_p]
_lib.owl_gelu.restype = ctypes.c_void_p
_lib.owl_reshape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
_lib.owl_reshape.restype = ctypes.c_void_p
_lib.owl_cast.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.owl_cast.restype = ctypes.c_void_p
_lib.owl_matmul_q8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_matmul_q8.restype = ctypes.c_void_p
_V = ctypes.c_void_p
_I = ctypes.c_int
for _name, _args in {
    "owl_cross_entropy_masked": [_V, _V, _I],
    "owl_rms_norm": [_V, _V, ctypes.c_float],
    "owl_rope": [_V, _I, _I, _I, ctypes.c_float],
    "owl_silu_mul": [_V, _V],
    "owl_heads_split": [_V, _I, _I, _I, _I, _I],
    "owl_heads_merge": [_V, _I, _I, _I, _I],
    "owl_slice_rows": [_V, ctypes.c_int64, ctypes.c_int64],
    "owl_gather_rows": [_V, _V],
    "owl_lora_linear": [_V, _V, _V, _V, _V, ctypes.c_float, ctypes.c_int],
    "owl_embedding": [_V, _V],
    "owl_lora_add": [_V, _V, _V, ctypes.c_float],
}.items():
    getattr(_lib, _name).argtypes = _args
    getattr(_lib, _name).restype = _V
_lib.owl_tensor_set_requires_grad.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.owl_cross_entropy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_void_p)]
_lib.owl_cross_entropy.restype = ctypes.c_void_p
_lib.owl_sgd_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
_lib.owl_adam_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float,
                               ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
_lib.owl_sum_squares.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_float)]


_lib.owl_set_matmul_variant.argtypes = [ctypes.c_char_p]
_lib.owl_set_matmul_variant.restype = ctypes.c_int
_lib.owl_matmul_variant.restype = ctypes.c_char_p
_lib.owl_set_matmul_precision.argtypes = [ctypes.c_char_p]
_lib.owl_set_matmul_precision.restype = ctypes.c_int
_lib.owl_matmul_precision.restype = ctypes.c_char_p
_lib.owl_set_fp16_grad_scale.argtypes = [ctypes.c_float]
_lib.owl_set_fp16_grad_scale.restype = ctypes.c_int
_lib.owl_set_fp16_weight_cache.argtypes = [ctypes.c_int]
_lib.owl_set_fp16_weight_cache.restype = ctypes.c_int


def _error() -> str:
    raw = _lib.owl_last_error()
    return raw.decode("utf-8", "replace") if raw else "unknown OwlCompute error"


def _check_handle(ptr, what: str):
    if not ptr:
        raise RuntimeError(f"{what}: {_error()}")
    return ptr


def _check_rc(rc: int, what: str):
    if rc != 0:
        raise RuntimeError(f"{what}: {_error()}")


class Context:
    def __init__(self) -> None:
        self._ptr = _check_handle(_lib.owl_context_create(), "create Vulkan context")

    @property
    def device_name(self) -> str:
        return _lib.owl_device_name(self._ptr).decode()

    @property
    def device_uuid(self) -> str:
        return _lib.owl_device_uuid(self._ptr).decode()

    @property
    def last_gpu_ms(self) -> float:
        return float(_lib.owl_last_gpu_ms(self._ptr))

    def flush(self) -> None:
        _check_rc(_lib.owl_context_flush(self._ptr), "flush")

    def memory(self):
        """(allocated, pooled) device bytes: blocks held from the driver, and the
        part of them sitting in the free-buffer pool."""
        a, p = ctypes.c_uint64(), ctypes.c_uint64()
        _check_rc(_lib.owl_context_memory(self._ptr, ctypes.byref(a), ctypes.byref(p)), "memory")
        return a.value, p.value

    def trim(self, keep_bytes: int = 0) -> None:
        """Finish recorded work and give pooled buffers back to the driver, keeping at
        most ``keep_bytes``. Useful between inputs of different lengths, whose buffers
        never fit each other. Does nothing with a library built before this call existed."""
        if hasattr(_lib, "owl_context_trim"):
            _check_rc(_lib.owl_context_trim(self._ptr, int(keep_bytes)), "trim")

    def debug_dispatch(self, shader: str, tensors, push: bytes, groups) -> None:
        """Dispatch an embedded shader by name (benchmarks/experiments only):
        tensors bind to 0..n-1, push is the raw push-constant bytes."""
        tensors = list(tensors)
        arr = (ctypes.c_void_p * max(1, len(tensors)))(*[t._ptr for t in tensors])
        g = tuple(groups) + (1,) * (3 - len(groups))
        _check_rc(_lib.owl_debug_dispatch(self._ptr, shader.encode(), arr, len(tensors), push,
                                          len(push), *[int(x) for x in g]), "debug_dispatch")

    def reset_profile(self) -> None:
        """Clear the OWL_PROFILE per-kernel statistics gathered so far."""
        self.flush()
        _check_rc(_lib.owl_context_reset_profile(self._ptr), "reset_profile")

    def submit(self) -> None:
        """Start the recorded work on the GPU without waiting for it."""
        _check_rc(_lib.owl_context_submit(self._ptr), "submit")

    def tensor(self, shape: Sequence[int], dtype=None,
               requires_grad: bool = False, data: Optional[np.ndarray] = None) -> "Tensor":
        # When ``data`` is supplied and no dtype is given, infer it from the array
        # so that int8/int16 buffers round-trip instead of silently becoming f32.
        if dtype is None:
            dtype = np.asarray(data).dtype if data is not None else np.float32
        return Tensor(shape, dtype=dtype, requires_grad=requires_grad, data=data, ctx=self)

    def zeros(self, shape: Sequence[int], dtype=np.float32,
              requires_grad: bool = False) -> "Tensor":
        shp = (ctypes.c_int64 * len(shape))(*shape)
        ptr = _check_handle(
            _lib.owl_tensor_zeros(self._ptr, shp, len(shape), _dtype_code(dtype),
                                  int(requires_grad)),
            "zeros",
        )
        return Tensor._from_ptr(ptr, self, tuple(int(x) for x in shape), dtype, requires_grad)

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.owl_context_destroy(self._ptr)
            self._ptr = None


def _dtype_code(dtype) -> int:
    dt = np.dtype(dtype)
    if dt == np.float32:
        return _FLOAT32
    if dt == np.int32:
        return _INT32
    if dt == np.float16:
        return _FLOAT16
    if dt == np.int8:
        return _INT8
    raise TypeError(f"OwlCompute supports float32, float16, int32 and int8, not {dt}")


class Tensor:
    __slots__ = ("_ptr", "_ctx", "_shape", "_dtype", "_requires_grad")

    def __init__(self, shape, dtype=None, requires_grad=False, data=None, ctx=None):
        if ctx is None:
            raise ValueError("Tensor creation requires a Context")
        if dtype is None:
            dtype = np.asarray(data).dtype if data is not None else np.float32
        if data is not None:
            arr = np.asarray(data, dtype=dtype)
            if tuple(arr.shape) != tuple(shape):
                raise ValueError(f"data shape {arr.shape} does not match {tuple(shape)}")
            arr = np.ascontiguousarray(arr)
            shp = (ctypes.c_int64 * len(shape))(*shape)
            ptr = _check_handle(
                _lib.owl_tensor_from_host(ctx._ptr, shp, len(shape), _dtype_code(dtype),
                                          arr.ctypes.data_as(ctypes.c_void_p),
                                          int(requires_grad)),
                "tensor_from_host",
            )
        else:
            shp = (ctypes.c_int64 * len(shape))(*shape)
            ptr = _check_handle(
                _lib.owl_tensor_create(ctx._ptr, shp, len(shape), _dtype_code(dtype),
                                       int(requires_grad)),
                "tensor_create",
            )
        self._ptr = ptr
        self._ctx = ctx
        self._shape = tuple(int(x) for x in shape)
        self._dtype = np.dtype(dtype)
        self._requires_grad = bool(requires_grad)

    @classmethod
    def _from_ptr(cls, ptr, ctx, shape, dtype, requires_grad):
        self = cls.__new__(cls)
        self._ptr = ptr
        self._ctx = ctx
        self._shape = tuple(int(x) for x in shape)
        self._dtype = np.dtype(dtype)
        self._requires_grad = bool(requires_grad)
        return self

    @classmethod
    def from_numpy(cls, array, requires_grad=False, ctx: Optional[Context] = None):
        arr = np.ascontiguousarray(array)
        if ctx is None:
            raise ValueError("from_numpy requires a Context; use ctx.tensor(..., data=arr)")
        return cls(arr.shape, dtype=arr.dtype, requires_grad=requires_grad, data=arr, ctx=ctx)

    @property
    def shape(self):
        return self._shape

    @property
    def numel(self) -> int:
        n = 1
        for d in self._shape:
            n *= d
        return n

    @property
    def dtype(self):
        return self._dtype

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    def numpy(self) -> np.ndarray:
        arr = np.empty(self._shape, dtype=self._dtype)
        if arr.size:
            _check_rc(
                _lib.owl_tensor_download(self._ptr,
                                         arr.ctypes.data_as(ctypes.c_void_p),
                                         arr.nbytes),
                "download",
            )
        return arr

    def item(self) -> float:
        return float(self.numpy().reshape(-1)[0])

    def upload(self, array) -> None:
        arr = np.ascontiguousarray(array, dtype=self._dtype)
        if arr.shape != self._shape:
            raise ValueError("upload shape mismatch")
        _check_rc(_lib.owl_tensor_upload(self._ptr,
                                         arr.ctypes.data_as(ctypes.c_void_p),
                                         arr.nbytes), "upload")

    def fill(self, value: float) -> None:
        _check_rc(_lib.owl_tensor_fill(self._ptr, float(value)), "fill")

    def zero_grad(self) -> None:
        _check_rc(_lib.owl_tensor_zero_grad(self._ptr), "zero_grad")

    def backward(self, grad: Optional["Tensor"] = None) -> None:
        """Backpropagate; grad is the upstream gradient (default: ones)."""
        if grad is None:
            _check_rc(_lib.owl_tensor_backward(self._ptr), "backward")
        else:
            _check_rc(_lib.owl_tensor_backward_seed(self._ptr, grad._ptr), "backward")

    def detach(self, requires_grad: bool = False) -> "Tensor":
        """Same storage, no autograd history; optionally a new grad-requiring leaf."""
        ptr = _check_handle(_lib.owl_tensor_detach(self._ptr, int(requires_grad)), "detach")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, self._dtype, requires_grad)

    @property
    def grad(self) -> Optional["Tensor"]:
        ptr = _lib.owl_tensor_grad(self._ptr)
        if not ptr:
            return None
        return Tensor._from_ptr(ptr, self._ctx, self._shape, self._dtype, False)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        ptr = _check_handle(_lib.owl_matmul(self._ptr, other._ptr, 0, 0), "matmul")
        m, k = self._shape
        k2, n = other._shape
        return Tensor._from_ptr(ptr, self._ctx, (m, n), np.float32,
                                self._requires_grad or other._requires_grad)

    def bias_add(self, bias: "Tensor") -> "Tensor":
        ptr = _check_handle(_lib.owl_bias_add(self._ptr, bias._ptr), "bias_add")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32,
                                self._requires_grad or bias._requires_grad)

    def relu(self) -> "Tensor":
        ptr = _check_handle(_lib.owl_relu(self._ptr), "relu")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32, self._requires_grad)

    def bias_relu(self, bias: "Tensor") -> "Tensor":
        ptr = _check_handle(_lib.owl_bias_relu(self._ptr, bias._ptr), "bias_relu")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32,
                                self._requires_grad or bias._requires_grad)

    def __add__(self, other: "Tensor") -> "Tensor":
        ptr = _check_handle(_lib.owl_add(self._ptr, other._ptr), "add")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32,
                                self._requires_grad or other._requires_grad)

    def mul(self, other: "Tensor") -> "Tensor":
        ptr = _check_handle(_lib.owl_mul(self._ptr, other._ptr), "mul")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32,
                                self._requires_grad or other._requires_grad)

    def scale(self, factor: float) -> "Tensor":
        ptr = _check_handle(_lib.owl_scale(self._ptr, float(factor)), "scale")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32, self._requires_grad)

    def gelu(self) -> "Tensor":
        ptr = _check_handle(_lib.owl_gelu(self._ptr), "gelu")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32, self._requires_grad)

    def softmax(self, causal: bool = False, seq: int = 0, scale: float = 1.0) -> "Tensor":
        ptr = _check_handle(
            _lib.owl_softmax(self._ptr, int(causal), int(seq), float(scale)), "softmax"
        )
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32, self._requires_grad)

    def layer_norm(self, gamma: "Tensor", beta: "Tensor", eps: float = 1e-5) -> "Tensor":
        ptr = _check_handle(
            _lib.owl_layer_norm(self._ptr, gamma._ptr, beta._ptr, float(eps)), "layer_norm"
        )
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.float32,
                                self._requires_grad or gamma._requires_grad or beta._requires_grad)

    def reshape(self, shape: Sequence[int]) -> "Tensor":
        shp = (ctypes.c_int64 * len(shape))(*shape)
        ptr = _check_handle(_lib.owl_reshape(self._ptr, shp, len(shape)), "reshape")
        return Tensor._from_ptr(ptr, self._ctx, tuple(int(x) for x in shape), self._dtype,
                                self._requires_grad)

    def cast(self, dtype) -> "Tensor":
        ptr = _check_handle(_lib.owl_cast(self._ptr, _dtype_code(dtype)), "cast")
        return Tensor._from_ptr(ptr, self._ctx, self._shape, np.dtype(dtype), False)

    def set_requires_grad(self, value: bool) -> None:
        _check_rc(_lib.owl_tensor_set_requires_grad(self._ptr, int(value)),
                  "set_requires_grad")
        self._requires_grad = bool(value)

    def __repr__(self) -> str:
        return f"owl.Tensor(shape={self._shape}, dtype={self._dtype}, requires_grad={self._requires_grad})"

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.owl_tensor_destroy(self._ptr)
            self._ptr = None


def set_matmul_variant(name: str) -> None:
    """Select the FP32 matmul kernel: "auto", "tiled16", "reg32", "reg64", "reg128"."""
    _check_rc(_lib.owl_set_matmul_variant(name.encode()), "set_matmul_variant")


def matmul_variant() -> str:
    return _lib.owl_matmul_variant().decode()


def set_matmul_precision(name: str) -> None:
    """Select matmul precision: "fp32" (default), "fp16", "fp16p", "fp16p128".

    "fp16p" is the fast mixed-precision mode on the RX 5700: large matmuls
    (M,N >= 256, K >= 64) run with FP16 operands and packed FP16 math, partial
    sums of at most 16 products folded into FP32. Tensors, gradients and the
    optimizer stay FP32 and autograd is unchanged. Process-wide setting.
    """
    _check_rc(_lib.owl_set_matmul_precision(name.encode()), "set_matmul_precision")


def matmul_precision() -> str:
    return _lib.owl_matmul_precision().decode()


def set_fp16_grad_scale(scale: float) -> None:
    """Loss scale applied to gradients before their FP16 cast (default 256)."""
    _check_rc(_lib.owl_set_fp16_grad_scale(float(scale)), "set_fp16_grad_scale")


def set_fp16_weight_cache(enabled: bool) -> None:
    """Keep FP16 copies of weights between matmuls (default on).

    A copy is rebuilt only after the tensor is written in place (optimizer
    step, fill/zero, upload), so frozen weights are cast once.
    """
    _check_rc(_lib.owl_set_fp16_weight_cache(int(bool(enabled))), "set_fp16_weight_cache")


@contextlib.contextmanager
def matmul_precision_scope(name: str):
    """Temporarily switch matmul precision: ``with matmul_precision_scope("fp16p"): ...``."""
    previous = matmul_precision()
    set_matmul_precision(name)
    try:
        yield
    finally:
        set_matmul_precision(previous)


def matmul(a: Tensor, b: Tensor, trans_a: bool = False, trans_b: bool = False) -> Tensor:
    ptr = _check_handle(
        _lib.owl_matmul(a._ptr, b._ptr, int(trans_a), int(trans_b)), "matmul"
    )
    M = a.shape[1] if trans_a else a.shape[0]
    K = a.shape[0] if trans_a else a.shape[1]
    N = b.shape[0] if trans_b else b.shape[1]
    K2 = b.shape[1] if trans_b else b.shape[0]
    if K != K2:
        raise ValueError(f"matmul inner dimensions do not match: {K} vs {K2}")
    return Tensor._from_ptr(ptr, a._ctx, (M, N), np.float32,
                            a._requires_grad or b._requires_grad)


def bmm(a: Tensor, b: Tensor, trans_b: bool = False) -> Tensor:
    ptr = _check_handle(_lib.owl_bmm(a._ptr, b._ptr, int(trans_b)), "bmm")
    batch = a.shape[0]
    M = a.shape[1]
    K = a.shape[2]
    N = b.shape[1] if trans_b else b.shape[2]
    return Tensor._from_ptr(ptr, a._ctx, (batch, M, N), np.float32,
                            a._requires_grad or b._requires_grad)


def mul(a: Tensor, b: Tensor) -> Tensor:
    return a.mul(b)


def scale(x: Tensor, factor: float) -> Tensor:
    return x.scale(factor)


def softmax(x: Tensor, causal: bool = False, seq: int = 0, scale: float = 1.0) -> Tensor:
    return x.softmax(causal=causal, seq=seq, scale=scale)


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    return x.layer_norm(gamma, beta, eps)


def gelu(x: Tensor) -> Tensor:
    return x.gelu()


def reshape(x: Tensor, shape: Sequence[int]) -> Tensor:
    return x.reshape(shape)


def cast(x: Tensor, dtype) -> Tensor:
    return x.cast(dtype)


def matmul_q8(a: Tensor, wq: Tensor, scales: Tensor) -> Tensor:
    ptr = _check_handle(_lib.owl_matmul_q8(a._ptr, wq._ptr, scales._ptr), "matmul_q8")
    return Tensor._from_ptr(ptr, a._ctx, (a.shape[0], wq.shape[0]), np.float32, False)


def bias_add(x: Tensor, bias: Tensor) -> Tensor:
    return x.bias_add(bias)


def bias_relu(x: Tensor, bias: Tensor) -> Tensor:
    return x.bias_relu(bias)


def relu(x: Tensor) -> Tensor:
    return x.relu()


def add(a: Tensor, b: Tensor) -> Tensor:
    return a + b


def sum_rows(x: Tensor) -> Tensor:
    ptr = _check_handle(_lib.owl_sum_rows(x._ptr), "sum_rows")
    return Tensor._from_ptr(ptr, x._ctx, (x.shape[1],), np.float32, False)


def cross_entropy(logits: Tensor, labels: Tensor):
    dlogits = ctypes.c_void_p()
    ptr = _check_handle(_lib.owl_cross_entropy(logits._ptr, labels._ptr,
                                               ctypes.byref(dlogits)), "cross_entropy")
    loss = Tensor._from_ptr(ptr, logits._ctx, (logits.shape[0],), np.float32,
                            logits._requires_grad)
    return loss


def sgd_step(param: Tensor, grad: Tensor, lr: float, weight_decay: float = 0.0) -> None:
    _check_rc(_lib.owl_sgd_step(param._ptr, grad._ptr, float(lr), float(weight_decay)),
              "sgd_step")


def adam_step(param: Tensor, grad: Tensor, m: Tensor, v: Tensor, step: int, lr: float,
              beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
              weight_decay: float = 0.0, gscale: float = 1.0) -> None:
    """Adam update with the gradient multiplied by gscale first (clip coefficient)."""
    _check_rc(
        _lib.owl_adam_step(param._ptr, grad._ptr, m._ptr, v._ptr, int(step), float(lr),
                           float(beta1), float(beta2), float(eps), float(weight_decay),
                           float(gscale)),
        "adam_step",
    )


def sum_squares(tensors) -> float:
    """Sum of squares of every element of the float32 tensors (one GPU sync)."""
    tensors = list(tensors)
    arr = (ctypes.c_void_p * len(tensors))(*[t._ptr for t in tensors])
    out = ctypes.c_float()
    _check_rc(_lib.owl_sum_squares(arr, len(tensors), ctypes.byref(out)), "sum_squares")
    return float(out.value)


__all__ = [
    "Context",
    "Tensor",
    "matmul",
    "matmul_q8",
    "bmm",
    "bias_add",
    "bias_relu",
    "relu",
    "gelu",
    "softmax",
    "layer_norm",
    "reshape",
    "cast",
    "add",
    "mul",
    "scale",
    "sum_rows",
    "cross_entropy",
    "sgd_step",
    "adam_step",
    "sum_squares",
]


# ---- Llama/Qwen-style blocks ----------------------------------------------

def cross_entropy_masked(logits: Tensor, labels: Tensor, valid_count: int) -> Tensor:
    """Mean cross entropy over rows whose label is >= 0 (label -1 = ignored)."""
    ptr = _check_handle(_lib.owl_cross_entropy_masked(logits._ptr, labels._ptr,
                                                      int(valid_count)), "cross_entropy_masked")
    return Tensor._from_ptr(ptr, logits._ctx, (logits.shape[0],), np.float32,
                            logits._requires_grad)


def rms_norm(x: Tensor, gamma: Tensor, eps: float = 1e-6) -> Tensor:
    ptr = _check_handle(_lib.owl_rms_norm(x._ptr, gamma._ptr, float(eps)), "rms_norm")
    return Tensor._from_ptr(ptr, x._ctx, x.shape, np.float32, x._requires_grad)


def rope(x: Tensor, heads: int, head_dim: int, seq: int, theta: float) -> Tensor:
    ptr = _check_handle(_lib.owl_rope(x._ptr, heads, head_dim, seq, float(theta)), "rope")
    return Tensor._from_ptr(ptr, x._ctx, x.shape, np.float32, x._requires_grad)


def silu_mul(g: Tensor, u: Tensor) -> Tensor:
    ptr = _check_handle(_lib.owl_silu_mul(g._ptr, u._ptr), "silu_mul")
    return Tensor._from_ptr(ptr, g._ctx, g.shape, np.float32,
                            g._requires_grad or u._requires_grad)


def heads_split(x: Tensor, batch: int, seq: int, heads: int, head_dim: int,
                rep: int = 1) -> Tensor:
    ptr = _check_handle(_lib.owl_heads_split(x._ptr, batch, seq, heads, head_dim, rep),
                        "heads_split")
    return Tensor._from_ptr(ptr, x._ctx, (batch * heads * rep, seq, head_dim), np.float32,
                            x._requires_grad)


def lora_linear(x: Tensor, w16: Tensor, bias, a: Tensor, b: Tensor, scale: float,
                skip_output: bool = False) -> Tensor:
    """x W^T + bias + scale * (x A^T) B^T as one fused GEMM (W frozen fp16).

    skip_output builds only the backward graph (the returned values are
    undefined): for a recomputed layer whose output is never read."""
    ptr = _check_handle(_lib.owl_lora_linear(x._ptr, w16._ptr, bias._ptr if bias is not None else None,
                                             a._ptr, b._ptr, float(scale), int(bool(skip_output))),
                        "lora_linear")
    return Tensor._from_ptr(ptr, x._ctx, (x.shape[0], w16.shape[0]), np.float32,
                            x._requires_grad or a._requires_grad or b._requires_grad)


def gather_rows(x: Tensor, idx: Tensor) -> Tensor:
    """Rows idx (int32, unique) of a 2-D tensor (gradient scatters back)."""
    ptr = _check_handle(_lib.owl_gather_rows(x._ptr, idx._ptr), "gather_rows")
    return Tensor._from_ptr(ptr, x._ctx, (idx.shape[0], x.shape[1]), np.float32,
                            x._requires_grad)


_lib.owl_qlayer_create.argtypes = [_I, _I, _I, _I, ctypes.c_float, ctypes.c_float,
                                   ctypes.c_float, ctypes.POINTER(ctypes.c_void_p)]
_lib.owl_qlayer_create.restype = _V
_lib.owl_qlayer_destroy.argtypes = [_V]
_lib.owl_qlayer_destroy.restype = None
_lib.owl_qlayer_forward.argtypes = [_V, _V, _V, ctypes.POINTER(ctypes.c_int), _I]
_lib.owl_qlayer_forward.restype = _V
_lib.owl_qlayer_forward_kv.argtypes = [_V, _V, _V, _V, _I]
_lib.owl_qlayer_forward_kv.restype = _V
_lib.owl_qlayer_backward.argtypes = [_V, _V, _V, _V, ctypes.POINTER(ctypes.c_int), _I,
                                     ctypes.POINTER(ctypes.c_void_p)]
_lib.owl_qlayer_backward.restype = _I
_lib.owl_qlayer_drop.argtypes = [_V]
_lib.owl_qlayer_drop.restype = _I


class RowLayout:
    """Row layout of a packed batch for QwenLayer: M token rows in any order,
    where query row q attends key row k iff k <= q < kend[k] (a prefix tree
    of sequences in depth-first order, or plain concatenated sequences), and
    pos gives each row's RoPE position. Builds the 64-row block lists the
    attention kernels walk and uploads everything as one int32 tensor."""

    def __init__(self, ctx: "Context", pos, kend):
        pos = np.ascontiguousarray(pos, np.int32)
        kend = np.ascontiguousarray(kend, np.int32)
        M = len(pos)
        if M == 0 or len(kend) != M or np.any(kend <= np.arange(M)) or np.any(kend > M):
            raise ValueError("RowLayout: need kend[k] in (k, M] for every row")
        nb = (M + 63) // 64
        # The rows that see key block kb form one range [64 kb, max kend):
        # query blocks kb .. qend[kb] (each key's range starts at the key).
        qend = (np.maximum.reduceat(kend, np.arange(0, M, 64)) - 1) // 64
        klist = np.concatenate([np.arange(kb, qend[kb] + 1) for kb in range(nb)])
        kptr = np.concatenate([[0], np.cumsum(qend - np.arange(nb) + 1)])
        qlists = [[] for _ in range(nb)]
        for kb in range(nb):
            for qb in range(kb, int(qend[kb]) + 1):
                qlists[qb].append(kb)
        qlist = np.concatenate([np.asarray(q, np.int64) for q in qlists])
        qptr = np.concatenate([[0], np.cumsum([len(q) for q in qlists])])
        parts = [pos, kend, qptr, qlist, kptr, klist]
        offs = np.cumsum([0] + [len(x) for x in parts])
        data = np.concatenate([np.asarray(x, np.int32) for x in parts])
        self.M = M
        self.blocks = int(len(klist))  # 64x64 block pairs the attention visits
        self.tensor = ctx.tensor(data.shape, dtype=np.int32, data=data)
        self.offsets = (ctypes.c_int * 7)(M, *[int(o) for o in offs[:6]])

    @classmethod
    def causal(cls, ctx: "Context", lengths: Sequence[int]) -> "RowLayout":
        """Sequences of the given lengths, concatenated (no sharing)."""
        pos, kend, start = [], [], 0
        for n in lengths:
            pos.append(np.arange(n))
            kend.append(np.full(n, start + n))
            start += n
        return cls(ctx, np.concatenate(pos), np.concatenate(kend))


class QwenLayer:
    """Fused Qwen2 decoder layer with LoRA on every projection (C++ forward and
    backward, no autograd graph). tensors, in order: ln1, ln2, w_qkv, b_qkv,
    w_o, w_gu, w_d, a_qkv, b_qkv_lora, a_o, b_o, a_gu, b_gu, a_d, b_d (layout
    in owl/qwen_layer.hpp)."""

    def __init__(self, hidden: int, ffn: int, heads: int, kv_heads: int, eps: float,
                 theta: float, lora_scale: float, tensors: Sequence[Tensor]):
        if len(tensors) != 15:
            raise ValueError("QwenLayer needs 15 tensors")
        self._ptr = None
        arr = (ctypes.c_void_p * 15)(*[t._ptr for t in tensors])
        self._ptr = _check_handle(
            _lib.owl_qlayer_create(int(hidden), int(ffn), int(heads), int(kv_heads), float(eps),
                                   float(theta), float(lora_scale), arr), "qlayer_create")
        self._ctx = tensors[0]._ctx  # keeps the context wrapper alive

    def forward(self, h: Tensor, layout: RowLayout, store: int = 0) -> Tensor:
        """Layer output for h [M, hidden] (rows as in layout). store is what
        backward() gets to reuse instead of recomputing: 0 nothing, 1 the
        low-rank products, 2 also the gate/up activations (fp16, skips that
        GEMM), 3 every activation (no recompute). True means 2."""
        level = 2 if store is True else int(store)
        ptr = _check_handle(_lib.owl_qlayer_forward(self._ptr, h._ptr, layout.tensor._ptr,
                                                    layout.offsets, level),
                            "qlayer_forward")
        return Tensor._from_ptr(ptr, h._ctx, h.shape, np.float32, False)

    def forward_kv(self, h: Tensor, k_cache: Tensor, v_cache: Tensor, pos0: int) -> Tensor:
        """KV-cached forward for h [T, hidden] writing caches at row pos0."""
        ptr = _check_handle(_lib.owl_qlayer_forward_kv(
            self._ptr, h._ptr, k_cache._ptr, v_cache._ptr, int(pos0)), "qlayer_forward_kv")
        return Tensor._from_ptr(ptr, h._ctx, h.shape, np.float32, False)

    def backward(self, h: Tensor, dh: Tensor, layout: RowLayout,
                 need_dx: bool = True) -> Optional[Tensor]:
        """Accumulate the LoRA gradients for output gradient dh; return d(h)."""
        out = ctypes.c_void_p()
        _check_rc(_lib.owl_qlayer_backward(self._ptr, h._ptr, dh._ptr, layout.tensor._ptr,
                                           layout.offsets, int(bool(need_dx)), ctypes.byref(out)),
                  "qlayer_backward")
        if not need_dx:
            return None
        return Tensor._from_ptr(out.value, h._ctx, h.shape, np.float32, False)

    def drop(self) -> None:
        """Release stored activations (a forward whose backward never runs)."""
        if self._ptr:
            _lib.owl_qlayer_drop(self._ptr)

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.owl_qlayer_destroy(self._ptr)
            self._ptr = None


def slice_rows(x: Tensor, start: int, count: int) -> Tensor:
    """Rows [start, start + count) of a 2-D tensor (gradient scatters back)."""
    ptr = _check_handle(_lib.owl_slice_rows(x._ptr, int(start), int(count)), "slice_rows")
    return Tensor._from_ptr(ptr, x._ctx, (int(count), x.shape[1]), np.float32,
                            x._requires_grad)


def heads_merge(x: Tensor, batch: int, seq: int, heads: int, head_dim: int) -> Tensor:
    ptr = _check_handle(_lib.owl_heads_merge(x._ptr, batch, seq, heads, head_dim),
                        "heads_merge")
    return Tensor._from_ptr(ptr, x._ctx, (batch * seq, heads * head_dim), np.float32,
                            x._requires_grad)


def embedding(table: Tensor, ids: Tensor) -> Tensor:
    ptr = _check_handle(_lib.owl_embedding(table._ptr, ids._ptr), "embedding")
    return Tensor._from_ptr(ptr, table._ctx, (ids.numel, table.shape[1]), np.float32, False)


def lora_add(y: Tensor, ax: Tensor, b: Tensor, scale: float) -> Tensor:
    """y + scale * ax @ b^T (fused LoRA update)."""
    ptr = _check_handle(_lib.owl_lora_add(y._ptr, ax._ptr, b._ptr, float(scale)), "lora_add")
    return Tensor._from_ptr(ptr, y._ctx, y.shape, np.float32,
                            y._requires_grad or ax._requires_grad or b._requires_grad)


_lib.owl_matmul_gguf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                 ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
_lib.owl_matmul_gguf.restype = ctypes.c_void_p
_lib.owl_rope_pos.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_float, ctypes.c_int, ctypes.c_int]
_lib.owl_conv1d_silu.argtypes = [ctypes.c_void_p] * 3
_lib.owl_conv1d_silu.restype = ctypes.c_void_p
_lib.owl_deltanet.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int]
_lib.owl_deltanet.restype = ctypes.c_void_p
_lib.owl_qgate_split.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_void_p)]
_lib.owl_qgate_split.restype = ctypes.c_void_p
_lib.owl_gated_rmsnorm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_float]
_lib.owl_gated_rmsnorm.restype = ctypes.c_int
_lib.owl_sigmoid_mul.argtypes = [ctypes.c_void_p] * 2
_lib.owl_sigmoid_mul.restype = ctypes.c_int
_lib.owl_rope_pos.restype = ctypes.c_int
_lib.owl_kv_cache_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_int]
_lib.owl_kv_cache_write.restype = ctypes.c_int
_lib.owl_attn_kv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.owl_attn_kv.restype = ctypes.c_void_p


def matmul_gguf(a: Tensor, w: Tensor, N: int, K: int, ggml_type: int,
                bias: Optional[Tensor] = None) -> Tensor:
    """a [M, K] (fp32) @ dequant(w [N, K])^T + optional bias for GGML 0/1/8/12/14."""
    ptr = _check_handle(_lib.owl_matmul_gguf(a._ptr, w._ptr, int(N), int(K), int(ggml_type),
                                             bias._ptr if bias is not None else None),
                        "matmul_gguf")
    return Tensor._from_ptr(ptr, a._ctx, (a.shape[0], int(N)), np.float32, False)


def rope_pos_(x: Tensor, heads: int, head_dim: int, pos0: int, theta: float, mode: int = 0,
              rot_dim: int = 0) -> None:
    """In-place rotary embedding at explicit starting position pos0 (mode 0=NeoX, 1=interleaved).

    rot_dim > 0 rotates only the first rot_dim dims of each head (partial rotary)."""
    _check_rc(_lib.owl_rope_pos(x._ptr, int(heads), int(head_dim), int(pos0), float(theta),
                                int(mode), int(rot_dim)), "rope_pos")


def conv1d_silu_(x: Tensor, w: Tensor, state: Tensor) -> Tensor:
    """Causal depthwise conv (kernel 4) + SiLU over x [T, C]; state [3, C] is updated in place."""
    ptr = _check_handle(_lib.owl_conv1d_silu(x._ptr, w._ptr, state._ptr), "conv1d_silu")
    return Tensor._from_ptr(ptr, x._ctx, x.shape, np.float32, False)


def deltanet_(qkv: Tensor, alpha: Tensor, beta: Tensor, a_param: Tensor, dt_bias: Tensor,
              state: Tensor, nk: int, nv: int) -> Tensor:
    """Gated delta-rule recurrence (head dim 128); state [nv, 128, 128] updated in place."""
    ptr = _check_handle(_lib.owl_deltanet(qkv._ptr, alpha._ptr, beta._ptr, a_param._ptr,
                                          dt_bias._ptr, state._ptr, int(nk), int(nv)), "deltanet")
    return Tensor._from_ptr(ptr, qkv._ctx, (qkv.shape[0], int(nv) * 128), np.float32, False)


def gated_rmsnorm_(x: Tensor, z: Tensor, w: Tensor, eps: float) -> None:
    """In place: x = rmsnorm(x per 128-wide head) * w * silu(z)."""
    _check_rc(_lib.owl_gated_rmsnorm(x._ptr, z._ptr, w._ptr, float(eps)), "gated_rmsnorm")


def qgate_split(qg: Tensor, heads: int, head_dim: int) -> Tuple[Tensor, Tensor]:
    """Split [T, heads, 2*head_dim] (query | gate per head) into q, gate [T, heads*head_dim]."""
    g = ctypes.c_void_p()
    ptr = _check_handle(_lib.owl_qgate_split(qg._ptr, int(heads), int(head_dim), ctypes.byref(g)),
                        "qgate_split")
    shape = (qg.shape[0], int(heads) * int(head_dim))
    return (Tensor._from_ptr(ptr, qg._ctx, shape, np.float32, False),
            Tensor._from_ptr(g.value, qg._ctx, shape, np.float32, False))


def sigmoid_mul_(x: Tensor, g: Tensor) -> None:
    """In place: x *= sigmoid(g)."""
    _check_rc(_lib.owl_sigmoid_mul(x._ptr, g._ptr), "sigmoid_mul")


def kv_cache_write_(k: Tensor, v: Tensor, k_cache: Tensor, v_cache: Tensor, pos0: int) -> None:
    """Write fp32 K, V [T, kv_cols] into fp16 KV cache [max_seq, kv_cols] at row pos0."""
    _check_rc(_lib.owl_kv_cache_write(k._ptr, v._ptr, k_cache._ptr, v_cache._ptr, int(pos0)),
              "kv_cache_write")


def attn_kv(q: Tensor, k_cache: Tensor, v_cache: Tensor, heads: int, kv_heads: int,
            head_dim: int, pos0: int, scale: float) -> Tensor:
    """Causal GQA attention over fp16 KV cache [0..pos0+t] -> fp32 [T, heads*head_dim]."""
    ptr = _check_handle(_lib.owl_attn_kv(q._ptr, k_cache._ptr, v_cache._ptr, int(heads),
                                         int(kv_heads), int(head_dim), int(pos0), float(scale)),
                        "attn_kv")
    return Tensor._from_ptr(ptr, q._ctx, (q.shape[0], int(heads) * int(head_dim)), np.float32, False)


_lib.owl_conv2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.owl_conv2d.restype = ctypes.c_void_p
_lib.owl_maxpool2d.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.owl_maxpool2d.restype = ctypes.c_void_p
_lib.owl_upsample2d.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.owl_upsample2d.restype = ctypes.c_void_p
_lib.owl_concat_ch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_concat_ch.restype = ctypes.c_void_p


def conv2d(x: Tensor, w: Tensor, bias: Optional[Tensor] = None, stride: int = 1, pad: int = 0,
           groups: int = 1, act: int = 0) -> Tensor:
    """NCHW Conv2D (batch=1): x [C_in,H,W], w [C_out,C_in/g,KH,KW], act: 0=none, 1=SiLU, 2=Sigmoid."""
    C_out, _, KH, KW = w.shape
    _, H, W = x.shape
    ho = (H + 2 * pad - KH) // stride + 1
    wo = (W + 2 * pad - KW) // stride + 1
    ptr = _check_handle(_lib.owl_conv2d(x._ptr, w._ptr, bias._ptr if bias is not None else None,
                                        int(stride), int(pad), int(groups), int(act)), "conv2d")
    return Tensor._from_ptr(ptr, x._ctx, (C_out, ho, wo), np.float32, False)


def maxpool2d(x: Tensor, k: int, stride: int, pad: int = 0) -> Tensor:
    """NCHW MaxPool2D (batch=1): x [C,H,W] -> [C,H_out,W_out]."""
    C, H, W = x.shape
    ho = (H + 2 * pad - k) // stride + 1
    wo = (W + 2 * pad - k) // stride + 1
    ptr = _check_handle(_lib.owl_maxpool2d(x._ptr, int(k), int(stride), int(pad)), "maxpool2d")
    return Tensor._from_ptr(ptr, x._ctx, (C, ho, wo), np.float32, False)


def upsample2d(x: Tensor, scale: int = 2) -> Tensor:
    """NCHW nearest-neighbor 2D upsample (batch=1): x [C,H,W] -> [C,H*s,W*s]."""
    C, H, W = x.shape
    ptr = _check_handle(_lib.owl_upsample2d(x._ptr, int(scale)), "upsample2d")
    return Tensor._from_ptr(ptr, x._ctx, (C, H * scale, W * scale), np.float32, False)


def concat_ch(a: Tensor, b: Tensor) -> Tensor:
    """Concatenate two NCHW tensors along channel dim: [C1,H,W] + [C2,H,W] -> [C1+C2,H,W]."""
    ptr = _check_handle(_lib.owl_concat_ch(a._ptr, b._ptr), "concat_ch")
    return Tensor._from_ptr(ptr, a._ctx, (a.shape[0] + b.shape[0], a.shape[1], a.shape[2]),
                            np.float32, False)


_lib.owl_gguf_runner_create.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
]
_lib.owl_gguf_runner_create.restype = ctypes.c_void_p
_lib.owl_gguf_runner_destroy.argtypes = [ctypes.c_void_p]
_lib.owl_gguf_runner_set_layer.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
]
_lib.owl_gguf_runner_set_layer.restype = ctypes.c_int
_lib.owl_gguf_runner_set_lora.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
]
_lib.owl_gguf_runner_set_lora.restype = ctypes.c_int
_lib.owl_gguf_decode_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_lib.owl_gguf_decode_greedy.restype = ctypes.c_int
_lib.owl_gguf_decode_logits.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_float)]
_lib.owl_gguf_decode_logits.restype = ctypes.c_int
_lib.owl_gguf_decode_greedy_batch.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
_lib.owl_gguf_decode_greedy_batch.restype = ctypes.c_int
_lib.owl_gguf_prefill.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
]
_lib.owl_gguf_prefill.restype = ctypes.c_int
_lib.owl_gguf_verify_batch.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
]
_lib.owl_gguf_verify_batch.restype = ctypes.c_int


class GGUFRunner:
    """Zero-overhead C++ single-token greedy decode engine for GGUF models."""

    def __init__(self, ctx: Context, n_layers: int, hidden: int, ffn: int, heads: int,
                 kv_heads: int, head_dim: int, vocab: int, eps: float, theta: float,
                 rope_mode: int, emb_w: Tensor, emb_type: int, final_norm: Tensor,
                 lm_head_w: Tensor, lm_head_type: int):
        self._ctx = ctx
        self._ptr = _check_handle(_lib.owl_gguf_runner_create(
            ctx._ptr, n_layers, hidden, ffn, heads, kv_heads, head_dim, vocab,
            float(eps), float(theta), rope_mode, emb_w._ptr, emb_type,
            final_norm._ptr, lm_head_w._ptr, lm_head_type,
        ), "gguf_runner_create")

    def set_layer(self, idx: int, tensors: Sequence[Optional[Tensor]], types: Sequence[int]) -> None:
        padded = list(tensors) + [None] * max(0, 17 - len(tensors))
        arr = (ctypes.c_void_p * 17)(*[t._ptr if t is not None else None for t in padded[:17]])
        tarr = (ctypes.c_int * 7)(*[int(x) for x in types])
        _check_rc(_lib.owl_gguf_runner_set_layer(self._ptr, idx, arr, tarr), "gguf_runner_set_layer")

    def set_lora(self, layer_idx: int, slot: int, lora_a: Optional[Tensor],
                 lora_b: Optional[Tensor], scale: float) -> None:
        _check_rc(_lib.owl_gguf_runner_set_lora(
            self._ptr, int(layer_idx), int(slot),
            lora_a._ptr if lora_a is not None else None,
            lora_b._ptr if lora_b is not None else None,
            float(scale),
        ), "gguf_runner_set_lora")

    def decode_greedy(self, token_id: int, pos0: int) -> int:
        nxt = _lib.owl_gguf_decode_greedy(self._ptr, int(token_id), int(pos0))
        if nxt < 0:
            raise OwlError(_last_error() or "gguf_decode_greedy failed")
        return int(nxt)

    def decode_logits(self, token_id: int, pos0: int, vocab: int) -> np.ndarray:
        out = np.empty((int(vocab),), dtype=np.float32)
        _check_rc(_lib.owl_gguf_decode_logits(
            self._ptr, int(token_id), int(pos0), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ), "gguf_decode_logits")
        return out

    def decode_greedy_batch(self, first_token_id: int, pos0: int, n_tokens: int) -> list[int]:
        out = (ctypes.c_int * n_tokens)()
        _check_rc(_lib.owl_gguf_decode_greedy_batch(
            self._ptr, int(first_token_id), int(pos0), int(n_tokens), out
        ), "gguf_decode_greedy_batch")
        return [int(out[i]) for i in range(n_tokens)]

    def prefill(self, token_ids: Sequence[int], pos0: int, vocab: int) -> np.ndarray:
        t = len(token_ids)
        arr = (ctypes.c_int * t)(*[int(x) for x in token_ids])
        out = np.empty((vocab,), dtype=np.float32)
        _check_rc(_lib.owl_gguf_prefill(
            self._ptr, arr, t, int(pos0), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ), "gguf_prefill")
        return out

    def verify_batch(self, token_ids: Sequence[int], pos0: int) -> list[int]:
        k = len(token_ids)
        arr = (ctypes.c_int * k)(*[int(x) for x in token_ids])
        out = (ctypes.c_int * k)()
        _check_rc(_lib.owl_gguf_verify_batch(self._ptr, arr, k, int(pos0), out),
                  "gguf_verify_batch")
        return [int(out[i]) for i in range(k)]

    def advance_state(self, token_ids: Sequence[int], pos0: int) -> None:
        k = len(token_ids)
        if k == 0:
            return
        arr = (ctypes.c_int * k)(*[int(x) for x in token_ids])
        _check_rc(_lib.owl_gguf_verify_batch(self._ptr, arr, k, int(pos0), None),
                  "gguf_advance_state")

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.owl_gguf_runner_destroy(self._ptr)
            self._ptr = None


_lib.owl_qwen35_runner_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                          ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                          ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int]
_lib.owl_qwen35_runner_create.restype = ctypes.c_void_p
_lib.owl_qwen35_runner_destroy.argtypes = [ctypes.c_void_p]
_lib.owl_qwen35_runner_destroy.restype = None
_lib.owl_qwen35_runner_set_layer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                             ctypes.POINTER(ctypes.c_void_p),
                                             ctypes.POINTER(ctypes.c_int)]
_lib.owl_qwen35_runner_set_layer.restype = ctypes.c_int
_lib.owl_qwen35_runner_set_lora.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
]
_lib.owl_qwen35_runner_set_lora.restype = ctypes.c_int
_lib.owl_qwen35_reset_state.argtypes = [ctypes.c_void_p]
_lib.owl_qwen35_reset_state.restype = ctypes.c_int
_lib.owl_qwen35_decode_greedy_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                                ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_lib.owl_qwen35_decode_greedy_batch.restype = ctypes.c_int
_lib.owl_qwen35_decode_logits.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_float)]
_lib.owl_qwen35_decode_logits.restype = ctypes.c_int
_lib.owl_qwen35_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                    ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.owl_qwen35_prefill.restype = ctypes.c_int
_lib.owl_qwen35_snapshot_state.argtypes = [ctypes.c_void_p]
_lib.owl_qwen35_snapshot_state.restype = ctypes.c_int
_lib.owl_qwen35_restore_state.argtypes = [ctypes.c_void_p]
_lib.owl_qwen35_restore_state.restype = ctypes.c_int
_lib.owl_qwen35_verify_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                         ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_lib.owl_qwen35_verify_batch.restype = ctypes.c_int


class Qwen35Runner:
    """C++ decode/prefill engine for Qwen3.5 hybrid (Gated DeltaNet + gated attention) GGUFs."""

    def __init__(self, ctx: Context, dims: Sequence[int], eps: float, theta: float,
                 emb_w: Tensor, emb_type: int, final_norm: Tensor, lm_head_w: Tensor,
                 lm_head_type: int):
        self._ctx = ctx
        self.vocab = int(dims[7])
        d = (ctypes.c_int * 10)(*[int(x) for x in dims])
        fp = (ctypes.c_float * 2)(float(eps), float(theta))
        self._ptr = _check_handle(_lib.owl_qwen35_runner_create(
            ctx._ptr, d, fp, emb_w._ptr, int(emb_type), final_norm._ptr, lm_head_w._ptr,
            int(lm_head_type)), "qwen35_runner_create")

    def set_layer(self, idx: int, is_attn: bool, tensors: Sequence[Optional[Tensor]],
                  types: Sequence[int]) -> None:
        arr = (ctypes.c_void_p * 17)(*([t._ptr if t is not None else None for t in tensors]
                                       + [None] * (17 - len(tensors))))
        tarr = (ctypes.c_int * 8)(*([int(x) for x in types] + [0] * (8 - len(types))))
        _check_rc(_lib.owl_qwen35_runner_set_layer(self._ptr, int(idx), int(bool(is_attn)), arr,
                                                   tarr), "qwen35_runner_set_layer")

    def set_lora(self, layer_idx: int, slot: int, lora_a: Optional[Tensor],
                 lora_b: Optional[Tensor], scale: float) -> None:
        _check_rc(_lib.owl_qwen35_runner_set_lora(
            self._ptr, int(layer_idx), int(slot),
            lora_a._ptr if lora_a is not None else None,
            lora_b._ptr if lora_b is not None else None,
            float(scale),
        ), "qwen35_runner_set_lora")

    def reset_state(self) -> None:
        _check_rc(_lib.owl_qwen35_reset_state(self._ptr), "qwen35_reset_state")

    def decode_greedy_batch(self, first_token_id: int, pos0: int, n_tokens: int) -> list[int]:
        out = (ctypes.c_int * n_tokens)()
        _check_rc(_lib.owl_qwen35_decode_greedy_batch(self._ptr, int(first_token_id), int(pos0),
                                                      int(n_tokens), out), "qwen35_decode")
        return [int(out[i]) for i in range(n_tokens)]

    def decode_logits(self, token_id: int, pos0: int) -> np.ndarray:
        out = np.empty((self.vocab,), dtype=np.float32)
        _check_rc(_lib.owl_qwen35_decode_logits(
            self._ptr, int(token_id), int(pos0), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),
            "qwen35_decode_logits")
        return out

    def prefill(self, token_ids: Sequence[int], pos0: int) -> np.ndarray:
        t = len(token_ids)
        arr = (ctypes.c_int * t)(*[int(x) for x in token_ids])
        out = np.empty((self.vocab,), dtype=np.float32)
        _check_rc(_lib.owl_qwen35_prefill(self._ptr, arr, t, int(pos0),
                                          out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),
                  "qwen35_prefill")
        return out

    def snapshot_state(self) -> None:
        _check_rc(_lib.owl_qwen35_snapshot_state(self._ptr), "qwen35_snapshot_state")

    def restore_state(self) -> None:
        _check_rc(_lib.owl_qwen35_restore_state(self._ptr), "qwen35_restore_state")

    def verify_batch(self, token_ids: Sequence[int], pos0: int) -> list[int]:
        k = len(token_ids)
        arr = (ctypes.c_int * k)(*[int(x) for x in token_ids])
        out = (ctypes.c_int * k)()
        _check_rc(_lib.owl_qwen35_verify_batch(self._ptr, arr, k, int(pos0), out),
                  "qwen35_verify_batch")
        return [int(out[i]) for i in range(k)]

    def advance_state(self, token_ids: Sequence[int], pos0: int) -> None:
        k = len(token_ids)
        if k == 0:
            return
        arr = (ctypes.c_int * k)(*[int(x) for x in token_ids])
        _check_rc(_lib.owl_qwen35_verify_batch(self._ptr, arr, k, int(pos0), None),
                  "qwen35_advance_state")

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.owl_qwen35_runner_destroy(self._ptr)
            self._ptr = None


_lib.owl_vision_runner_create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int]
_lib.owl_vision_runner_create.restype = ctypes.c_void_p
_lib.owl_vision_runner_destroy.argtypes = [ctypes.c_void_p]
_lib.owl_vision_runner_destroy.restype = None
_lib.owl_vision_runner_alloc_buf.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int]
_lib.owl_vision_runner_alloc_buf.restype = ctypes.c_int
_lib.owl_vision_runner_add_conv2d.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
]
_lib.owl_vision_runner_add_conv2d.restype = ctypes.c_int
_lib.owl_vision_runner_add_maxpool2d.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 12
_lib.owl_vision_runner_add_maxpool2d.restype = ctypes.c_int
_lib.owl_vision_runner_add_upsample2d.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 10
_lib.owl_vision_runner_add_upsample2d.restype = ctypes.c_int
_lib.owl_vision_runner_add_copy_slice.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 9
_lib.owl_vision_runner_add_copy_slice.restype = ctypes.c_int
_lib.owl_vision_runner_add_add.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 13
_lib.owl_vision_runner_add_add.restype = ctypes.c_int
_lib.owl_vision_runner_add_output.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 7
_lib.owl_vision_runner_add_output.restype = ctypes.c_int
_lib.owl_vision_runner_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.owl_vision_runner_run.restype = ctypes.c_int


class VisionRunner:
    """Compiled NHWC FP16 vision/YOLO graph runner (single-flush execution on RX 5700)."""

    def __init__(self, ctx: Context, in_c: int, in_h: int, in_w: int, total_out_floats: int):
        self._ctx = ctx
        self._in_c = int(in_c)
        self._in_h = int(in_h)
        self._in_w = int(in_w)
        self._total_out = int(total_out_floats)
        self._ptr = _check_handle(_lib.owl_vision_runner_create(
            ctx._ptr, self._in_c, self._in_h, self._in_w, self._total_out,
        ), "vision_runner_create")

    def alloc_buf(self, h: int, w: int, c_stride: int) -> int:
        idx = int(_lib.owl_vision_runner_alloc_buf(self._ptr, int(h), int(w), int(c_stride)))
        if idx < 0:
            raise OwlError(_last_error() or "vision_runner_alloc_buf failed")
        return idx

    def add_conv2d(self, in_buf: int, in_off: int, in_stride: int, out_buf: int, out_off: int,
                   out_stride: int, skip_buf: int, skip_off: int, skip_stride: int, h: int, w: int,
                   c_in: int, c_out: int, kh: int, kw: int, stride: int, pad: int, groups: int,
                   act: int, w_np: np.ndarray, b_np: Optional[np.ndarray]) -> None:
        w_arr = np.ascontiguousarray(w_np, dtype=np.float32)
        b_arr = np.ascontiguousarray(b_np, dtype=np.float32) if b_np is not None else None
        _check_rc(_lib.owl_vision_runner_add_conv2d(
            self._ptr, int(in_buf), int(in_off), int(in_stride),
            int(out_buf), int(out_off), int(out_stride),
            int(skip_buf), int(skip_off), int(skip_stride),
            int(h), int(w), int(c_in), int(c_out), int(kh), int(kw), int(stride), int(pad),
            int(groups), int(act),
            w_arr.ctypes.data_as(ctypes.c_void_p),
            b_arr.ctypes.data_as(ctypes.c_void_p) if b_arr is not None else None,
        ), "vision_runner_add_conv2d")

    def add_maxpool2d(self, in_buf: int, in_off: int, in_stride: int, out_buf: int, out_off: int,
                      out_stride: int, h: int, w: int, c: int, k: int, stride: int, pad: int) -> None:
        _check_rc(_lib.owl_vision_runner_add_maxpool2d(
            self._ptr, int(in_buf), int(in_off), int(in_stride),
            int(out_buf), int(out_off), int(out_stride),
            int(h), int(w), int(c), int(k), int(stride), int(pad),
        ), "vision_runner_add_maxpool2d")

    def add_upsample2d(self, in_buf: int, in_off: int, in_stride: int, out_buf: int, out_off: int,
                       out_stride: int, h: int, w: int, c: int, scale: int) -> None:
        _check_rc(_lib.owl_vision_runner_add_upsample2d(
            self._ptr, int(in_buf), int(in_off), int(in_stride),
            int(out_buf), int(out_off), int(out_stride),
            int(h), int(w), int(c), int(scale),
        ), "vision_runner_add_upsample2d")

    def add_copy_slice(self, in_buf: int, in_off: int, in_stride: int, out_buf: int, out_off: int,
                       out_stride: int, h: int, w: int, c: int) -> None:
        _check_rc(_lib.owl_vision_runner_add_copy_slice(
            self._ptr, int(in_buf), int(in_off), int(in_stride),
            int(out_buf), int(out_off), int(out_stride),
            int(h), int(w), int(c),
        ), "vision_runner_add_copy_slice")

    def add_add(self, a_buf: int, a_off: int, a_stride: int, b_buf: int, b_off: int, b_stride: int,
                out_buf: int, out_off: int, out_stride: int, h: int, w: int, c: int) -> None:
        _check_rc(_lib.owl_vision_runner_add_add(
            self._ptr, int(a_buf), int(a_off), int(a_stride),
            int(b_buf), int(b_off), int(b_stride),
            int(out_buf), int(out_off), int(out_stride),
            int(h), int(w), int(c),
        ), "vision_runner_add_add")

    def add_output(self, in_buf: int, in_off: int, in_stride: int, h: int, w: int, c: int,
                   dst_offset: int) -> None:
        _check_rc(_lib.owl_vision_runner_add_output(
            self._ptr, int(in_buf), int(in_off), int(in_stride),
            int(h), int(w), int(c), int(dst_offset),
        ), "vision_runner_add_output")

    def run(self, in_nchw: Optional[np.ndarray], out_flat: Optional[np.ndarray]) -> None:
        in_ptr = None
        if in_nchw is not None:
            in_arr = np.ascontiguousarray(in_nchw, dtype=np.float32)
            in_ptr = in_arr.ctypes.data_as(ctypes.c_void_p)
        out_ptr = None
        if out_flat is not None:
            out_ptr = out_flat.ctypes.data_as(ctypes.c_void_p)
        _check_rc(_lib.owl_vision_runner_run(self._ptr, in_ptr, out_ptr), "vision_runner_run")

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.owl_vision_runner_destroy(self._ptr)
            self._ptr = None
