# OwlCompute (AUDA-RX5700-OwlCompute)

OwlCompute is a hand-written GPU compute runtime and LLM LoRA training engine for
the **AMD Radeon RX 5700** (Navi 10, RDNA1, 8 GB). It talks to the GPU through
Vulkan Compute only — no ROCm, no DirectML, no CPU fallback.

It trains full **Qwen2.5-1.5B-Instruct** LoRA adapters end-to-end on the RX 5700
in ~5.5 GB VRAM at **~1,500–1,750+ tokens/s** (~1.8–1.9 s per 8-sequence step),
up from 257 tok/s in the initial autograd implementation, with PEFT-compatible
adapter checkpoints and llama.cpp GGUF export. It also runs **GGUF quantized LLM inference** (`Q4_K`/`Q6_K`/`Q8_0`/`F16`)
directly in VRAM at **~2,000 tok/s prefill (+91%)** and **219 tok/s decode
(+55%)** on `Qwen2.5-1.5B-Instruct Q4_K_M` vs `llama.cpp` Vulkan on the same
RX 5700, plus **YOLO/CNN vision ops** and **universal LoRA**.

## Why Vulkan

RDNA1 has no matrix cores and is not supported by current ROCm releases on
Windows. Vulkan is the only stable, low-level compute API available for this
card. The runtime compiles GLSL to SPIR-V at build time and embeds the binaries
in the library, so there is no shader tooling at run time.

## Features

- **Vulkan compute backend** with device-local buffer pooling, staging uploads
  and downloads, timestamp queries, and `VK_KHR_push_descriptor`.
- **Tensor + reverse-mode autograd**: matmul (all transpose combinations),
  batched matmul, bias add, ReLU, fused bias+ReLU, elementwise multiply,
  scalar scale, GELU, softmax (optionally causal), layer norm, reshape, cast,
  add, and fused softmax cross-entropy.
- **Optimizers**: SGD and a generic Adam over an arbitrary parameter list, both
  on the GPU.
- **Transformer primitives**: a single-head pre-LayerNorm causal attention block
  with a GELU FFN and residual connections, plus a low-rank **LoRA/QLoRA**
  adapter for frozen linear layers.
- **Quantization**: `DType::Float16` and `DType::Int8` storage, FP16 cast
  round-trip, and an int8 weight matmul (`matmul_q8`, symmetric per-output-row
  scales) used by the QLoRA path. Gradients stay FP32.
- **MLP and transformer training** with deterministic tasks and CPU references
  for correctness checks.
- **GGUF inference + GPU KV cache (`python/owlcompute/gguf.py`, `examples/run_gguf.py`)**:
  zero-dependency GGUF v2/v3 parser, raw quantized weight storage directly in
  VRAM (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`), hand-tuned RDNA1 wave32 matvec
  kernels (`matmul_q4k`, `matmul_q4k_f16a`, `matmul_q4k_swiglu_f16a`,
  `matmul_q6k`, `matmul_q6k_wide`, `matmul_q6k_sk`, `matmul_q8_0`,
  `matmul_f16_vec`), Split-K causal GQA KV-cache attention (`attn_kv_split` +
  `attn_kv_reduce`), fused `add_rmsnorm` (emitting pre-swizzled FP16
  activations), fused `rope_kv_write`, GPU `embedding_q4k` + `argmax`,
  zero-overhead C++ `OwlGGUFRunner` with GPU-chained `decode_greedy_batch`
  (**218 tok/s** on Qwen2.5-1.5B Q4_K_M, **+54% faster than `llama.cpp` Vulkan**),
  and on-the-fly PEFT or `.gguf` LoRA overlay for Qwen2/2.5, Llama, Mistral,
  and SmolLM models.
- **Qwen3.5 hybrid GGUF inference (`python/owlcompute/qwen35.py`)**: arch `qwen35`
  (18 Gated DeltaNet linear-attention layers + 6 gated full-attention layers in
  Qwen3.5-2B). New kernels: `matmul_q5k` (+ fp16-activation variant) and
  `dequant_q5k_f16`, causal `conv1d_silu` with persistent state, the gated
  delta-rule recurrence `deltanet` (decode variant `deltanet_fab` fuses the
  alpha/beta projections), `gated_rmsnorm`, `qgate_split`, partial RoPE
  (`rope_pos` `rot_dim`), split-KV `attn_split256` + `attn_reduce256_gate` for
  head_dim 256, and `embedding_q6k`. `GGUFModel(...)` returns a
  `Qwen35GGUFModel` automatically and drives the C++ `OwlQwen35Runner`:
  **~185 tok/s decode, ~2,050 tok/s prefill (1K tokens)** on Qwen3.5-2B
  Q4_K_M. Validated against HF transformers (`tests/qwen35_ref.py`,
  `tests/test_qwen35_gpu.py`, `tests/test_qwen35_ops.py`).
- **YOLO / PyTorch CNN acceleration (`python/owlcompute/yolo.py`, `examples/run_yolo.py`)**:
  - **Compiled NHWC FP16 engine (`compile_torch_model`, `OwlVisionRunner`)**: traces
    PyTorch YOLO/CNN graphs, folds Conv+BN+SiLU/Sigmoid, fuses residual `add`s,
    aliases channel `cat`/`chunk` buffers zero-copy, and runs implicit-GEMM packed
    FP16 convolutions + `dwconv2d`/`maxpool2d`/`upsample2d` in a single Vulkan
    submit/flush with host-cached staging (`5.58 ms` e2e / **179.2 FPS**,
    `3.04 ms` GPU core / **329.4 FPS** on YOLOv8n `640×640`, **234×** faster than
    the eager per-layer wrapper).
  - **Eager module wrapper (`accelerate_torch_model`)**: drop-in NCHW `conv2d`
    (`im2col` + `fp16p`/`reg128`, depthwise `dwconv2d`), `maxpool2d`, `upsample2d`,
    and `concat_ch`.
- **Fast LoRA adapter evaluation (`examples/eval_lora.py`, `python/owlcompute/eval_lora.py`, `python/owlcompute/grammar.py`)**:
  evaluates PEFT or `.gguf` LoRA adapters directly against HF safetensors checkpoints
  (`GGUFModel.from_hf` in FP16) or `.gguf` models using the GPU KV cache—zero GGUF
  conversion or game launch needed. Reports JSON parse rate, per-field accuracy,
  confusion matrices, word counts, optional `--compare` side-by-side diffs, and
  optional `--grammar` (`.gbnf` / built-in `json` / `--json-schema`) constrained
  decoding (`decode_logits`). `train_qwen_lora.py --eval-data` also uses
  `Qwen.generate_kv` (`QwenLayer::forward_kv`) for per-epoch accuracy checkpointing.
- **Universal LoRA (`python/owlcompute/lora.py`)**: `OwlLoRALinear` (FP16,
  FP32, and INT8 QLoRA with PEFT safetensors save/load), `GGUFModel.load_lora`
  (PEFT or `.gguf` LoRA), and `merge_conv_lora` for YOLO/CNN models.
- **Fused Qwen2.5 C++ layer (`owl::QwenLayer`)**: merged QKV / gate-up
  projections, fused GEMM+LoRA+SiLU epilogue kernels (`gemm_ql*`, compile-time
  `TRANSB`, 8x4 wave32 tile mapping, Split-K=3 for `N=1536` tail waves),
  row-windowed skinny LoRA kernels (`lora_win*`, `lora_gw*`), block-sparse
  packed-fp16 flash attention (`attn_fwd2`, `attn_bwd_qs`, `attn_bwd_kv2`),
  prefix-sharing sequence packing, and single-pass `subgroupAdd` RMSNorm.
- **Small-M LM head GEMM (`matmul_f16p32`)**: dedicated 32x64 packed-fp16
  kernel with split-K support for target-only LM head shapes (`M ~ 130..176`),
  avoiding wasted 128-row tiles.
- **Matmul kernels**: automatic selection across 16x16, 32x32, 64x64, and
  128x128 FP32 kernels plus packed FP16 (`v_pk_fmac_f16`) kernels reaching
  **9.7–10.2 TFLOP/s** on Qwen training shapes.
- **Runtime**: memory suballocation (large `VkDeviceMemory` blocks with a
  best-fit free list), per-buffer barriers, in-stream `vkCmdUpdateBuffer` small
  uploads, device-local buffer pooling, cached pipelines, `OWL_SPV_DIR` hot-swap
  shader overrides, and `VK_AMD_shader_info` VGPR/LDS/ISA inspection.
- **C ABI** (`owlcompute.dll`) and a NumPy-friendly **Python binding**.
- **Watchdog**: every fence wait has a timeout (`OWL_FENCE_TIMEOUT_MS`, default
  30000). A hung shader raises an error instead of freezing the process.

## Requirements

- Windows 10/11 (the project is CMake-portable, but this is the tested setup).
- An AMD Radeon RX 5700. `Context::create()` deliberately refuses to run on any
  other device and has no CPU fallback.
- Vulkan SDK with `glslc` (tested with `C:\VulkanSDK\1.4.363.0`).
- Visual Studio 2022/2026 C++ toolchain and CMake 3.25+.
- Python 3.10+ with NumPy (bindings and tooling).

## Build

```bat
call D:\VS2026\Common7\Tools\VsDevCmd.bat -arch=amd64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Artifacts land in `build/`: `owlcompute.dll`, `owl_probe.exe`, `owl_tests.exe`,
`owl_train.exe`, `owl_bench.exe`, `owl_transformer.exe`.

## Run

```bat
build\owl_probe.exe                      :: device info, one matmul, GPU timing
build\owl_tests.exe                      :: CPU/GPU correctness suite
build\owl_tests.exe --experimental       :: also test the 64x64 matmul kernel
build\owl_train.exe --steps 300          :: train, compare with the CPU reference
build\owl_train.exe --steps 300 --no-cpu :: GPU-only training throughput
build\owl_bench.exe                      :: matmul + bandwidth benchmarks
build\owl_transformer.exe --steps 300    :: train a transformer block on the GPU
build\owl_transformer.exe --lora         :: freeze the block, train a LoRA adapter
build\owl_transformer.exe --qlora        :: int8 frozen head + LoRA adapter
build\owl_transformer.exe --model 768 --ffn 3072 --seq 512 --batch 8 --vocab 64 --precision fp16p  :: realistic block, mixed precision
```

Python:

```bat
set PYTHONPATH=%CD%\python
python examples\train_mlp.py --steps 300 --verify
python examples\check_ops.py             :: transformer primitives vs NumPy
python examples\transformer_lora.py      :: full / --lora / --qlora training
python examples\check_mixed.py           :: FP16 matmul accuracy vs NumPy + timing
```

Mixed precision and kernel selection from Python (process-wide settings):

```python
import owlcompute as owl

owl.set_matmul_precision("fp16p")        # "fp32" | "fp16" | "fp16p" | "fp16p128"
with owl.matmul_precision_scope("fp16p"):  # or temporarily, restored on exit
    ...                                    # train as usual; autograd unchanged
owl.set_fp16_grad_scale(256.0)           # loss scale for FP16 gradient casts
owl.set_fp16_weight_cache(True)          # reuse FP16 weight copies (default on)
owl.set_matmul_variant("auto")           # FP32 kernel: auto | tiled16 | reg32 | reg64 | reg128
```

The same controls exist in the C ABI as `owl_set_matmul_precision`,
`owl_matmul_precision`, `owl_set_matmul_variant`, `owl_matmul_variant` and
`owl_set_fp16_grad_scale` and `owl_set_fp16_weight_cache`.

The Python binding finds `build\owlcompute.dll` automatically, or you can set
`OWLCOMPUTE_LIB` to its full path.

## Benchmarks

`owl_bench` uses `std::chrono` medians over repeated dispatches and reports both
wall time and in-command-buffer GPU timestamps (`timestampPeriod` is 10 ns).
Warmup iterations are discarded. Timings are sensitive to GPU clocks; sustained
runs report higher throughput than a cold first run.

Square FP32 matmul on the RX 5700 (median of 50, after 30 warmup). Numbers below
are computed from in-command-buffer GPU timestamps, so they exclude host
dispatch overhead; wall time adds roughly 0.05-0.2 ms per submission:

| Size | 32x32 (reg32) | 64x64 (reg64) | 128x128 (reg128) | `auto` picks |
|---|---|---|---|---|
| 512x512 | 0.225 ms / 1195 GFLOP/s | **0.143 ms / 1875 GFLOP/s** | 0.197 ms / 1362 GFLOP/s | reg64 |
| 1024x1024 | 1.245 ms / 1725 GFLOP/s | 1.162 ms / 1848 GFLOP/s | **0.571 ms / 3758 GFLOP/s** | reg128 |
| 2048x2048 | 7.18 ms / 2394 GFLOP/s | 8.08 ms / 2127 GFLOP/s | **4.10 ms / 4192 GFLOP/s** | reg128 |
| 4096x4096 | 55.9 ms / 2458 GFLOP/s | 60.4 ms / 2277 GFLOP/s | **26.1 ms / 5262 GFLOP/s** | reg128 |

Measured 2026-12-08 with `owl_bench --variants reg32,reg64,reg128` (GPU
timestamps, medians of 20-30 after warmup). 4096x4096 reaches **66% of the
card's 7.95 TFLOP/s FP32 peak**, 2.1x the previous best kernel. reg128 uses a
128x128 workgroup tile with 8x8 outputs per thread (a 2x2 grid of 4x4 blocks),
vec4 shared-memory reads (4 loads feed 64 FMAs instead of 8 loads per 16),
vec4 global loads when the row length is a multiple of 4, and double-buffered
shared memory with register prefetch (one barrier per K slice). It needs about
24+ output tiles to fill the 36 CUs, so it loses to reg64 below ~640x640.
Memory bandwidth for a 128 MiB elementwise add is roughly 370 GB/s of the
448 GB/s theoretical peak.

### Mixed-precision matmul (FP16)

`owl::set_matmul_precision(...)` or `OWL_MATMUL_PRECISION` picks the matmul precision:

- `fp32` (default): unchanged.
- `fp16`: operands are cast to FP16, math and accumulation stay FP32.
- `fp16p` (recommended for large models): FP16 operands and RDNA1 packed FP16
  FMAs. Large outputs use the 128x64 packed kernel, smaller ones a 64x64 one.
  Each FP16 partial sum covers at most 16 products before it is added into
  FP32 accumulators.
- `fp16p128`: always use the 128x64 packed kernel.

Only matmuls with M,N >= 256, K >= 64 and M*N >= 100k take the FP16 path.
Weights, activations, gradients and the optimizer stay FP32; autograd is
unchanged. Gradients are multiplied by a loss scale (default 256,
`OWL_FP16_GRAD_SCALE` / `owl::set_fp16_grad_scale`) before their FP16 cast and
divided back in the kernel epilogue, so 1e-5-sized gradients survive. Against
FP32 on a 384x320x384 matmul, C, dA and dB have ~7e-4 (`fp16`) and ~1e-3
(`fp16p`) relative error.

Square matmul, GPU timestamps (`owl_bench --variants auto --precision fp16p`).
"Kernel" has FP16 operands already resident; "end to end" includes the
FP32 -> FP16 casts that `matmul()` does in mixed mode:

| Size | FP32 `auto` | fp16p kernel | fp16p end to end |
|---|---|---|---|
| 512 | 1875 GFLOP/s (reg64) | **2861 GFLOP/s** | 2471 GFLOP/s |
| 1024 | 3758 GFLOP/s | **5203 GFLOP/s** | 4714 GFLOP/s |
| 2048 | 4192 GFLOP/s | **5776 GFLOP/s** | 5540 GFLOP/s |
| 4096 | 5262 GFLOP/s | **6022 GFLOP/s** (76% of FP32 peak) | 5780 GFLOP/s |

How the packed kernel works, and what it took (all visible with
`OWL_SHADER_STATS=1` / `OWL_SHADER_DISASM=<dir>`, which print register usage
and dump AMD ISA through `VK_AMD_shader_info`):

1. **Pack along K, not N.** Each `f16vec2` holds (x[k], x[k+1]) for one row
   of A or column of B. FP16 tensors are already stored that way, so one
   `v_pk_fma_f16` does two k-steps of one output with no broadcasts. The first
   version packed two output columns and needed a broadcast of A per FMA.
2. **128x64 tile, 8x4 outputs per thread.** 8x8 used 224 VGPRs and spilled
   896 B to scratch (1.46 TFLOP/s).
3. **Controlled unrolling.** Fully unrolling the 16 k-pairs of a slice let
   the compiler preload every operand (183 VGPRs, ~2 waves/SIMD); fully
   rolled, it stalls on each LDS read. AMD's compiler ignores
   `[[dont_unroll]]`, so the kernel unrolls 8 k-pairs inside an outer loop with
   an opaque bound: 128 VGPRs, and unroll 2/4/8 measured 3.7/5.1/6.05 TFLOP/s.

**FP16 weight cache.** Leaf operands (parameters, frozen weights, uploaded
inputs) keep their FP16 copy on the tensor. A per-buffer version counter,
bumped by every in-place writer (`adam_step`, `sgd_step`, `fill_`, `zero_`,
`copy_into`, `add_inplace`, uploads), makes the copy stale. So a trained weight
is cast once per optimizer step and reused by its backward matmul, and a
frozen weight is cast once. Intermediate activations and gradients are never
cached. On by default; `OWL_FP16_CACHE=0` or `set_fp16_weight_cache(false)`
disables it. Cached results are bit-identical to uncached ones (tested).

Two-layer block step (B=1024, D=1024, H=2048, X W1 -> GELU -> W2, backward,
Adam), median GPU ms from `examples/check_mixed.py`:

| Case | FP32 | fp16p, no cache | fp16p, cached | Speedup |
|---|---|---|---|---|
| Full training + Adam | 7.71 | 4.99 | 4.96 | **1.56x** |
| Frozen weights (LoRA-style base) | 8.46 | 3.98 | 3.85 | **2.20x** |

At these sizes the cache saves only 1-3%, because casts are cheap next to the
matmuls. It matters most for repeated matmuls on unchanged operands: a
1024x1024 matmul in `fp16p` goes from ~3.8 to ~5.0 TFLOP/s end to end.

`fp16` (FP16 storage, FP32 math) is never faster than FP32 here, because the
kernels are not memory-bound. In `auto` variant mode it falls back to FP32
reg128 on large shapes.

### Batched matmul (attention)

`bmm` reuses the tuned kernels. reg64, reg128 and both packed FP16 kernels take
per-batch strides and use workgroup `z` as the batch index, so attention's
`Q K^T` and `P V` run on the same code as `matmul`, autograd and loss scaling
included. Selection counts tiles over the whole batch:

- FP32: reg128 when M,N >= 128 and there are >= 24 tiles of 128x128; reg64
  when there are >= 64 tiles of 64x64; otherwise the original 16x16 kernel.
  `P V` has N = head_dim = 64, where reg128 would leave half of each tile
  empty and loses to reg64.
- `fp16p` mode: packed FP16 once there are >= 24 tiles of 128x64 and K >= 32.
  Below that, the casts cost more than they save.
- `owl::set_bmm_kernel("bmm"|"reg64"|"reg128")` forces an FP32 kernel (tests
  and benchmarks); `owl_bench --attention BH,S,D` compares them.

Attention shapes (head_dim 64), GPU timestamps, `owl_bench --attention`:

| batch*heads x seq | Old 16x16 QK^T / PV | `auto` FP32 | `auto` fp16p |
|---|---|---|---|
| 96 x 512 | 1223 / 1180 GFLOP/s | 3420 / 1968 | **4849 / 4893** |
| 48 x 1024 | 1247 / 1115 GFLOP/s | 3527 / 1640 | **5040 / 4150** |
| 12 x 2048 | 1281 / 1155 GFLOP/s | 3523 / 1414 | **5033 / 2815** |
| 8 x 256 | ~1080 / ~920 GFLOP/s | 1313 / 800 | 1746 / 722 |

Large attention bmms are about 3x faster in FP32 for `Q K^T` and about 4x
faster in `fp16p` for both. `P V` in FP32 stays slower than `Q K^T`, because
its long K (= seq) and narrow N (= 64) suit the 64x64 kernel only. Every path
is tested against the 16x16 kernel on the forward output and both gradients
(odd shapes, both `trans_b` settings): FP32 kernels match bit for bit,
packed FP16 to ~9e-4.

Matmul kernel selection:

- `auto` (default): 128x128 when the output spans >= 24 tiles of 128x128,
  otherwise 64x64 when `M,N >= 256` and `M*N >= 100000` or the output spans
  >= 64 tiles of 64x64 (narrow but tall, e.g. a vocab head), otherwise 16x16.
- Split-K: an untracked `X^T @ Y` (the weight gradient of a linear layer) with
  fewer than 36 output tiles of 64x64 and K >= 1024 splits K into 2-16 chunks
  on a batched reg64 dispatch, then sums the partials with `sum_rows`. For
  768x64 / 64x768 weight grads over 4096 tokens that is ~2.3x faster than one
  16x16 pass.
- Force a kernel with `OWL_MATMUL_VARIANT=tiled16|reg32|reg64|reg128` or
  `owl::set_matmul_variant(...)`.
- `owl_bench --variants reg32,reg64,reg128 --precision fp16p,fp16p128`
  compares them.

### Realistic training step

`owl_transformer --model 768 --ffn 3072 --seq 512 --batch 8 --vocab 64` (one
GPT-style block, 4096 tokens per step, Adam), 30 steps, wall time per step:

| Stage | fp32 | fp16p |
|---|---|---|
| Before kernel tuning (16x16/64x64 kernels, leaking softmax graph) | 74 ms | 62 ms |
| reg128 / packed FP16 bmm, pool and leak fixes, two-pass `sum_rows` | 60 ms | 46.5 ms |
| Copy-on-write gradients, split-K weight grads | **56-59 ms** | **43 ms (~95k tokens/s)** |

With `OWL_PROFILE=1` the fp16p step is now ~80% packed FP16 matmul at
~6 TFLOP/s, 6% FP32->FP16 casts and small elementwise ops. Converting fp32
operands inside the packed kernel (instead of a cast pass) was tried and
nearly doubled the kernel's time (extra VGPRs and per-load branches), so casts
stay a separate pass.

**Gradient buffers.** The first gradient reaching a tensor is adopted instead
of copied. If the buffer is shared (residual `add` sends dC to both inputs,
`reshape` shares storage) it is borrowed copy-on-write: a second contribution
adds out of place into a fresh buffer, and `zero_grad` replaces a borrowed
buffer instead of zeroing it. This removed every `copy` dispatch from the
training step (2.3 ms/step).

**Memory.** Buffers freed while a step is still recording go back to a pool
immediately and are reused (a reused buffer starts with a barrier). The pool is
trimmed when it holds over 1 GB, and on out-of-memory the runtime flushes,
frees the pool and retries before failing with the requested and held sizes.
Backward closures never capture their own output, so a step's graph is freed
when its tensors go out of scope (tested per op).

Small transformer (`owl_transformer`, vocab 8, d_model 32, ffn 64, seq 12,
batch 8; median wall time on a warm GPU):

| Mode | Trainable parameters | ms/step | Final loss | Accuracy |
|---|---|---|---|---|
| full | ~7.4k | 0.82 | 3.8e-4 | 100% |
| LoRA (rank 4) | 128 (head adapter) | 0.23 | 4.5e-2 | 100% |
| QLoRA (rank 4, int8 head) | 128 (head adapter) | 0.23 | 4.5e-2 | 100% |

LoRA/QLoRA only touch the low-rank adapter and the frozen base, so the step is
roughly 3x cheaper while still solving the task. QLoRA's final loss tracks the
FP32 base closely, confirming that int8 weight storage with per-row scales is
accurate enough for fine-tuning.

## Fine-tuning Qwen2.5 with LoRA

`python/owlcompute/qwen.py` runs Qwen2 / Qwen2.5 causal LMs (tested on
Qwen2.5-1.5B-Instruct) for LoRA fine-tuning on the RX 5700:

- **Model pieces:** RMSNorm, rotary embeddings (rotate-half, theta from
  `config.json`), grouped-query attention (12 query heads sharing 2 key/value
  heads, via `heads_split` with `rep`), q/k/v biases, the SiLU-gated MLP
  (`silu_mul`), and tied embeddings as the output head. Every new op has a GPU
  shader with backward and is checked against PyTorch
  (`examples/check_qwen_ops.py`).
- **Weights:** the base `.safetensors` (bf16) loads as **FP16** on the GPU:
  3.1 GB for 1.5B parameters. Frozen FP16 weights feed the packed FP16 matmul
  kernels directly; no int8 needed at this size.
- **LoRA:** rank/alpha/targets like PEFT (default r=16, alpha=32 on
  q/k/v/o/gate/up/down: 18,464,768 trainable parameters, the same count PEFT
  reports). `lora_add` fuses the scaled low-rank update into the base output.
  Adapters save/load in **PEFT format** (`adapter_config.json` +
  `adapter_model.safetensors`), so `peft.PeftModel` loads them and llama.cpp's
  `convert_lora_to_gguf.py` converts them.
- **Memory:** per-layer gradient checkpointing. The forward keeps each layer's
  input (2 MB); backward recomputes one layer at a time. `keep_mb` lets the
  last layers that fit keep their graph and skip the recompute.
- **Attention runs in FP32.** Qwen's q.k products reach ~3e5, past FP16 range,
  so the packed FP16 kernel would overflow; these bmms are ~1% of the FLOPs.
- **Batching** is gradient accumulation over single sequences (no padding or
  attention mask), normalised by the batch's trained-token count, which gives
  the same loss and gradient as one padded batch.

Check against Hugging Face transformers + peft in FP32 on the CPU
(`examples/check_qwen.py`, a 382-token Frostvale example, random non-zero
adapters):

| Check | Result |
|---|---|
| Masked loss | 1.69890 vs 1.69942 (rel 3e-4) |
| LoRA grads (layers 0 q_proj A, 13 down_proj B, 27 v_proj B) | cosine >= 0.99993, norm ratio within 0.2% |
| PEFT save -> load round trip | identical loss |
| Forward+backward, 382 tokens | ~0.9 s on the RX 5700 (PyTorch CPU fp32: 12 s) |

Train (same recipe as the Frostvale `gpu_kit/train_cuda.py`: AdamW lr 2e-4,
cosine with warmup, clip 1.0, batch 8, 3 epochs, best epoch by val loss, loss
on the reply only; no LoRA dropout):

```
$env:PYTHONPATH = "python"
python examples/train_qwen_lora.py --out adapter_owl --samples 6
python <llama.cpp>\convert_lora_to_gguf.py adapter_owl --base <Qwen2.5-1.5B-Instruct snapshot> --outfile frostvale-dialogue-lora.gguf --outtype f16
```

First full run on the Frostvale dialogue set (286 train / 31 val
conversations, 361-476 tokens, `--keep-mb 600`): validation loss 1.641 ->
**0.947** after epoch 1 (0.949, 1.077 after epochs 2-3: it overfits, so the
best epoch is kept). 23 minutes for 3 epochs, 257-373 tokens/s. The adapter
converts with llama.cpp's `convert_lora_to_gguf.py` unchanged.

Second run (404 train / 44 val, lr 1e-4, `--pack 4`): validation loss 1.651
-> **0.953** after epoch 2 (0.972, 0.953, 1.015 after epochs 1-3), 17 minutes
for 3 epochs at ~465 tokens/s with the kernels of that time.

### Training speed (RX 5700, Qwen2.5-1.5B-Instruct LoRA r=16)

| Milestone / Change | Real training step / throughput |
|---|---|
| Initial single-sequence autograd path | 257–373 tok/s |
| Packed 4-seq forward, fused LoRA linear, packed `uint` fp16 partials, target-only LM head | ~4.27 s/step (**736 tok/s**) |
| Skip recompute down-proj, dedicated LoRA-grad kernels, batched + split-K LM head | **827 tok/s** (4.73 GiB) |
| Fused C++ `QwenLayer` + stored gate/up activations | 3.35 s/step (**929 tok/s**) |
| Prefix-sharing flattened row layout + planned packing (`plan_packs`) + full activation storage | 2.60 s/step (**1,198 tok/s**) |
| Gradient-path cleanup (fused norm, direct grad-acc, Adam `gscale`), `lora_win`/`lora_gw` | 2.37 s/step (**1,325 tok/s**) |
| 5-matmul block-sparse flash attention (`attn_fwd2`, `attn_bwd_qs`, `attn_bwd_kv2`) | 2.11 s/step (**1,489 tok/s**) |
| Streamlined `gemm_ql` (compile-time `TRANSB`, overlapped reads, vec4 LoRA epilogue) | 1.80–1.93 s/step (**1,650–1,753 tok/s**) |
| `gemm_ql` 8x4 wave mapping + Split-K=3 (`N=1536` tail waves), packed-fp16 (`v_pk_fmac_f16`) attention with `Q * scale` pre-scaling, `matmul_f16p32` LM head, vectorized single-pass `rmsnorm_*`/`silu_gu`/`cast_f32_to_f16` | **-87.6 ms/step GPU** (`1930 → 1842 ms/step` profiled; **+4.8%** further speedup) |

Main GEMM (`gemm_ql`): **9.7–10.2 TFLOP/s** (~67% of the RX 5700's 15.35 TFLOP/s
measured packed-fp16 FMA peak at training clocks). Key design points:
- Packed `uint` partials keep each accumulator in one VGPR for `v_pk_fmac_f16`.
- Compile-time `TRANSB` variants (`gemm_ql{0,1,2}{n,t}`) eliminate the runtime
  B-load merge stall (`s_waitcnt vmcnt(0)`), recovering ~13% on gate/up.
- 8x4 wave32 thread-to-tile mapping cuts unique LDS reads per wave32 per k-pair
  from 320 B to 256 B.
- Split-K=3 on `N=1536` (`gx=24`, `K >= 2048`) when `cdiv(M, 128) % 3 != 0`
  eliminates the 36-CU tail wave (`+4.9%` to `+10.5%` including `sum_chunks`).
- Vectorized 4-rank-per-step `vec4` LoRA epilogue.

Profiled GPU breakdown per step (`examples/profile_train_step.py --steps 4`,
`OWL_PROFILE=2`, total GPU time **1846 ms/step**):
- Main GEMMs (`gemm_ql*`): ~1471 ms (**79.7%**)
- Packed-fp16 Flash Attention (`attn_fwd2`, `attn_bwd_qs`, `attn_bwd_kv2`, `attn_bwd_d2`): ~156 ms (**8.5%**)
- LoRA kernels (`lora_win*`, `lora_gw*`, `sum_chunks`, `chunk_sum`): ~111 ms (**6.0%**)
- Elementwise & optimizer (`silu_gu`, `rmsnorm_*`, `cast_*`, `rope_*`, `gqa_sum`, `adam`): ~57 ms (**3.1%**)
- LM head (`matmul_f16p32*`, `matmul_f16p128`, `softmax_ce`): ~50 ms (**2.7%**)

Tried and not kept: 128x128 tiles (256 threads: 168–212 VGPRs; 512 threads:
driver switches to wave64), folding fp16 partials every 64 k (slower + precision
loss), single-buffered 12 KB LDS (extra barrier costs 3–8%), XOR LDS swizzle on
staging stores (neutral), 2D L2 workgroup swizzle (regresses `dx_down`),
head-looped RoPE (strided accesses regress `+3.4 ms/step`), and per-buffer
read-only hazard tracking (<= 1–3% ceiling).

### GGUF Inference Benchmark (`Qwen2.5-1.5B-Instruct Q4_K_M` vs `llama.cpp` Vulkan)

Measured head-to-head on the same **AMD Radeon RX 5700** (128-token prompt +
64-token greedy decode, all 29/29 layers on GPU, 935 MiB quantized weights in
VRAM):

| Engine / Revision | Prefill (128 tok) | Decode (64 tok) | vs `llama.cpp` Vulkan |
|---|---:|---:|---:|
| **`llama.cpp` Vulkan** (`n_gpu_layers=99`) | 122.5 ms (**1,044.5 tok/s**) | 452.5 ms (**141.4 tok/s**) | 1.00× / 1.00× (baseline) |
| OwlCompute v0 (initial Python loop + separate bias) | ~450 ms (284 tok/s) | 1085.0 ms (59.0 tok/s) | 0.27× / 0.42× |
| OwlCompute v4 (C++ `OwlGGUFRunner` + fused bias + Q4_K + SwiGLU) | 445 ms (288 tok/s) | 449.2 ms (142.5 tok/s) | 0.28× / 1.01× |
| OwlCompute v6 (4-wave RDNA1 WGs + `write_mask` + `uint16_t` Q6_K) | 420 ms (305 tok/s) | 331.5 ms (193.1 tok/s) | 0.29× / 1.37× |
| OwlCompute v7 (pre-swizzled FP16 activations + Split-K `attn_kv`) | 428 ms (299 tok/s) | 309.8 ms (**206.6 tok/s**) | 0.29× / **1.46×** *(token-by-token)* |
| OwlCompute v10 (GPU-chained `decode_greedy_batch`) | 425 ms (301 tok/s) | 293.1 ms (218.3 tok/s) | 0.29× / 1.54× |
| **OwlCompute v12 (`dequant_*_f16` + packed-FP16 GEMM + fused QKV)** | 64.1 ms (1,997.9 tok/s) | 292.4 ms (218.9 tok/s) | 1.91× (+91%) / 1.55× (+55%) |
| **OwlCompute v13 (Split-K `gemm_ql0t` + 8-lane Q4_K/Q5_K/Q6_K + 256-th RMSNorm)** | **55.1 ms (2,324.4 tok/s)** | **287.4 ms (222.7 tok/s)** | **2.23× (+123%) / 1.57× (+57%)** |
| **OwlCompute v14 (Fused SwiGLU FP16 output + C++ runner LoRA + M=2..8 batch verify)** | **55.1 ms (2,324.0 tok/s)** | **282.3 ms (226.7 tok/s)** | **2.23× (+123%) / 1.60× (+60%)** |

Recent multi-model RX 5700 GGUF benchmarks (128-token prefill + 64-token GPU-chained greedy decode, median of 5 warmed runs):

| Model (`Q4_K_M`, all layers on GPU) | Prefill (128 tok) | Decode (64 tok) |
|---|---:|---:|
| **Qwen2.5-1.5B-Instruct** (28L, H=1536, 1.44 GiB) | **55.1 ms (2,324.0 tok/s)** | **282.3 ms (226.7 tok/s)** |
| **Qwen3.5-2B** (24L hybrid 18 DeltaNet + 6 Attn, H=2048, vocab=248K, 1.70 GiB) | **93.6 ms (1,367.3 tok/s)** | **307.3 ms (208.3 tok/s)** |
| **Qwen3-8B** (36L, H=4096, heads=32/8, 5.75 GiB) | **325.8 ms (392.9 tok/s)** | **1,038.9 ms (61.6 tok/s)** |

**Row-stride aliasing (2026-12-22).** Matrix rows a multiple of 2 KiB apart (any power-of-two width,
e.g. Qwen3.5's H=2048) land on the same memory channels / cache sets, and a GEMM walking them in
parallel loses up to 3.6x. The GEMM kernels now take row strides (`lda` / `ldb`), and the dequant,
cast and `repad` passes write rows 32 elements wider. Same machine, before -> after:

| Path | Before | After |
|---|---:|---:|
| FP32 `A @ B^T`, 1024 / 2048 / 4096 square | 975 / 1362 / 3440 GFLOP/s | 3490 / 4594 / 5698 GFLOP/s |
| Qwen3.5-2B prefill, 32 / 128 / 1024 tokens | 75.9 / 97.7 / 471 ms | 31.9 / 61.6 / 400 ms |
| Qwen2.5-1.5B prefill, 32 / 128 / 1024 tokens | 46.8 / 52.0 / 409 ms | 34.5 / 53.0 / 336 ms |
| Decode with `temperature=0.7`, Qwen2.5 / Qwen3.5 | 53.6 / 54.1 tok/s | 184 / 145 tok/s |
| Model load, Qwen2.5-1.5B Q4_K_M | 2.23 s | 0.92 s |

Short prompts also use the 32-row GEMM tile, long ones `attn_kv_flash` (head_dim 128), and
`generate()` reuses the KV cache for the part of a prompt it has already seen (Qwen3.5: only when the
new prompt extends the previous one, since its DeltaNet state cannot be rewound).

Additional GGUF runner capabilities & measured throughput:
- **Fused C++ runner LoRA (`lora_vec_a`, `lora_vec_b_add`)**: attaches PEFT or `.gguf` LoRA adapters directly inside `OwlGGUFRunner` and `OwlQwen35Runner` (both decode & prefill, instead of falling back to Python): **154.9 tok/s** on `Qwen2.5-1.5B` and **149.8 tok/s** on `Qwen3.5-2B` with rank-16 adapters active on all projections (`greedy_eq=True`).
- **Lossless greedy speculative decoding (`python/owlcompute/speculative.py`, `--speculative` / `--draft`)**: batch verification (`owl_gguf_verify_batch`, `owl_qwen35_verify_batch` + DeltaNet `conv_state`/`ssm_state` GPU snapshot/restore) powered by shared-weight `M=2..8` batch quantized kernels (`matmul_q4k_batch`, `matmul_q5k_batch`, `matmul_q6k_batch`). On structured JSON generation (`tests/test_speculative.py`), reaches **272.5 tok/s** (`Qwen2.5-1.5B`, 80.6% acceptance), **215.7 tok/s** (`Qwen3.5-2B`, 83.3% acceptance), and **83.9 tok/s** (`Qwen3-8B`, 80.3% acceptance) with 100% exact greedy token parity.
- **OpenAI-compatible local HTTP server (`examples/serve_gguf.py`)**: zero-dependency `ThreadingHTTPServer` exposing `/v1/models`, `/v1/chat/completions`, and `/v1/completions` (both JSON and SSE `stream: true`) with `--lora`, `--speculative`, and `--draft`:
  ```bash
  python examples/serve_gguf.py model.gguf --port 8000 --speculative --lora adapter.gguf
  ```

Key RDNA1 decode optimizations:
- **Occupancy-driven `gemm_ql0{t,n}` prefill + Split-K**: routes aligned prefill shapes (including `N >= 1024, M >= 64` and long-K `wdown`) through the pipelined `gemm_ql0` kernel with dynamic Split-K (`target_wg` across 36 CUs + `sum_chunks`), avoiding CU-tail starvation on medium tiles (`tiles128 < 72`).
- **8-lane/SB quantized matvec + `uvec4` pre-swizzled FP16 activations**: `matmul_q6k_wide` / `matmul_q6k_wide_f16a` (`u1..u4` byte-packed dequant, reaching ~344 GB/s on 248K-vocab `lm_head`), `matmul_q5k_f16a_v4`, `matmul_q4k_f16a_v4`, `matmul_q4k_swiglu_f16a_v4` (`16`-byte `uvec4` A and W loads), and 2-wave `matmul_q4k_v4` for narrow-N long-K `wdown`.
- **256-thread `add_rmsnorm` + fused `q35_attn_prep` + FP16 DeltaNet state**: `add_rmsnorm` halves register pressure (`hv[4]`), `q35_attn_prep` collapses 5 per-layer Qwen3.5 decode dispatches into 1 wave-per-head kernel, and `deltanet_f16`/`deltanet_fab_f16` store `ssm_state` in FP16 `uvec4` (halving 18-layer DeltaNet state traffic with `rel_err = 2.4e-4` and exact greedy parity).
- **4-wave workgroups (`local_size = 32×4`, 0 B LDS)** across `Q4_K`/`Q6_K`/SwiGLU:
  doubles workgroup count on `N=1536` projections and improves WGP scheduling,
  hitting **323 GB/s** on Q6_K `lm_head` (97% of raw BW ceiling) and **287 GB/s**
  on fused Q4_K SwiGLU (91% of raw BW ceiling).
- **Pre-swizzled FP16 activations**: `add_rmsnorm` writes both FP32 `xn` and
  `(a0, a2), (a1, a3)` packed FP16 `xn_f16` in one pass, halving activation
  loads and removing all `f32→f16` casts/swizzles in `matmul_q4k_f16a` and
  `matmul_q4k_swiglu_f16a`.
- **Split-K `attn_kv` (`S=4`) + Split-K `wdown` Q6_K (`S=2`)**: saturates all
  36 CUs during attention (cutting `attn_kv` from 33.6 → 11.2 µs/layer) and
  reduces `wdown` partials directly inside the following `add_rmsnorm` with zero
  extra dispatches.
- **Per-buffer `write_mask` + host-visible argmax + GPU-chained batch decode**:
  lets `wq`/`wk`/`wv` overlap with zero barriers, removes staging-buffer fence
  waits, and chains `argmax → embedding_q4k` directly on the GPU with
  non-blocking ring submits to eliminate Windows WDDM inter-token idle gaps.

## Text to speech: Chatterbox Turbo

`python/owlcompute/chatterbox.py` runs the ONNX export of Chatterbox Turbo: text in,
24 kHz speech in the voice of a reference recording out. It needs `onnxruntime` and
`tokenizers` for the small parts that stay on the CPU (text embedding and the one-off
analysis of the reference).

```bat
python examples\run_chatterbox.py <model folder> reference.wav "First line." "Second line." --out spoken
python tests\test_chatterbox_gpu.py <model folder>\onnx
```

- **Speech tokens** (`SpeechLM`): a GPT-2 style model with FP16 weights and one key/value
  cache row per line, so lines with equal prompt length are decoded together
  (`attn_kv_batch`, `kv_write_batch`). 26.5 ms per step for 40 lines (1509 tokens/s),
  16.9 ms for one.
- **Sound** (`onnx_run.Runner`): walks the decoder's ONNX graph. Float work runs on the
  GPU (`nd_binary`, `nd_unary`, `nd_copy`, `im2col1d` + matmul for convolutions,
  `mha_bias`), shape arithmetic in NumPy. An operation without a kernel falls back to
  NumPy and is counted in `Runner.fallbacks`. 4.1 s of speech takes 1.3 s in FP32.
  Against the NumPy path with the same noise: 84.7 dB SNR in FP32, 23.5 dB in `fp16p`.

Where the time goes, for whoever optimises it: the decoder runs one line at a time;
about 40% of its time is `mha_bias`, which is FP32 and grows with the square of the
length; the source-filter and STFT steps still fall back to the CPU and cost a
download and upload each. Call `Context.trim()` between inputs of very different
lengths, because pooled buffers are only reused at matching sizes.

## Correctness

`owl_tests` validates every matmul kernel against a CPU reference over edge
shapes (1x1, non-tile-aligned sizes, all transpose combinations) and checks
bias/ReLU/cross-entropy/autograd. It also checks the transformer primitives
against NumPy-style CPU references: layer norm forward/backward, GELU
forward/backward, plain and causal softmax forward/backward, batched matmul
(all transpose combinations), elementwise multiply/scale gradients, FP16 cast
round-trip, int8 matmul, LoRA base reproduction and gradient flow, and a short
transformer training run that must reduce its loss. `owl_train` additionally
runs a full CPU reference model with the same initialization and data and
reports the maximum weight difference; the current result is below `1e-5`.

## Validation status (2026-12-09)

| Check | Result |
|---|---|
| `owl_tests` | All tests passed (transformer copy-task loss 5.05 → 0.058) |
| `examples/check_fused_layer.py` | **all ok** — fused vs autograd worst grad cosine `0.999989`, stored vs recompute `1.000000`, prefix-shared `0.999991` |
| `examples/profile_train_step.py --steps 6` | Qwen2.5-1.5B real-weight losses `1.6191 → 1.5599 → 1.4607 → 1.3890 → 1.3286 → 1.4255`, 5.47 GiB VRAM |
| `owl_train --steps 300` | loss 1.2e-4, acc 100%, CPU max\|dW\| 9.9e-6, PASS |
| `owl_transformer` full / `--lora` / `--qlora` (300 steps) | acc 100% in all modes |
| `examples/train_mlp.py --verify` | loss 9.1e-5, acc 100%, 0.20 ms/step GPU |
| `examples/check_ops.py` | ok (fp16 max rel err 5.8e-4) |
| `examples/transformer_lora.py` full / LoRA / QLoRA (200 steps) | acc 100% / 96.7% / 96.7% |
| `examples/check_mixed.py` | fp16 / fp16p rel err ~7e-4 / ~1e-3 on C, dA, dB |
| `examples/check_gguf.py` | **all ok** — `Q8_0` (`4.2e-7`), `Q4_K` (`M=3: 7.2e-4`, `M=32: 9.7e-4`), `Q6_K` (`M=3: 4.3e-4`, `M=32: 8.5e-4`), `F16` (`3.2e-7`), `attn_kv` (`2.2e-7`) |
| `tests/test_qwen35_ops.py` | **FAILURES: 0** — conv1d/deltanet/gated_rmsnorm/qgate_split/sigmoid_mul/rope partial/Q5_K/Q8_0/Q4_K + 24-tok runner parity |
| `tests/test_runner_lora.py` | **PASS** — C++ runner LoRA vs Python fallback (`greedy_eq=True`), 154.9 tok/s Qwen2.5-1.5B, 149.8 tok/s Qwen3.5-2B |
| `tests/test_speculative.py` | **PASS** — lossless greedy speculative vs baseline (`exact_eq=True`), 272.5 / 215.7 / 83.9 tok/s across 3 models |
| `examples/serve_gguf.py` | **PASS** — `/v1/models` and `/v1/chat/completions` (`stream=false` and `stream=true` SSE) smoke test |
| `examples/check_yolo_ops.py` | **all ok** — eager `2.89e-07`, compiled NHWC FP16 `1.58e-03`; YOLOv8n (`640×640`) `5.58 ms` e2e (`179.2 FPS`) / `3.04 ms` core (`329.4 FPS`) |
| `examples/eval_lora.py` | **PASS** — `GGUFModel.from_hf` vs `Qwen` exact parity; Frostvale `challenge.jsonl` (`base` 0.0% → `adapter_owl` 94.9% → `adapter_owl_v3` 100.0% in 11.4 s); `--grammar json` 100% parse on `val.jsonl` (`44.1 tok/s`) |

## Environment variables

| Variable | Effect |
|---|---|
| `OWL_MATMUL_VARIANT` | `auto`, `tiled16`, `reg32`, `reg64`, `reg128` |
| `OWL_MATMUL_PRECISION` | `fp32` (default), `fp16`, `fp16p`, `fp16p128` |
| `OWL_FP16_GRAD_SCALE` | Loss scale for FP16 gradient casts (default 256) |
| `OWL_FP16_CACHE` | `0` disables the FP16 weight cache (default on) |
| `OWL_SHADER_STATS` | `1` prints VGPR/SGPR/LDS/scratch use per pipeline (AMD) |
| `OWL_PROFILE` | `1` times every dispatch with GPU timestamps and prints a per-kernel table at exit |
| `OWL_SHADER_DISASM` | Directory to write each pipeline's AMD ISA (`<shader>.s`) |
| `OWL_FENCE_TIMEOUT_MS` | Fence wait timeout; `0` waits forever (default 30000) |
| `OWL_VALIDATION` | Set to a non-zero value to enable Vulkan validation layers |
| `OWLCOMPUTE_LIB` | Explicit path to `owlcompute.dll` for the Python binding |
| `OWL_PROFILE=2` | Like `1`, keyed by shader and dispatch size |
| `OWL_SPV_DIR` | Load `<dir>/<shader>.spv` instead of the embedded SPIR-V (kernel experiments) |
| `OWL_WIDE_GEMM` | `1` enables the 128x128 packed GEMM (slower on the RX 5700) |
| `OWL_FUSED_LORA` | `0` runs Qwen LoRA linears as separate ops (default fused) |
| `OWL_ATTN_PV` | Precision of attention P V (default `fp32`) |

## Layout

```
include/owl/     public C++ headers (vulkan, tensor, ops, nn, capi)
src/             Vulkan backend, tensor/autograd, ops, MLP/transformer/LoRA, CPU reference, C ABI
shaders/         GLSL compute shaders (embedded as SPIR-V at build time)
tools/           probe, train, transformer, bench, SPIR-V embedding script
tests/           GPU correctness tests
python/          ctypes bindings
examples/        Python MLP, op-check and transformer/LoRA examples
docs/            RDNA1 hardware and Vulkan research notes
```

## Limitations and next steps

- Mixed precision covers matmuls only (`set_matmul_precision("fp16p")`).
  Activations are still cast to FP16 on every call. Keeping activations in
  FP16 end to end (FP16 outputs from GELU/layer norm) would remove those casts
  and halve activation memory. Elementwise
  ops, layer norm, softmax and stored activations are still FP32, and the loss
  scale is static rather than dynamic.
- `Context::submit()` (Python `ctx.submit()`) starts recorded work without
  waiting, over a ring of 3 command buffers; `flush()` waits for all of it.
  Fused elementwise/optimizer kernels (bias_add + GELU, a multi-tensor Adam)
  are still to do.
- Memory is suballocated from large `VkDeviceMemory` blocks and buffers are
  pooled, but there is no defragmentation or LRU eviction for models that do not
  fit in 8 GB.
- The C++ `owl_transformer` tool still attaches LoRA to one linear layer; the
  Qwen path (Python) puts adapters on every projection.
- Upload/download still use separate fence-waited submissions rather than
  explicit cross-submission barriers.

See `docs/research_rdna1.md` for hardware details, Vulkan capability notes, and
the optimization experiments behind these choices.
