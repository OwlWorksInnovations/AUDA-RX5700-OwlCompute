# RDNA1 / Radeon RX 5700 — Research Notes for OwlCompute

**Status:** research only. No source, CMake, or test files were modified.
**Target machine:** AMD Radeon RX 5700 (Navi 10 XL), vendor `0x1002`, device `0x731f`.
**Driver stack observed:** Vulkan API `1.4.315`, AMD proprietary Vulkan driver `26.11.2` (Windows 11 / WDDM).
**Evidence base:** full `vulkaninfo` output, a JSON dump, a ctypes probe of cooperative-matrix properties, and a standalone benchmark harness built outside the repository.

Confidence tags used below:

| Tag | Meaning |
|---|---|
| **[measured]** | Observed on this machine during this investigation |
| **[spec]** | Vendor documentation / whitepaper / ISA guide |
| **[inferred]** | Reasoned from the above, not directly confirmed |
| **[uncertain]** | Plausible but unverified; do not build a design on it |

---

## 1. Navi 10 hardware

Navi 10 is the first RDNA (RDNA1) chip: 7 nm, ~10.3 B transistors, 251 mm². The RX 5700 is the cut-down "XL" variant.

| Property | RX 5700 | Notes |
|---|---|---|
| Compute units | 36 | 2 per Work Group Processor (WGP), 18 WGPs [spec] |
| Stream processors | 2304 | 64 FP32 lanes per CU [spec] |
| SIMD layout | 2 × SIMD32 per CU | 32-wide SIMD, wave32 native [spec] |
| Peak FP32 | ~7.95 TFLOP/s @ 1.725 GHz | 2304 × 2 × 1.725e9 [spec] |
| Peak FP16 (packed) | ~2× FP32 ≈ 15.9 TFLOP/s | `v_pk_fma_f16`, **not** matrix cores [spec]/[inferred] |
| INT8 / INT4 dot | Supported, throughput uplift | No dedicated matrix units [spec] |
| TMUs / ROPs | 144 / 64 | Irrelevant here |
| Memory | 8 GB GDDR6, 256-bit | 448 GB/s peak [spec] |
| Infinity Cache | **none** | Introduced with RDNA2 [spec] |
| L2 | 4 MiB, 16-way, 128 B lines | [spec] |
| L1 (per shader array) | 128 KiB, 16-way | [spec] |
| L0 vector cache | 2 × 16 KiB per WGP | [spec] |
| LDS (shared memory) | 128 KiB per WGP = 64 KiB/CU | Hardware, but see §2 [spec] |
| VGPR file | 256 KiB per CU | 64 registers/thread at full occupancy [spec] |
| Clocks (base/game/boost) | 1465 / 1625 / 1725 MHz | [spec] |

Key architectural point: **RDNA1 has no matrix/tensor cores.** All "matrix" throughput comes from ordinary vector ALUs. Anything that promises a tensor-core-like speedup on this chip is either using packed FP16 math or is emulated.

The 2× FP16 number deserves a caveat. Packed FP16 (`v_pk_fma_f16`) doubles per-instruction throughput, but whether mixed FP16×FP16→FP32 accumulation also runs at 2× is **uncertain** on RDNA1; in practice compilers often expand mixed-precision accumulation into scalar ops. Treat 15.9 TFLOP/s as an upper bound, not an achievable target.

---

## 2. What Vulkan actually exposes

Everything here was read from `vulkaninfo` on this machine. The distinction between *hardware capability* and *Vulkan-exposed capability* matters a lot on this part.

### Limits

| Limit | Value | Comment |
|---|---|---|
| `maxComputeSharedMemorySize` | **32768** | 32 KiB. Hardware LDS is 64 KiB/CU; Vulkan exposes 32 KiB/workgroup. [measured] |
| `maxComputeWorkGroupInvocations` | 1024 | [measured] |
| `maxComputeWorkGroupSize` | (1024, 1024, 1024) | [measured] |
| `maxComputeWorkGroupCount` | (UINT32_MAX, 65535, 65535) | 1D dispatch effectively unbounded [measured] |
| `maxStorageBufferRange` | UINT32_MAX | >4 GiB buffers allowed [measured] |
| `minStorageBufferOffsetAlignment` | **4** | Very low; sub-allocation is cheap [measured] |
| `maxPushConstantsSize` | 256 | [measured] |
| `maxDescriptorSetStorageBuffers` | UINT32_MAX | Descriptor indexing headroom [measured] |
| `maxMemoryAllocationCount` | UINT32_MAX | No allocation-count pressure [measured] |
| `maxBoundDescriptorSets` | 32 | [measured] |
| `nonCoherentAtomSize` | 128 | [measured] |
| `timestampPeriod` | 10 ns | 64 valid bits on graphics/compute/transfer queues [measured] |
| Subgroup size | default **64**, min 32, max 64 | `subgroupSizeControl` + `computeFullSubgroups` available [measured] |
| `requiredSubgroupSizeStages` | COMPUTE | You can force 32 at pipeline creation [measured] |

### Features (all advertised `true`)

`shaderFloat16`, `shaderInt8`, `shaderInt16`, `shaderInt64`, `shaderFloat64`, `storageBuffer16BitAccess`, `storageBuffer8BitAccess`, the full `descriptorIndexing` set (including `runtimeDescriptorArray`, `descriptorBindingStorageBufferUpdateAfterBind`, `shaderStorageBufferArrayNonUniformIndexing`), `bufferDeviceAddress`, `synchronization2`, `timelineSemaphore`, `subgroupSizeControl`, `computeFullSubgroups`, `maintenance5/6/7/8`, `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_EXT_descriptor_buffer`, `VK_KHR_pipeline_binary`, `VK_KHR_push_descriptor`, `VK_EXT_calibrated_timestamps`, `VK_KHR_shader_clock`.

**Implementation status:** `VK_KHR_push_descriptor` is now enabled and used for every dispatch, which removes the per-dispatch descriptor-set allocation. The other features listed here (FP16 storage/arithmetic, descriptor indexing, BDA, timeline semaphores, synchronization2, subgroup size control) are still disabled at device creation.

### Memory heaps

| Heap | Size | Flags | Budget |
|---|---|---|---|
| 0 | 7.98 GiB | DEVICE_LOCAL | 6.98 GiB (`VK_EXT_memory_budget`) |
| 1 | 7.94 GiB | HOST_VISIBLE (system RAM) | 7.29 GiB |
| 2 | 256 MiB | DEVICE_LOCAL + HOST_VISIBLE (aperture) | 231 MiB |

No evidence of Resizable BAR. The ~7 GiB device-local budget on an "8 GB" card matters for anything that tries to fill VRAM: leave substantial headroom or you will start spilling into the slow aperture heap.

### Atomics and integer dot product

- Float32 `atomicAdd` on storage/shared buffers: **false** (only exchange/comp-swap style ops are guaranteed).
- `shaderIntegerDotProduct`: 16-bit signed/unsigned accelerated = **true**; 8-bit and 32-bit accelerated = **false**.

---

## 3. Cooperative matrix: present, correct, and a trap

`VK_KHR_cooperative_matrix` is advertised (revision 2, feature `true`). `vulkaninfo` does not print the supported configs, so a ctypes probe was used. It found **11 configurations**, all with `M=N=K=16` and subgroup scope:

| A | B | C | Result | Count |
|---|---|---|---|---|
| f16 | f16 | f32 | f32 | 1 |
| f16 | f16 | f16 | f16 | 2 |
| u8 / s8 | u8 / s8 | s32 | s32 | 8 (incl. saturating variants) |

There is **no** f32×f32 or f64 configuration, and no larger tile than 16×16×16.

The critical question is whether these are hardware instructions. RDNA1 has no WMMA/MFMA units, and modern AMD driver stacks only advertise cooperative matrix on RDNA3+. The presence here on the AMD 26.11 driver stack with gfx1010 is best explained as **compiler emulation** - the driver lowers the built-ins to ordinary vector code. [inferred; strongly supported by the absence of any matrix hardware]

A direct benchmark settles it. Kernels tested on this machine, square FP32 matmul, median of repeated dispatches:

| Size | Naive 16×16 tile (FP32) | FP16 scalar 16×16 | Cooperative matrix | **64×64 tile, FP16 storage / FP32 accum** |
|---|---|---|---|---|
| 512 | 741.7 GFLOP/s | 837.0 | 703.3 | **937.1** |
| 1024 | 1173.4 | 1622.5 | 1532.2 | **1779.2** |
| 2048 | 1202.0 | 1664.5 | **1298.6** | **2169.3** |

Two conclusions:

1. **Cooperative matrix is not faster than a hand-written scalar tiled kernel.** It trails by 10–15% at large sizes and is actually slower than plain FP16 scalar code at 2048. That is the signature of emulation, not hardware acceleration. [measured]
2. **Occupancy and register blocking dominate.** The single biggest win in the whole study was going from a 16×16 tile with one output per thread (best ≈1.2 TFLOP/s) to a 64×64 macro-tile with 4×4 register blocking (≈2.2 TFLOP/s) — an ~80% improvement at 2048. Forcing wave32 via `requiredSubgroupSize` changed nothing measurable (±1%). [measured]

Numerical accuracy was ~1e-5 max error vs an FP32 reference for the tiled kernels — fine for training, and cooperative matrix was equally accurate, just slower.

**Recommendation: do not build a cooperative-matrix path for RDNA1.** Keep the extension behind a device-capability check for RDNA3+ machines, but the default RDNA1 kernel should be a scalar FP16 tiled GEMM.

---

## 4. Practical limits for training on this part

Rough numbers, useful for setting expectations:

- **Compute wall.** ~7.95 TFLOP/s FP32, ≤15.9 TFLOP/s packed FP16 theoretical. Achieving 2.2 TFLOP/s in a well-tiled GEMM (≈28% of FP32 peak, ≈14% of packed peak) is realistic for hand-written Vulkan without a serious autotuner. [measured/inferred]
- **Memory wall.** 448 GB/s GDDR6. Any layer that is memory-bound (LayerNorm, GELU, softmax, elementwise) will be limited by bandwidth, not FLOPs. Broadcasting FP32 tensors means 4 bytes per element moved both ways.
- **No BF16.** BF16 arithmetic is not exposed (RDNA3+). FP16 with FP32 accumulation is the only useful reduced-precision path, and it needs `shaderFloat16` + `storageBuffer16BitAccess` explicitly enabled.
- **Dynamic/transient VRAM is tight.** ~6.98 GiB budget. A 2048×2048 FP32 tensor is 16 MiB; activations for even modest batch sizes add up quickly. Optimizer state (Adam, 2× weights) dominates at larger parameter counts.
- **WDDM launch overhead is real.** At 256×256 the benchmark reported 0.211 ms wall but only 0.089 ms GPU time — a ~2.4× overhead. Small dispatches are dominated by submission and WDDM batching, not compute. Anything that issues many tiny kernels (per-element elementwise ops) pays this repeatedly.
- **No async-compute gain to chase.** Vulkan compute queue is separate from graphics, but there is no second compute engine to overlap with, and on a single-queue workload there is nothing to gain.
- **Precision limits training.** FP16 gradients underflow without loss scaling. BF16 is unavailable. For anything beyond inference of small models, expect to keep master weights in FP32 and use FP16 only for the GEMM/activation fast path.

Bottom line: this card is viable for **forward inference and small-scale training experiments**, not for real model training. Budget accordingly.

---

## 5. Reusable projects

| Project | License | Relevance | Reuse verdict |
|---|---|---|---|
| **IREE** | Apache-2.0 | Mature Vulkan HAL / SPIR-V backend, dispatch lowering, bufferization | Best architectural reference; study its HAL and scheduling |
| **llama.cpp / GGML** | MIT | Production Vulkan backend for inference; tiled matmul, shader generator | Reference for shader patterns and quantized GEMM; its cooperative-matrix paths target RDNA3/4 |
| **tinygrad** | MIT | Clean IR/scheduler; **no native Vulkan backend** (HIP/OpenCL/Metal/CUDA/WebGPU) | Good scheduler ideas, not directly reusable |
| **Kompute** | Apache-2.0 | Lightweight Vulkan compute framework | Useful for descriptor/pipeline idioms |
| **vkFFT** | MIT | FFT-specific Vulkan kernels | Only if FFT work is needed |
| **Tensile** | MIT | AMD's GEMM autotuner; gfx1010 support existed historically but is not maintained | Read its logic files for tile/parameter ranges |

RDNA1-specific public GEMM work is genuinely scarce — most modern AMD tuning targets CDNA or RDNA3+. The realistic strategy is to borrow *ideas and shader structure*, not drop-in kernels, and validate everything on this card.

---

## 6. Recommendations for OwlCompute

Ordered by expected impact per unit of effort.

**Kernel-level**

1. **Replace the 16×16 / one-output-per-thread matmul.** Use a 64×64 or 128×128 macro-tile with 4×4–8×4 register blocking, 128–256 threads, double-buffered LDS, and vectorized 128-bit global loads. [measured: ~80% gain at 2048]
2. **Use FP16 storage with FP32 accumulation** where the model tolerates it, and enable `shaderFloat16` + `storageBuffer16BitAccess` explicitly. Do not expect BF16.
3. **Stay within 32 KiB shared memory.** The hardware has 64 KiB/CU but Vulkan caps workgroups at 32 KiB; size tiles accordingly rather than assuming the whitepaper number.
4. **Mind the LDS layout.** Pad shared rows (e.g. stride 17 for FP32) to break bank conflicts, and size the shared array for the full macro-tile. In testing, a shared tile declared with too few rows silently corrupted the output (max error ~8.8) rather than failing to compile. [measured]
5. **Tune wave size only after everything else.** Forcing wave32 with `computeFullSubgroups` was neutral here; it is not a free win. [measured]
6. **Do not build on cooperative matrix for RDNA1.** Gate it on device capability for newer GPUs.

**Runtime-level** (all currently visible as bottlenecks in `src/vulkan.cpp`)

7. **Stop allocating a descriptor set per dispatch.** *(Implemented.)* Every dispatch now uses `VK_KHR_push_descriptor`; pipelines and pipeline layouts are cached in one lookup. The pool-based path remains as a fallback.
8. **Batch dispatches and reduce barriers.** The current core inserts a full `VkMemoryBarrier` after every dispatch. Use narrower barriers (`synchronization2`, per-stage scopes) and only where a real dependency exists.
9. **Fuse elementwise chains.** `src/ops.cpp` issues many separate dispatches; each one costs WDDM submission overhead (~2.4× at small sizes). Fusing add/mul/activation into one shader removes both launches and round-trips through VRAM.
10. **Sub-allocate device memory.** Today each buffer gets its own `vkAllocateMemory`, rounded to 4 KiB. Given `minStorageBufferOffsetAlignment == 4` and an effectively unlimited allocation count, a simple bump/suballocator cuts allocation churn and fragmentation. Use `VK_EXT_memory_budget` to avoid overcommitting past ~5 GiB.
11. **Persist a pipeline cache.** `VK_KHR_pipeline_binary` is available; even a plain `VkPipelineCache` blob avoids recompilation across runs.
12. **Avoid `vkQueueWaitIdle` for uploads/downloads.** Use timeline semaphores and staged copies so transfers overlap with compute.
13. **Use several frames in flight** rather than one fence + blocking wait per flush; the single-fence design serializes everything.
14. **Use timestamp queries for profiling** (period 10 ns, 64-bit valid bits) instead of wall-clock, and treat wall-vs-GPU delta as launch overhead.

**Expectation management**

15. Do not chase asynchronous compute, Resizable BAR, or matrix-core throughput on this part — none of them are present. The achievable ceiling is roughly 2–2.5 TFLOP/s for well-written FP16 GEMM, and memory-bound ops at ~400 GB/s.

---

## 7. Citations

- AMD, *Introducing RDNA Architecture* (Navi whitepaper) — https://www.techpowerup.com/gpu-specs/docs/amd-rdna-whitepaper.pdf
- AMD, *"RDNA 1.0" Instruction Set Architecture Reference Guide* (Sept 2020) — https://gpuopen.com/download/RDNA_Shader_ISA_25September2020.pdf
- TechPowerUp, *AMD Radeon RX 5700 specs* — https://www.techpowerup.com/gpu-specs/radeon-rx-5700.c3422
- Khronos, *Vulkan specification* (1.4) — https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html
- Khronos, `VK_KHR_cooperative_matrix` — https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html
- Khronos, `VK_KHR_cooperative_matrix` proposal (portability/emulation discussion) — https://github.com/KhronosGroup/Vulkan-Docs/blob/main/proposals/VK_KHR_cooperative_matrix.adoc
- Khronos, `VK_EXT_descriptor_buffer`, `VK_KHR_push_descriptor`, `VK_KHR_synchronization2` extension pages — https://registry.khronos.org/vulkan/
- AMD, *Optimizing GEMM in HIP* (ROCm handbook) — https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/patterns/examples/matrix-multiply-optimization.html
- IREE — https://github.com/iree-org/iree
- llama.cpp / GGML Vulkan backend — https://github.com/ggml-org/llama.cpp
- tinygrad — https://github.com/tinygrad/tinygrad
- Kompute — https://github.com/KomputeProject/kompute
- vkFFT — https://github.com/DTolm/VkFFT
- ROCm/Tensile (gfx1010 support history) — https://github.com/ROCm/Tensile/issues/1165

*Local artifacts used: `vulkaninfo` full text and JSON dumps (AMD proprietary 26.11.2, API 1.4.315), a cooperative-matrix property probe, and an external benchmark harness. All measurements are single-machine and should be treated as indicative, not definitive.*

---

## Appendix: what OwlCompute implemented

The recommendations above were applied incrementally, with `owl_tests` validating every kernel against a CPU reference and `owl_bench` measuring each change.

| Change | Result |
|---|---|
| 64×64 register-blocked matmul (`matmul_reg64`) | 1.16 → 2.29 TFLOP/s at 2048² (FP32) |
| 32×32 register-blocked matmul (`matmul_reg32`) | 2.36 TFLOP/s at 2048² |
| Automatic tile selection (`auto`) | 16×16 below ~100k outputs, 64×64 above |
| `VK_KHR_push_descriptor` + cached pipelines | descriptor allocation removed from the hot path |
| Fused `bias + ReLU` kernel with pre-activation saved for backward | one dispatch and one activation pass per layer removed |
| Redundant gradient copies removed | two fewer dispatches in the bias/add backward paths |
| Fence timeout (`OWL_FENCE_TIMEOUT_MS`, default 30 s) | hung shaders surface as errors instead of freezing the process |
| Memory suballocator over large `VkDeviceMemory` blocks | one allocation call per block instead of per buffer; best-fit free list with coalescing |
| Per-buffer barriers (`Buffer::dirty_` + `VkBufferMemoryBarrier`) | blanket global barrier replaced by barriers only for buffers written since the last dispatch |
| Transformer op set (`layer_norm`, `gelu`, `softmax`, `bmm`, `mul`, `scale`) | complete pre-LN attention block with causal masking |
| FP16 and int8 storage dtypes + FP16 cast kernels | FP16 round-trip within ~6e-4; int8 weights with per-row scales |
| Frozen int8 matmul (`matmul_q8`) | QLoRA-style base weights with FP32 LoRA adapters |

Measured on the RX 5700 with the current source (`owl_bench --variants tiled16,reg32,reg64`, median of 50, GPU-timestamp time):

| Size | 16×16 | 32×32 | 64×64 |
|---|---|---|---|
| 512² | 0.218 ms | 0.227 ms | **0.160 ms** |
| 1024² | 1.761 ms | 1.256 ms | **1.170 ms** |
| 2048² | 14.62 ms | **7.18 ms** | 7.35 ms |

The 2048² result is ~30% of the RX 5700's 7.95 TFLOP/s FP32 peak. The full MLP training step (384×2→32→4, Adam) runs at ~0.23–0.27 ms of GPU time per step and verifies against the CPU reference within ~1e-5.

The transformer tool (`owl_transformer`) trains a 1-layer, single-head causal block on a deterministic next-token task (vocab 8, d_model 32, ffn 64, seq 12, batch 8):

| Mode | Wall | Final loss | Accuracy |
|---|---|---|---|
| full (all parameters) | ~0.9 ms/step | ~4e-4 | 100% |
| LoRA rank 4 on the head | ~0.27 ms/step | ~4.5e-2 | 100% |
| QLoRA rank 4, int8 frozen head | ~0.28 ms/step | ~4.6e-2 | 100% |

The Python example `examples/transformer_lora.py` reproduces the same task through the public bindings and reaches the same final accuracy in all three modes, with FP32 vs QLoRA losses matching to within ~1%.

The int8 and FP16 paths are validated as *storage* and single-op matmul paths. The LLM-scale next step is mixed-precision autograd, not more kernels: RDNA1's FP32 rate is adequate, and the memory savings of FP16 activations matter more for fitting larger models than raw arithmetic throughput does.


---

## Appendix B: Qwen2.5-1.5B fused layer & RDNA1 kernel findings (2026-12-09)

Scaling OwlCompute from a single-layer toy transformer to full 28-layer **Qwen2.5-1.5B-Instruct** LoRA training (bringing throughput from ~257 tok/s to ~1,500–1,750+ tok/s in ~5.5 GB VRAM) uncovered several RDNA1-specific compiler and hardware behaviors:

1. **Packed `uint` accumulators for `v_pk_fmac_f16` (`gemm_ql.comp`):**
   Storing fp16 partials as `f16vec2` caused the AMD LLVM backend to unpack/repack 16-bit halves every k-step (~35% extra ALU). Holding them as packed `uint` bits keeps each pair in one VGPR and emits pure `v_pk_fmac_f16` + `ds_read_b128` (`9.7–10.2 TFLOP/s`, ~67% of the card's 15.35 TFLOP/s measured packed-fp16 peak).

2. **Compile-time `TRANSB` variants eliminate phi-merge stalls:**
   A runtime `transB` branch caused the two B-load paths to meet in a phi node; on some epilogue builds (notably `EPI == 1`, SiLU) the compiler inserted `s_waitcnt vmcnt(0)` right after the global loads, exposing full global-memory latency every slice (-13%). Compiling separate `TRANSB=0` and `TRANSB=1` variants (`gemm_ql{0,1,2}{n,t}`) keeps prefetch overlap intact across all epilogue modes.

3. **8×4 wave32 tile mapping & Split-K=3 for 36-CU tail waves:**
   - Remapping each wave32 from 16×2 to 8×4 cuts unique LDS reads per wave32 per k-pair from 320 B to 256 B (+0.1–0.9%, VGPRs 118 → 115–116).
   - On the 36-CU RX 5700, `N = 1536` (`gx = 24`) with `gy % 3 != 0` (10 or 11 M-tiles) leaves a 12- or 24-WG tail wave (`11` tiles took the same 8 waves as `12`). Splitting K into 3 chunks (`24 * 3 = 72 = 2 * 36` exact waves for any `M`) plus `sum_chunks` yields `+4.9%` to `+10.5%` net on `down_fwd`, `dx_gate_up`, and `dx_qkv`.

4. **Block-sparse packed-fp16 flash attention (`attn_fwd2`, `attn_bwd_qs`, `attn_bwd_kv2`):**
   - Prefix-sharing flattened row layouts cut computed tokens by ~21% on dialogue datasets with shared system prompts.
   - Restructuring backward into query-side (`attn_bwd_qs`, caching `P` and `dS`) and key-side (`attn_bwd_kv2`) cuts backward from 7 matmuls to 5.
   - Upgrading inner loops from `v_fma_mix_f32` to packed `v_pk_fmac_f16` cut attention GPU time by ~15% (`-25.9 ms/step`). **Critical for real Qwen2.5 weights:** unscaled `Q @ K^T` overflows fp16 on Qwen2.5's outlier channels (`> 65504`), so `Q` is pre-scaled by `1/sqrt(head_dim)` during LDS staging.

5. **Small-M LM head (`matmul_f16p32`):**
   Target-only LM head calls have `M ~ 130..176`, wasting most of the second 128-row tile in `matmul_f16p128`. A 32×64 packed-fp16 kernel (128 threads, 12 KB LDS) is `1.10×` faster on forward and `1.29×` faster on split-K backward at `M = 145`.

6. **Elementwise memory bandwidth:**
   Single-pass `vec4` + `subgroupAdd` reductions (1 barrier instead of 8, caching 3 `vec4`s/thread in registers to eliminate the second global read) cut `rmsnorm_bwd_res` by `-39%` and `rmsnorm_f16` by `-20%`. 16-byte vectorization cut `silu_gu` by `-23%` and `cast_f32_to_f16` by `-22%`.

7. **Negative results worth recording:**
   - **512-thread 128×128 tile (`t128`)**: driver switches to wave64 (88 SGPRs), `-9%` to `-21%`.
   - **Single-buffered 12 KB LDS (`sb`)**: extra barrier per slice costs `-3%` to `-8%` despite higher occupancy.
   - **XOR swizzle on GEMM staging stores**: neutral (`+0.6%` / `-0.9%`); `ds_write2st64_b32` is not the limiting bottleneck.
   - **Head-looped RoPE**: fewer workgroups and strided per-thread accesses regressed `+3.4 ms/step`.
