#pragma once

#include "owl/tensor.hpp"

#include <string>
#include <utility>

namespace owl {

// Select the matmul kernel used by subsequent calls. Names: "tiled16" (safe
// baseline), "reg32" (32x32 register-blocked), "reg64" (64x64), "reg128" (128x128, 8x8 per thread). "auto" picks by shape.
// OWL_MATMUL_VARIANT overrides the default at startup.
void set_matmul_variant(const std::string& name);
std::string matmul_variant();

// Mixed-precision matmul. "fp32" (default) keeps everything in fp32. "fp16"
// casts operands of large matmuls (M,N >= 256, K >= 64) to fp16 and computes in
// fp32; "fp16p" also uses packed fp16 math, summing 16-term slices in fp16
// before folding into fp32. "fp16p128" forces the experimental 128x128 packed
// kernel. In auto variant mode, shapes large enough for the fp32 128x128
// kernel stay fp32 because it is faster. Inputs, outputs, gradients and weights stay fp32.
// OWL_MATMUL_PRECISION overrides the default at startup.
void set_matmul_precision(const std::string& name);
std::string matmul_precision();
// Loss scale applied to gradients before their fp16 cast (default 256,
// OWL_FP16_GRAD_SCALE). Lower it if gradients exceed ~65504 / scale.
void set_fp16_grad_scale(float scale);

// FP16 weight cache for mixed-precision matmul (default on; OWL_FP16_CACHE=0
// disables). Leaf operands keep their fp16 copy until an in-place write
// (optimizer step, fill_/zero_, copy/add into, upload) changes them, so frozen
// weights are cast once and trained weights once per optimizer step.
void set_fp16_weight_cache(bool enabled);
bool fp16_weight_cache();
struct Fp16CacheStats {
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
};
Fp16CacheStats fp16_cache_stats();

// Raw fp16 x fp16 -> fp32 matmul on float16 tensors (not differentiable).
// kernel: "fp16", "fp16p" (64x64 packed) or "fp16p128" (experimental).
Tensor matmul_f16(const Tensor& a, const Tensor& b, bool trans_a = false, bool trans_b = false,
                  const std::string& kernel = "fp16");

Tensor matmul(const Tensor& a, const Tensor& b, bool trans_a = false, bool trans_b = false);
Tensor bias_add(const Tensor& x, const Tensor& bias);
Tensor bias_relu(const Tensor& x, const Tensor& bias);
Tensor relu(const Tensor& x);
Tensor relu_backward(const Tensor& dy, const Tensor& z);
Tensor sum_rows(const Tensor& x);
Tensor add(const Tensor& a, const Tensor& b);

// Elementwise multiply and scalar multiply (both differentiable).
Tensor mul(const Tensor& a, const Tensor& b);
Tensor scale(const Tensor& x, float factor);

// Batched matmul over a leading batch dimension: [B,M,K] x [B,K,N] (or
// [B,N,K] with trans_b). Differentiable for both arguments.
Tensor bmm(const Tensor& a, const Tensor& b, bool trans_b = false);
// Force the FP32 bmm kernel ("bmm" 16x16, "reg64", "reg128"); "" = automatic.
// Mainly for tests and benchmarks. In fp16p mode large bmms use packed fp16.
void set_bmm_kernel(const std::string& name);

// Row-wise softmax over a 2D tensor. When causal is true, softmax is applied
// only to j <= (row % seq), giving an autoregressive attention mask.
Tensor softmax(const Tensor& x, bool causal = false, int seq = 0, float scale = 1.0f);

// Layer normalisation over the last dimension of a 2D tensor, with learnable
// per-column gain and bias.
Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                  float eps = 1e-5f);

// GELU activation (tanh approximation). Differentiable.
Tensor gelu(const Tensor& x);

// Dtype conversion (float32 <-> float16). Not differentiable.
Tensor cast(const Tensor& x, DType dtype);

// Frozen int8 weight matmul: C = A * Wq^T, where Wq is int8 [N,K] and scales is
// float32 [N] (one symmetric scale per output row). Used by QLoRA.
Tensor matmul_q8(const Tensor& a, const Tensor& wq, const Tensor& scales);

// Fused softmax + cross entropy. loss is [batch], dlogits is [batch, classes].
Tensor cross_entropy(const Tensor& logits, const Tensor& labels, Tensor* dlogits = nullptr);

// Cross entropy averaged over rows whose label is >= 0; rows labelled -1 (or
// any negative value) contribute neither loss nor gradient. valid_count is
// the number of labelled rows.
Tensor cross_entropy_masked(const Tensor& logits, const Tensor& labels, int valid_count,
                            Tensor* dlogits = nullptr);

// ---- Llama/Qwen-style blocks (all differentiable in x) ----
// RMSNorm over the last dim of a 2D tensor; gamma must be frozen.
Tensor rms_norm(const Tensor& x, const Tensor& gamma, float eps = 1e-6f);
// Rotary embedding on x [rows, heads*head_dim], rotate-half layout, position =
// row % seq (rows are batch-major sequences).
Tensor rope(const Tensor& x, int heads, int head_dim, int seq, float theta);
// SwiGLU gate: silu(g) * u.
Tensor silu_mul(const Tensor& g, const Tensor& u);
// [batch*seq, heads*head_dim] -> [batch*heads*rep, seq, head_dim]; rep > 1
// repeats each head rep times (grouped-query attention keys/values).
Tensor heads_split(const Tensor& x, int batch, int seq, int heads, int head_dim, int rep = 1);
// [batch*heads, seq, head_dim] -> [batch*seq, heads*head_dim].
Tensor heads_merge(const Tensor& x, int batch, int seq, int heads, int head_dim);
// y = x W^T + bias + scale * (x A^T) B^T in one fused GEMM (W frozen fp16,
// bias optional and frozen, A [R,K] and B [N,R] trainable, R <= 32).
// skip_output: build the graph (for backward) without computing the output,
// e.g. a recomputed layer's last projection whose value is never read.
Tensor lora_linear(const Tensor& x, const Tensor& w16, const Tensor* bias, const Tensor& a,
                   const Tensor& b, float scale, bool skip_output = false);
// Rows [start, start+count) of a 2-D float tensor (copy; gradient scatters back).
Tensor slice_rows(const Tensor& x, std::int64_t start, std::int64_t count);
// out[i] = x[idx[i]] for an int32 index vector of unique rows (gradient
// scatters back).
Tensor gather_rows(const Tensor& x, const Tensor& idx);
// LoRA update fused into the base output: y + scale * ax * b^T, with
// ax = x A^T [M, r] and b [N, r]. Differentiable in all three.
Tensor lora_add(const Tensor& y, const Tensor& ax, const Tensor& b, float scale);
// Row lookup in a float16 table [vocab, dim] -> float32 [ids, dim]. Not differentiable.
Tensor embedding(const Tensor& table, const Tensor& ids);

void zero_(const Tensor& x);
void fill_(const Tensor& x, float value);
void sgd_step(const Tensor& param, const Tensor& grad, float lr, float weight_decay = 0.0f);
// gscale multiplies the gradient first (global-norm clip coefficient).
void adam_step(const Tensor& param, const Tensor& grad, const Tensor& m, const Tensor& v,
               int step, float lr, float beta1 = 0.9f, float beta2 = 0.999f,
               float eps = 1e-8f, float weight_decay = 0.0f, float gscale = 1.0f);
// Sum of squares of all elements of the float32 tensors (one download).
float sum_squares(const std::vector<Tensor>& ts);

// ---- GGUF quantized inference & KV-cache ops ----
// C[M,N] = A[M,K] (fp32) * dequant(W[N,K])^T + optional bias[N].
// ggml_type: 0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 14=Q6_K.
Tensor matmul_gguf(const Tensor& a, const Tensor& w, std::int64_t N, std::int64_t K,
                   int ggml_type, const Tensor* bias = nullptr);
// In-place rotary embedding at explicit starting position pos0 (mode 0=NeoX, 1=interleaved).
void rope_pos_(const Tensor& x, int heads, int head_dim, int pos0, float theta, int mode = 0,
               int rot_dim = 0);
// Write fp32 K, V [T, kv_heads*head_dim] into fp16 KV cache [max_seq, kv_heads*head_dim] at pos0.
void kv_cache_write_(const Tensor& k, const Tensor& v, const Tensor& k_cache,
                     const Tensor& v_cache, int pos0);
// Causal GQA attention over fp16 KV cache [0..pos0+t] -> fp32 [T, heads*head_dim].
Tensor attn_kv(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, int heads,
               int kv_heads, int head_dim, int pos0, float scale);

// ---- Vision / CNN ops (NCHW, batch=1, fp32) ----
// x [C_in, H, W], w [C_out, C_in/groups, KH, KW], optional bias [C_out].
// act: 0=none, 1=SiLU, 2=Sigmoid.
Tensor conv2d(const Tensor& x, const Tensor& w, const Tensor* bias, int stride, int pad,
              int groups = 1, int act = 0);
Tensor maxpool2d(const Tensor& x, int k, int stride, int pad);
Tensor upsample2d(const Tensor& x, int scale = 2);
Tensor concat_ch(const Tensor& a, const Tensor& b);

// Qwen3.5 hybrid (Gated DeltaNet) ops; head dims fixed at 128 for the linear-attention path.
Tensor conv1d_silu_(const Tensor& x, const Tensor& w, const Tensor& state);
Tensor deltanet_(const Tensor& qkv, const Tensor& alpha, const Tensor& beta, const Tensor& a_param,
                 const Tensor& dt_bias, const Tensor& state, int nk, int nv);
void gated_rmsnorm_(const Tensor& x, const Tensor& z, const Tensor& w, float eps);
std::pair<Tensor, Tensor> qgate_split(const Tensor& qg, int heads, int head_dim);
void sigmoid_mul_(const Tensor& x, const Tensor& g);

}  // namespace owl
