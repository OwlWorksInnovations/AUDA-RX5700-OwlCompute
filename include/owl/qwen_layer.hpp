#pragma once
// One Qwen2 decoder layer with LoRA on every projection, as a fused
// forward/backward pair (no autograd graph): the training hot path.
//
// Layout (built by the caller):
//   w_qkv  fp16 [Hq + 2*Hkv, H]  q, k, v weights stacked (Hq = heads*hd)
//   b_qkv  fp32 [Hq + 2*Hkv]
//   w_o    fp16 [H, Hq]
//   w_gu   fp16 [2F, H]          gate/up rows interleaved (2i gate, 2i+1 up)
//   w_d    fp16 [H, F]
//   LoRA (trainable fp32, rank R):
//   a_qkv [3R, H] (A_q; A_k; A_v)   b_qkv [Hq + 2*Hkv, R] (B_q; B_k; B_v)
//   a_o   [R, Hq]                   b_o   [H, R]
//   a_gu  [2R, H] (A_gate; A_up)    b_gu  [2F, R] rows interleaved like w_gu
//   a_d   [R, F]                    b_d   [H, R]
// Rows are the M tokens of a packed batch in any order (RowLayout): query
// row q attends key row k iff k <= q < kend[k], so sequences can share their
// prompt rows (a prefix tree) and need no padding.
// forward() returns the layer output; with store it also keeps the gate/up
// activations (fp16, 2F per token) so backward() skips their GEMM.
// backward() recomputes the rest from the layer input, accumulates the LoRA
// gradients into the parameters' .grad and returns d(input) (or an invalid
// tensor when need_dx is false).

#include "owl/tensor.hpp"

namespace owl {

// int32 layout data of a packed batch, in one tensor at these offsets:
//   pos[M]           RoPE position of each row
//   kend[M]          rows q with k <= q < kend[k] attend key row k
//   qptr[nb+1], qlist  key blocks (64 rows) each query block visits
//   kptr[nb+1], klist  query blocks that visit each key block
// (nb = ceil(M / 64); list entries are block indices, ptr entries offsets
// into their list).
struct RowLayout {
  Tensor data;
  int M = 0;
  int pos_off = 0;
  int kend_off = 0;
  int qptr_off = 0;
  int qlist_off = 0;
  int kptr_off = 0;
  int klist_off = 0;
};

struct QwenLayerWeights {
  Tensor ln1, ln2, w_qkv, b_qkv, w_o, w_gu, w_d;
  Tensor a_qkv, b_qkv_lora, a_o, b_o, a_gu, b_gu, a_d, b_d;
};

class QwenLayer {
 public:
  QwenLayer(int hidden, int ffn, int heads, int kv_heads, float eps, float theta,
            float lora_scale, QwenLayerWeights w);

  // store: what forward() keeps for backward() (which recomputes the rest):
  //   0 nothing; 1 the low-rank products X A^T (7*rank floats per token);
  //   2 also the gate/up activations (fp16, 2*ffn per token: skips that GEMM);
  //   3 everything backward needs (adds n, qkv, attention, h_mid, n2: no
  //     recompute but silu).
  Tensor forward(const Tensor& h, const RowLayout& lay, int store);
  // KV-cached inference pass using the already-loaded base weights and LoRA adapters.
  // h [T, hidden] fp32; kc, vc [max_seq, kv_heads*hd] fp16 KV cache written at pos0.
  Tensor forward_kv(const Tensor& h, const Tensor& kc, const Tensor& vc, int pos0) const;
  Tensor backward(const Tensor& h, const Tensor& dh_out, const RowLayout& lay, bool need_dx);
  void drop() { stored_ = Acts(); }
  bool stored() const { return stored_.ax_d.valid(); }

 private:
  struct Acts {
    Tensor n16, rstd1, ax_qkv, qkv, att16, lse, ax_o, h_mid, n2_16, rstd2, ax_gu, f16, gu16, ax_d;
  };
  // Forward through ax_d; the output GEMM only when out is non-null. Valid
  // tensors already in s are reused (stored activations): ax_* skip their
  // low-rank products, gu16 the gate/up GEMM (f = silu from it), and h_mid
  // (with n16, qkv, att16, lse, n2_16 and the rstds) everything before the MLP.
  // gu16 is written by the gate/up GEMM when keep_gu.
  void run(const Tensor& h, const RowLayout& lay, Acts& s, bool keep_gu, Tensor* out);
  // out[:, o_col + n] (+ partials) = alpha * a[:, a_k0 + k] * b[(b_k0 + k) * ldb + n]
  // (trans_b: b[n * ldb + b_k0 + k]), see lora_win.comp / lora_skinny.comp.
  void skinny(const Tensor& out, int ldo, int o_col, const Tensor& a, int lda, int a_k0,
              const Tensor& b, int ldb, int b_k0, bool trans_b, bool pair, int M, int N, int K,
              float alpha);
  // Transposed copy of a LoRA A weight [N, K] -> [K, N], remade when the
  // weight's buffer changes (optimizer step, upload).
  const Tensor& transposed(int slot, const Tensor& w);
  struct TCache {
    std::shared_ptr<Buffer> src;
    std::uint64_t version = 0;
    Tensor t;
  };
  TCache tcache_[4];

  int hidden_, ffn_, heads_, kv_heads_, hd_, rank_;
  float eps_, theta_, scale_;
  QwenLayerWeights w_;
  Acts stored_;
};

}  // namespace owl
