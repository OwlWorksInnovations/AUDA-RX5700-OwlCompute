#pragma once

#include "owl/ops.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace owl {

struct MlpWeights {
  int inputs = 0;
  int hidden = 0;
  int classes = 0;
  std::vector<float> w1;
  std::vector<float> b1;
  std::vector<float> w2;
  std::vector<float> b2;
};

MlpWeights make_mlp_weights(int inputs, int hidden, int classes, std::uint32_t seed);

struct Dataset {
  int samples = 0;
  int features = 0;
  int classes = 0;
  std::vector<float> x;
  std::vector<int> y;
};

Dataset make_blob_dataset(std::uint32_t seed, int samples_per_class = 96, int classes = 4,
                          float noise = 0.18f);

class Mlp {
 public:
  Mlp(std::shared_ptr<Context> ctx, const MlpWeights& weights);
  Tensor forward(const Tensor& x);
  void zero_grad();
  void sgd_update(float lr, float weight_decay = 0.0f);
  void adam_update(int step, float lr, float beta1 = 0.9f, float beta2 = 0.999f,
                   float eps = 1e-8f, float weight_decay = 0.0f);
  std::vector<Tensor> parameters() const { return {w1_, b1_, w2_, b2_}; }

  const MlpWeights& init_weights() const { return init_; }
  Tensor w1() const { return w1_; }
  Tensor b1() const { return b1_; }
  Tensor w2() const { return w2_; }
  Tensor b2() const { return b2_; }

 private:
  std::shared_ptr<Context> ctx_;
  MlpWeights init_;
  Tensor w1_, b1_, w2_, b2_;
  Tensor m_w1_, m_b1_, m_w2_, m_b2_;
  Tensor v_w1_, v_b1_, v_w2_, v_b2_;
  bool adam_state_ready_ = false;
};

// CPU reference implementation for the same MLP and loss.
struct CpuMlp {
  MlpWeights weights;
  std::vector<float> dw1, db1, dw2, db2;
  std::vector<float> mw1, mb1, mw2, mb2;
  std::vector<float> vw1, vb1, vw2, vb2;
};

CpuMlp cpu_mlp_from_weights(const MlpWeights& weights);
float cpu_mlp_forward_backward(CpuMlp& mlp, const Dataset& data, bool compute_grad);
void cpu_mlp_sgd(CpuMlp& mlp, float lr, float weight_decay = 0.0f);
void cpu_mlp_adam(CpuMlp& mlp, int step, float lr, float beta1 = 0.9f, float beta2 = 0.999f,
                  float eps = 1e-8f, float weight_decay = 0.0f);
std::vector<float> cpu_mlp_logits(const CpuMlp& mlp, const Dataset& data);

// ---------------------------------------------------------------------------
// Generic Adam optimizer over an arbitrary parameter list.
// ---------------------------------------------------------------------------
class Adam {
 public:
  Adam() = default;
  Adam(std::vector<Tensor> params, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
       float eps = 1e-8f, float weight_decay = 0.0f);

  void zero_grad();
  void step();
  int step_count() const { return step_; }
  const std::vector<Tensor>& params() const { return params_; }

 private:
  std::vector<Tensor> params_;
  std::vector<Tensor> m_;
  std::vector<Tensor> v_;
  float lr_ = 1e-3f;
  float beta1_ = 0.9f;
  float beta2_ = 0.999f;
  float eps_ = 1e-8f;
  float weight_decay_ = 0.0f;
  int step_ = 0;
};

// ---------------------------------------------------------------------------
// Transformer
// ---------------------------------------------------------------------------
struct TransformerConfig {
  int vocab = 8;   // input feature dimension (one-hot token width in the demo)
  int model = 32;  // model width
  int ffn = 64;    // feed-forward hidden width
  int seq = 8;     // sequence length
  int batch = 4;   // number of sequences
};

// Single-head pre-LayerNorm transformer block:
//   x -> LayerNorm -> self-attention -> residual
//     -> LayerNorm -> GELU FFN -> residual
// Attention is causal. Inputs are [batch*seq, model].
class TransformerBlock {
 public:
  TransformerBlock(std::shared_ptr<Context> ctx, const TransformerConfig& cfg,
                   std::uint32_t seed);
  Tensor forward(const Tensor& x);
  std::vector<Tensor> parameters() const;
  const TransformerConfig& config() const { return cfg_; }

 private:
  std::shared_ptr<Context> ctx_;
  TransformerConfig cfg_;
  Tensor ln1_g_, ln1_b_;
  Tensor wq_, bq_, wk_, bk_, wv_, bv_, wo_, bo_;
  Tensor ln2_g_, ln2_b_;
  Tensor w1_, b1_, w2_, b2_;
};

// ---------------------------------------------------------------------------
// LoRA / QLoRA linear layer
// ---------------------------------------------------------------------------
// y = x * W^T + bias + scale * (x * A^T) * B^T
// W and bias are frozen; A [rank, in] and B [out, rank] are trainable.
// The base weight can be stored as float32 or as int8 with per-output-row
// symmetric scales (QLoRA-style). B is initialised to zero so the adapter is a
// no-op at the start of training.
class LoraLinear {
 public:
  LoraLinear() = default;
  LoraLinear(std::shared_ptr<Context> ctx, int in, int out, int rank, float alpha,
             std::uint32_t seed);
  // Attach a float32 base weight [out, in] and optional bias [out].
  void set_base(const Tensor& weight, const Tensor& bias);
  // Attach a base weight and quantise it to int8 on the host (QLoRA).
  void set_base_quantized(const Tensor& weight, const Tensor& bias);

  Tensor forward(const Tensor& x);
  std::vector<Tensor> parameters() const { return {a_, b_}; }
  Tensor a() const { return a_; }
  Tensor b() const { return b_; }
  bool quantized() const { return base_q_.valid(); }
  int in() const { return in_; }
  int out() const { return out_; }
  int rank() const { return rank_; }

 private:
  std::shared_ptr<Context> ctx_;
  int in_ = 0;
  int out_ = 0;
  int rank_ = 0;
  float scale_ = 1.0f;
  Tensor a_;
  Tensor b_;
  Tensor base_w_;
  Tensor base_q_;
  Tensor base_scale_;
  Tensor bias_;
};

// Quantise a float32 [out, in] weight to int8 with per-row scales. Returns the
// int8 tensor; `scales` receives [out] float32.
Tensor quantize_int8(const Tensor& weight, Tensor* scales);


}  // namespace owl
