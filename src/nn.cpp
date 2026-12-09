#include "owl/nn.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace owl {

namespace {

void fill_uniform(std::vector<float>& out, std::size_t n, float limit, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-limit, limit);
  out.resize(n);
  for (float& v : out) v = dist(rng);
}

}  // namespace

MlpWeights make_mlp_weights(int inputs, int hidden, int classes, std::uint32_t seed) {
  if (inputs <= 0 || hidden <= 0 || classes <= 0) fail("invalid MLP dimensions");
  MlpWeights w;
  w.inputs = inputs;
  w.hidden = hidden;
  w.classes = classes;
  std::mt19937 rng(seed);
  fill_uniform(w.w1, static_cast<std::size_t>(inputs) * hidden,
               std::sqrt(6.0f / static_cast<float>(inputs)), rng);
  fill_uniform(w.w2, static_cast<std::size_t>(hidden) * classes,
               std::sqrt(6.0f / static_cast<float>(hidden)), rng);
  w.b1.assign(static_cast<std::size_t>(hidden), 0.0f);
  w.b2.assign(static_cast<std::size_t>(classes), 0.0f);
  return w;
}

Dataset make_blob_dataset(std::uint32_t seed, int samples_per_class, int classes, float noise) {
  if (samples_per_class <= 0 || classes <= 0) fail("invalid dataset dimensions");
  Dataset d;
  d.classes = classes;
  d.features = 2;
  d.samples = samples_per_class * classes;
  d.x.resize(static_cast<std::size_t>(d.samples) * d.features);
  d.y.resize(static_cast<std::size_t>(d.samples));
  std::mt19937 rng(seed);
  std::normal_distribution<float> jitter(0.0f, noise);
  const float pi = 3.14159265358979323846f;
  int k = 0;
  for (int c = 0; c < classes; ++c) {
    const float angle = 2.0f * pi * static_cast<float>(c) / static_cast<float>(classes) +
                        (classes == 4 ? pi * 0.25f : 0.0f);
    const float cx = std::cos(angle);
    const float cy = std::sin(angle);
    for (int s = 0; s < samples_per_class; ++s, ++k) {
      d.x[static_cast<std::size_t>(k) * 2 + 0] = cx + jitter(rng);
      d.x[static_cast<std::size_t>(k) * 2 + 1] = cy + jitter(rng);
      d.y[static_cast<std::size_t>(k)] = c;
    }
  }
  return d;
}

Mlp::Mlp(std::shared_ptr<Context> ctx, const MlpWeights& weights) : ctx_(std::move(ctx)), init_(weights) {
  w1_ = tensor_from_host(ctx_, {weights.inputs, weights.hidden}, DType::Float32, weights.w1.data(), true);
  b1_ = tensor_from_host(ctx_, {weights.hidden}, DType::Float32, weights.b1.data(), true);
  w2_ = tensor_from_host(ctx_, {weights.hidden, weights.classes}, DType::Float32, weights.w2.data(), true);
  b2_ = tensor_from_host(ctx_, {weights.classes}, DType::Float32, weights.b2.data(), true);
}

Tensor Mlp::forward(const Tensor& x) {
  Tensor z1 = matmul(x, w1_);
  Tensor h = bias_relu(z1, b1_);
  Tensor z2 = matmul(h, w2_);
  return bias_add(z2, b2_);
}

void Mlp::zero_grad() {
  for (Tensor& p : parameters()) p.zero_grad();
}

void Mlp::sgd_update(float lr, float weight_decay) {
  for (Tensor& p : parameters()) {
    if (p.has_grad()) sgd_step(p, p.grad(), lr, weight_decay);
  }
}

void Mlp::adam_update(int step, float lr, float beta1, float beta2, float eps,
                      float weight_decay) {
  if (!adam_state_ready_) {
    m_w1_ = tensor_zeros(ctx_, {init_.inputs, init_.hidden}, DType::Float32);
    m_b1_ = tensor_zeros(ctx_, {init_.hidden}, DType::Float32);
    m_w2_ = tensor_zeros(ctx_, {init_.hidden, init_.classes}, DType::Float32);
    m_b2_ = tensor_zeros(ctx_, {init_.classes}, DType::Float32);
    v_w1_ = tensor_zeros(ctx_, {init_.inputs, init_.hidden}, DType::Float32);
    v_b1_ = tensor_zeros(ctx_, {init_.hidden}, DType::Float32);
    v_w2_ = tensor_zeros(ctx_, {init_.hidden, init_.classes}, DType::Float32);
    v_b2_ = tensor_zeros(ctx_, {init_.classes}, DType::Float32);
    adam_state_ready_ = true;
  }
  const std::vector<Tensor> ps = parameters();
  const std::vector<Tensor> ms = {m_w1_, m_b1_, m_w2_, m_b2_};
  const std::vector<Tensor> vs = {v_w1_, v_b1_, v_w2_, v_b2_};
  for (std::size_t i = 0; i < ps.size(); ++i) {
    if (ps[i].has_grad()) {
      adam_step(ps[i], ps[i].grad(), ms[i], vs[i], step, lr, beta1, beta2, eps, weight_decay);
    }
  }
}

// ---------------------------------------------------------------------------
// Adam
// ---------------------------------------------------------------------------

Adam::Adam(std::vector<Tensor> params, float lr, float beta1, float beta2, float eps,
           float weight_decay)
    : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps),
      weight_decay_(weight_decay) {}

void Adam::zero_grad() {
  for (Tensor& p : params_) p.zero_grad();
}

void Adam::step() {
  if (params_.empty()) return;
  ++step_;
  if (m_.empty()) {
    auto ctx = params_.front().context_ptr();
    for (const Tensor& p : params_) {
      m_.push_back(tensor_zeros(ctx, p.shape(), DType::Float32));
      v_.push_back(tensor_zeros(ctx, p.shape(), DType::Float32));
    }
  }
  for (std::size_t i = 0; i < params_.size(); ++i) {
    if (params_[i].has_grad()) {
      adam_step(params_[i], params_[i].grad(), m_[i], v_[i], step_, lr_, beta1_, beta2_, eps_,
                weight_decay_);
    }
  }
}

// ---------------------------------------------------------------------------
// Transformer block
// ---------------------------------------------------------------------------

namespace {

Tensor make_param(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, float limit,
                  bool ones, std::mt19937& rng) {
  const std::size_t n = static_cast<std::size_t>(
      std::accumulate(shape.begin(), shape.end(), std::int64_t{1},
                      [](std::int64_t a, std::int64_t b) { return a * b; }));
  std::vector<float> data(n, ones ? 1.0f : 0.0f);
  if (limit > 0.0f) {
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (float& v : data) v = dist(rng);
  }
  return tensor_from_host(std::move(ctx), std::move(shape), DType::Float32, data.data(), true);
}

}  // namespace

TransformerBlock::TransformerBlock(std::shared_ptr<Context> ctx, const TransformerConfig& cfg,
                                   std::uint32_t seed)
    : ctx_(std::move(ctx)), cfg_(cfg) {
  if (cfg_.model <= 0 || cfg_.ffn <= 0 || cfg_.seq <= 0 || cfg_.batch <= 0) {
    fail("invalid transformer dimensions");
  }
  std::mt19937 rng(seed);
  const int D = cfg_.model;
  const int F = cfg_.ffn;
  const float w_limit = std::sqrt(6.0f / static_cast<float>(D));
  const float f_limit = std::sqrt(6.0f / static_cast<float>(F));

  ln1_g_ = make_param(ctx_, {D}, 0.0f, true, rng);
  ln1_b_ = make_param(ctx_, {D}, 0.0f, false, rng);
  wq_ = make_param(ctx_, {D, D}, w_limit, false, rng);
  bq_ = make_param(ctx_, {D}, 0.0f, false, rng);
  wk_ = make_param(ctx_, {D, D}, w_limit, false, rng);
  bk_ = make_param(ctx_, {D}, 0.0f, false, rng);
  wv_ = make_param(ctx_, {D, D}, w_limit, false, rng);
  bv_ = make_param(ctx_, {D}, 0.0f, false, rng);
  wo_ = make_param(ctx_, {D, D}, w_limit, false, rng);
  bo_ = make_param(ctx_, {D}, 0.0f, false, rng);
  ln2_g_ = make_param(ctx_, {D}, 0.0f, true, rng);
  ln2_b_ = make_param(ctx_, {D}, 0.0f, false, rng);
  w1_ = make_param(ctx_, {F, D}, std::sqrt(6.0f / static_cast<float>(D)), false, rng);
  b1_ = make_param(ctx_, {F}, 0.0f, false, rng);
  w2_ = make_param(ctx_, {D, F}, f_limit, false, rng);
  b2_ = make_param(ctx_, {D}, 0.0f, false, rng);
}

std::vector<Tensor> TransformerBlock::parameters() const {
  return {ln1_g_, ln1_b_, wq_, bq_, wk_, bk_, wv_, bv_, wo_, bo_,
          ln2_g_, ln2_b_, w1_, b1_, w2_, b2_};
}

Tensor TransformerBlock::forward(const Tensor& x) {
  const int B = cfg_.batch;
  const int T = cfg_.seq;
  const int D = cfg_.model;
  if (x.shape().size() != 2 || x.shape()[0] != static_cast<std::int64_t>(B) * T ||
      x.shape()[1] != D) {
    fail("transformer input must be [batch*seq, model]");
  }

  Tensor h = layer_norm(x, ln1_g_, ln1_b_);
  Tensor q = bias_add(matmul(h, wq_, false, true), bq_);
  Tensor k = bias_add(matmul(h, wk_, false, true), bk_);
  Tensor v = bias_add(matmul(h, wv_, false, true), bv_);

  Tensor q3 = reshape(q, {B, T, D});
  Tensor k3 = reshape(k, {B, T, D});
  Tensor v3 = reshape(v, {B, T, D});

  Tensor scores = bmm(q3, k3, true);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
  Tensor probs = softmax(scores, true, T, attn_scale);
  Tensor context3 = bmm(probs, v3, false);
  Tensor context2 = reshape(context3, {B * T, D});
  Tensor attn = bias_add(matmul(context2, wo_, false, true), bo_);
  Tensor x1 = add(x, attn);

  Tensor h2 = layer_norm(x1, ln2_g_, ln2_b_);
  Tensor f = gelu(bias_add(matmul(h2, w1_, false, true), b1_));
  Tensor ff = bias_add(matmul(f, w2_, false, true), b2_);
  return add(x1, ff);
}

// ---------------------------------------------------------------------------
// LoRA / QLoRA
// ---------------------------------------------------------------------------

Tensor quantize_int8(const Tensor& weight, Tensor* scales) {
  if (weight.dtype() != DType::Float32 || weight.shape().size() != 2) {
    fail("quantize_int8 expects a 2D float32 weight");
  }
  const int out = static_cast<int>(weight.shape()[0]);
  const int in = static_cast<int>(weight.shape()[1]);
  const std::vector<float> w = weight.to_float_vector();
  std::vector<std::int8_t> q(w.size());
  std::vector<float> s(out);
  for (int o = 0; o < out; ++o) {
    float maxabs = 0.0f;
    for (int i = 0; i < in; ++i) maxabs = std::max(maxabs, std::fabs(w[o * in + i]));
    s[o] = maxabs > 0.0f ? maxabs / 127.0f : 0.0f;
    const float inv = s[o] > 0.0f ? 1.0f / s[o] : 0.0f;
    for (int i = 0; i < in; ++i) {
      const long v = std::lround(w[o * in + i] * inv);
      q[o * in + i] = static_cast<std::int8_t>(std::max(-127L, std::min(127L, v)));
    }
  }
  if (scales) {
    *scales = tensor_from_host(weight.context_ptr(), {out}, DType::Float32, s.data());
  }
  return tensor_from_host(weight.context_ptr(), {out, in}, DType::Int8, q.data());
}

LoraLinear::LoraLinear(std::shared_ptr<Context> ctx, int in, int out, int rank, float alpha,
                       std::uint32_t seed)
    : ctx_(std::move(ctx)), in_(in), out_(out), rank_(rank), scale_(alpha / rank) {
  if (in <= 0 || out <= 0 || rank <= 0) fail("invalid LoRA dimensions");
  std::mt19937 rng(seed);
  const float limit = 1.0f / std::sqrt(static_cast<float>(in));
  std::uniform_real_distribution<float> dist(-limit, limit);
  std::vector<float> a(static_cast<std::size_t>(rank) * in);
  for (float& v : a) v = dist(rng);
  a_ = tensor_from_host(ctx_, {rank, in}, DType::Float32, a.data(), true);
  b_ = tensor_zeros(ctx_, {out, rank}, DType::Float32, true);
}

void LoraLinear::set_base(const Tensor& weight, const Tensor& bias) {
  if (weight.shape().size() != 2 || weight.shape()[0] != out_ || weight.shape()[1] != in_) {
    fail("LoRA base weight shape mismatch");
  }
  base_w_ = weight;
  base_w_.set_requires_grad(false);
  base_q_ = Tensor();
  base_scale_ = Tensor();
  bias_ = bias;
  if (bias_.valid()) bias_.set_requires_grad(false);
}

void LoraLinear::set_base_quantized(const Tensor& weight, const Tensor& bias) {
  if (weight.shape().size() != 2 || weight.shape()[0] != out_ || weight.shape()[1] != in_) {
    fail("LoRA base weight shape mismatch");
  }
  Tensor scales;
  base_q_ = quantize_int8(weight, &scales);
  base_scale_ = scales;
  base_w_ = Tensor();
  bias_ = bias;
  if (bias_.valid()) bias_.set_requires_grad(false);
}

Tensor LoraLinear::forward(const Tensor& x) {
  Tensor base;
  if (base_q_.valid()) {
    base = matmul_q8(x, base_q_, base_scale_);
  } else if (base_w_.valid()) {
    base = matmul(x, base_w_, false, true);
  } else {
    fail("LoraLinear base weights were not set");
  }
  Tensor ax = matmul(x, a_, false, true);
  Tensor delta = matmul(ax, b_, false, true);
  Tensor y = add(base, scale(delta, scale_));
  if (bias_.valid()) y = bias_add(y, bias_);
  return y;
}

}  // namespace owl
