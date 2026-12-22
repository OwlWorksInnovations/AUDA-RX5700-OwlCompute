#include "owl/capi.h"

#include "owl/nn.hpp"
#include "owl/ops.hpp"
#include "owl/qwen_layer.hpp"

#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct OwlContext {
  std::shared_ptr<owl::Context> ctx;
};

struct OwlTensor {
  owl::Tensor tensor;
};

struct OwlQwenLayer {
  std::unique_ptr<owl::QwenLayer> layer;
};

namespace {

thread_local std::string g_error;

void set_error(const std::exception& e) { g_error = e.what(); }
void set_error(const char* e) { g_error = e; }

OwlTensor* wrap(owl::Tensor t) {
  auto* out = new OwlTensor();
  out->tensor = std::move(t);
  return out;
}

OwlContext* wrap_context(std::shared_ptr<owl::Context> ctx) {
  auto* out = new OwlContext();
  out->ctx = std::move(ctx);
  return out;
}

bool check_tensor(const OwlTensor* t) {
  if (!t || !t->tensor.valid()) {
    set_error("null or invalid tensor");
    return false;
  }
  return true;
}

}  // namespace

extern "C" {

const char* owl_version(void) { return "0.1.0"; }

const char* owl_last_error(void) { return g_error.c_str(); }

OwlContext* owl_context_create(void) {
  try {
    g_error.clear();
    return wrap_context(owl::Context::create());
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void owl_context_destroy(OwlContext* ctx) { delete ctx; }

const char* owl_device_name(OwlContext* ctx) {
  if (!ctx) {
    set_error("null context");
    return "";
  }
  return ctx->ctx->info().name.c_str();
}

const char* owl_device_uuid(OwlContext* ctx) {
  if (!ctx) {
    set_error("null context");
    return "";
  }
  return ctx->ctx->info().uuid.c_str();
}

int owl_context_flush(OwlContext* ctx) {
  if (!ctx) {
    set_error("null context");
    return -1;
  }
  try {
    g_error.clear();
    ctx->ctx->flush();
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_context_submit(OwlContext* ctx) {
  if (!ctx) {
    set_error("null context");
    return -1;
  }
  try {
    g_error.clear();
    ctx->ctx->submit();
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

double owl_last_gpu_ms(OwlContext* ctx) {
  if (!ctx) {
    set_error("null context");
    return 0.0;
  }
  return ctx->ctx->last_gpu_ms();
}

OwlTensor* owl_tensor_create(OwlContext* ctx, const int64_t* shape, int ndim, int dtype,
                             int requires_grad) {
  if (!ctx || !shape || ndim <= 0) {
    set_error("invalid tensor arguments");
    return nullptr;
  }
  try {
    g_error.clear();
    std::vector<std::int64_t> s(shape, shape + ndim);
    return wrap(owl::make_tensor(ctx->ctx, std::move(s), static_cast<owl::DType>(dtype),
                                 requires_grad != 0));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_tensor_from_host(OwlContext* ctx, const int64_t* shape, int ndim, int dtype,
                                const void* data, int requires_grad) {
  if (!ctx || !shape || ndim <= 0) {
    set_error("invalid tensor arguments");
    return nullptr;
  }
  try {
    g_error.clear();
    std::vector<std::int64_t> s(shape, shape + ndim);
    return wrap(owl::tensor_from_host(ctx->ctx, std::move(s), static_cast<owl::DType>(dtype),
                                      data, requires_grad != 0));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_tensor_zeros(OwlContext* ctx, const int64_t* shape, int ndim, int dtype,
                            int requires_grad) {
  if (!ctx || !shape || ndim <= 0) {
    set_error("invalid tensor arguments");
    return nullptr;
  }
  try {
    g_error.clear();
    std::vector<std::int64_t> s(shape, shape + ndim);
    return wrap(owl::tensor_zeros(ctx->ctx, std::move(s), static_cast<owl::DType>(dtype),
                                  requires_grad != 0));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void owl_tensor_destroy(OwlTensor* t) { delete t; }

int owl_tensor_ndim(const OwlTensor* t) {
  if (!check_tensor(t)) return -1;
  return static_cast<int>(t->tensor.shape().size());
}

int owl_tensor_shape(const OwlTensor* t, int64_t* out, int max_dims) {
  if (!check_tensor(t) || !out || max_dims <= 0) return -1;
  const auto& s = t->tensor.shape();
  const int n = static_cast<int>(s.size());
  const int count = n < max_dims ? n : max_dims;
  for (int i = 0; i < count; ++i) out[i] = s[static_cast<std::size_t>(i)];
  return n;
}

int64_t owl_tensor_numel(const OwlTensor* t) {
  if (!check_tensor(t)) return -1;
  return static_cast<int64_t>(t->tensor.numel());
}

int owl_tensor_dtype(const OwlTensor* t) {
  if (!check_tensor(t)) return -1;
  return static_cast<int>(t->tensor.dtype());
}

int owl_tensor_requires_grad(const OwlTensor* t) {
  if (!check_tensor(t)) return 0;
  return t->tensor.requires_grad() ? 1 : 0;
}

int owl_tensor_upload(OwlTensor* t, const void* data, uint64_t bytes) {
  if (!check_tensor(t) || !data) {
    set_error("invalid upload arguments");
    return -1;
  }
  if (bytes > t->tensor.bytes()) {
    set_error("upload exceeds tensor size");
    return -1;
  }
  try {
    t->tensor.upload(data, static_cast<std::size_t>(bytes));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_tensor_download(const OwlTensor* t, void* data, uint64_t bytes) {
  if (!check_tensor(t) || !data) {
    set_error("invalid download arguments");
    return -1;
  }
  if (bytes > t->tensor.bytes()) {
    set_error("download exceeds tensor size");
    return -1;
  }
  try {
    t->tensor.download(data, static_cast<std::size_t>(bytes));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_tensor_zero_grad(OwlTensor* t) {
  if (!check_tensor(t)) return -1;
  try {
    t->tensor.zero_grad();
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_tensor_backward(OwlTensor* t) {
  if (!check_tensor(t)) return -1;
  try {
    t->tensor.backward();
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

OwlTensor* owl_tensor_grad(OwlTensor* t) {
  if (!check_tensor(t)) return nullptr;
  try {
    owl::Tensor g = t->tensor.grad();
    if (!g.valid()) return nullptr;
    return wrap(g);
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

int owl_tensor_fill(OwlTensor* t, float value) {
  if (!check_tensor(t)) return -1;
  try {
    owl::fill_(t->tensor, value);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

OwlTensor* owl_matmul(OwlTensor* a, OwlTensor* b, int trans_a, int trans_b) {
  if (!check_tensor(a) || !check_tensor(b)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::matmul(a->tensor, b->tensor, trans_a != 0, trans_b != 0));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_bias_add(OwlTensor* x, OwlTensor* bias) {
  if (!check_tensor(x) || !check_tensor(bias)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::bias_add(x->tensor, bias->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_bias_relu(OwlTensor* x, OwlTensor* bias) {
  if (!check_tensor(x) || !check_tensor(bias)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::bias_relu(x->tensor, bias->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_relu(OwlTensor* x) {
  if (!check_tensor(x)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::relu(x->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_sum_rows(OwlTensor* x) {
  if (!check_tensor(x)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::sum_rows(x->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_add(OwlTensor* a, OwlTensor* b) {
  if (!check_tensor(a) || !check_tensor(b)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::add(a->tensor, b->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_mul(OwlTensor* a, OwlTensor* b) {
  if (!check_tensor(a) || !check_tensor(b)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::mul(a->tensor, b->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_scale(OwlTensor* x, float factor) {
  if (!check_tensor(x)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::scale(x->tensor, factor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_bmm(OwlTensor* a, OwlTensor* b, int trans_b) {
  if (!check_tensor(a) || !check_tensor(b)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::bmm(a->tensor, b->tensor, trans_b != 0));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_softmax(OwlTensor* x, int causal, int seq, float scale) {
  if (!check_tensor(x)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::softmax(x->tensor, causal != 0, seq, scale));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_layer_norm(OwlTensor* x, OwlTensor* gamma, OwlTensor* beta, float eps) {
  if (!check_tensor(x) || !check_tensor(gamma) || !check_tensor(beta)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::layer_norm(x->tensor, gamma->tensor, beta->tensor, eps));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_gelu(OwlTensor* x) {
  if (!check_tensor(x)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::gelu(x->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_reshape(OwlTensor* x, const int64_t* shape, int ndim) {
  if (!check_tensor(x) || !shape || ndim <= 0) {
    set_error("invalid reshape arguments");
    return nullptr;
  }
  try {
    g_error.clear();
    std::vector<std::int64_t> s(shape, shape + ndim);
    return wrap(owl::reshape(x->tensor, std::move(s)));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_cast(OwlTensor* x, int dtype) {
  if (!check_tensor(x)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::cast(x->tensor, static_cast<owl::DType>(dtype)));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_matmul_q8(OwlTensor* a, OwlTensor* wq, OwlTensor* scales) {
  if (!check_tensor(a) || !check_tensor(wq) || !check_tensor(scales)) return nullptr;
  try {
    g_error.clear();
    return wrap(owl::matmul_q8(a->tensor, wq->tensor, scales->tensor));
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

int owl_tensor_set_requires_grad(OwlTensor* t, int requires_grad) {
  if (!check_tensor(t)) return -1;
  try {
    t->tensor.set_requires_grad(requires_grad != 0);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

OwlTensor* owl_cross_entropy(OwlTensor* logits, OwlTensor* labels, OwlTensor** dlogits) {
  if (!check_tensor(logits) || !check_tensor(labels)) return nullptr;
  try {
    g_error.clear();
    owl::Tensor d;
    owl::Tensor loss = owl::cross_entropy(logits->tensor, labels->tensor, dlogits ? &d : nullptr);
    if (dlogits) {
      *dlogits = d.valid() ? wrap(d) : nullptr;
    }
    return wrap(loss);
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

int owl_sgd_step(OwlTensor* param, OwlTensor* grad, float lr, float weight_decay) {
  if (!check_tensor(param) || !check_tensor(grad)) return -1;
  try {
    owl::sgd_step(param->tensor, grad->tensor, lr, weight_decay);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_adam_step(OwlTensor* param, OwlTensor* grad, OwlTensor* m, OwlTensor* v, int step,
                  float lr, float beta1, float beta2, float eps, float weight_decay,
                  float gscale) {
  if (!check_tensor(param) || !check_tensor(grad) || !check_tensor(m) || !check_tensor(v)) {
    return -1;
  }
  try {
    owl::adam_step(param->tensor, grad->tensor, m->tensor, v->tensor, step, lr, beta1, beta2, eps,
                   weight_decay, gscale);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_sum_squares(OwlTensor** ts, int n, float* out) {
  if (!ts || n <= 0 || !out) return -1;
  std::vector<owl::Tensor> v;
  v.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    if (!check_tensor(ts[i])) return -1;
    v.push_back(ts[i]->tensor);
  }
  try {
    *out = owl::sum_squares(v);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_set_matmul_variant(const char* name) {
  if (!name) {
    set_error("null matmul variant");
    return -1;
  }
  try {
    owl::set_matmul_variant(name);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

const char* owl_matmul_variant(void) {
  static thread_local std::string value;
  value = owl::matmul_variant();
  return value.c_str();
}

int owl_set_matmul_precision(const char* name) {
  if (!name) {
    set_error("null matmul precision");
    return -1;
  }
  try {
    owl::set_matmul_precision(name);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

const char* owl_matmul_precision(void) {
  static thread_local std::string value;
  value = owl::matmul_precision();
  return value.c_str();
}

int owl_set_fp16_weight_cache(int enabled) {
  owl::set_fp16_weight_cache(enabled != 0);
  return 0;
}

int owl_set_fp16_grad_scale(float scale) {
  try {
    owl::set_fp16_grad_scale(scale);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

}  // extern "C"

#define OWL_CAPI_TRY(check, expr)          if (!(check)) return nullptr;            try {                                      g_error.clear();                         return wrap(expr);                     } catch (const std::exception& e) {        set_error(e);                            return nullptr;                        }

OwlTensor* owl_cross_entropy_masked(OwlTensor* logits, OwlTensor* labels, int valid_count) {
  OWL_CAPI_TRY(check_tensor(logits) && check_tensor(labels),
               owl::cross_entropy_masked(logits->tensor, labels->tensor, valid_count));
}
OwlTensor* owl_rms_norm(OwlTensor* x, OwlTensor* gamma, float eps) {
  OWL_CAPI_TRY(check_tensor(x) && check_tensor(gamma), owl::rms_norm(x->tensor, gamma->tensor, eps));
}
OwlTensor* owl_rope(OwlTensor* x, int heads, int head_dim, int seq, float theta) {
  OWL_CAPI_TRY(check_tensor(x), owl::rope(x->tensor, heads, head_dim, seq, theta));
}
OwlTensor* owl_silu_mul(OwlTensor* g, OwlTensor* u) {
  OWL_CAPI_TRY(check_tensor(g) && check_tensor(u), owl::silu_mul(g->tensor, u->tensor));
}
OwlTensor* owl_heads_split(OwlTensor* x, int batch, int seq, int heads, int head_dim, int rep) {
  OWL_CAPI_TRY(check_tensor(x), owl::heads_split(x->tensor, batch, seq, heads, head_dim, rep));
}
OwlTensor* owl_lora_linear(OwlTensor* x, OwlTensor* w16, OwlTensor* bias, OwlTensor* a,
                           OwlTensor* b, float scale, int flags) {
  OWL_CAPI_TRY(check_tensor(x) && check_tensor(w16) && check_tensor(a) && check_tensor(b),
               owl::lora_linear(x->tensor, w16->tensor, bias ? &bias->tensor : nullptr,
                                a->tensor, b->tensor, scale, (flags & 1) != 0));
}

OwlTensor* owl_gather_rows(OwlTensor* x, OwlTensor* idx) {
  OWL_CAPI_TRY(check_tensor(x) && check_tensor(idx), owl::gather_rows(x->tensor, idx->tensor));
}

OwlQwenLayer* owl_qlayer_create(int hidden, int ffn, int heads, int kv_heads, float eps,
                                float theta, float lora_scale, OwlTensor* const* tensors) {
  if (!tensors) {
    set_error("owl_qlayer_create: null tensor list");
    return nullptr;
  }
  for (int i = 0; i < 15; ++i)
    if (!check_tensor(tensors[i])) return nullptr;
  try {
    g_error.clear();
    owl::QwenLayerWeights w;
    owl::Tensor* slots[15] = {&w.ln1,  &w.ln2,        &w.w_qkv, &w.b_qkv, &w.w_o,
                              &w.w_gu, &w.w_d,        &w.a_qkv, &w.b_qkv_lora, &w.a_o,
                              &w.b_o,  &w.a_gu,       &w.b_gu,  &w.a_d,   &w.b_d};
    for (int i = 0; i < 15; ++i) *slots[i] = tensors[i]->tensor;
    auto* out = new OwlQwenLayer();
    out->layer = std::make_unique<owl::QwenLayer>(hidden, ffn, heads, kv_heads, eps, theta,
                                                  lora_scale, std::move(w));
    return out;
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void owl_qlayer_destroy(OwlQwenLayer* layer) { delete layer; }

namespace {
owl::RowLayout row_layout(OwlTensor* t, const int* o) {
  owl::RowLayout lay;
  lay.data = t->tensor;
  lay.M = o[0];
  lay.pos_off = o[1];
  lay.kend_off = o[2];
  lay.qptr_off = o[3];
  lay.qlist_off = o[4];
  lay.kptr_off = o[5];
  lay.klist_off = o[6];
  return lay;
}
}  // namespace

OwlTensor* owl_qlayer_forward(OwlQwenLayer* layer, OwlTensor* h, OwlTensor* layout,
                              const int* offsets, int store) {
  OWL_CAPI_TRY(layer && layer->layer && offsets && check_tensor(h) && check_tensor(layout),
               layer->layer->forward(h->tensor, row_layout(layout, offsets), store));
}

OwlTensor* owl_qlayer_forward_kv(OwlQwenLayer* layer, OwlTensor* h, OwlTensor* k_cache,
                                 OwlTensor* v_cache, int pos0) {
  OWL_CAPI_TRY(layer && layer->layer && check_tensor(h) && check_tensor(k_cache) &&
                   check_tensor(v_cache),
               layer->layer->forward_kv(h->tensor, k_cache->tensor, v_cache->tensor, pos0));
}

int owl_qlayer_backward(OwlQwenLayer* layer, OwlTensor* h, OwlTensor* dh_out, OwlTensor* layout,
                        const int* offsets, int need_dx, OwlTensor** dx) {
  if (dx) *dx = nullptr;
  if (!layer || !layer->layer || !offsets || !check_tensor(h) || !check_tensor(dh_out) ||
      !check_tensor(layout))
    return -1;
  try {
    g_error.clear();
    owl::Tensor d = layer->layer->backward(h->tensor, dh_out->tensor,
                                           row_layout(layout, offsets), need_dx != 0);
    if (need_dx && dx) *dx = wrap(std::move(d));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_qlayer_drop(OwlQwenLayer* layer) {
  if (!layer || !layer->layer) return -1;
  layer->layer->drop();
  return 0;
}

OwlTensor* owl_slice_rows(OwlTensor* x, int64_t start, int64_t count) {
  OWL_CAPI_TRY(check_tensor(x), owl::slice_rows(x->tensor, start, count));
}

OwlTensor* owl_heads_merge(OwlTensor* x, int batch, int seq, int heads, int head_dim) {
  OWL_CAPI_TRY(check_tensor(x), owl::heads_merge(x->tensor, batch, seq, heads, head_dim));
}
OwlTensor* owl_embedding(OwlTensor* table, OwlTensor* ids) {
  OWL_CAPI_TRY(check_tensor(table) && check_tensor(ids), owl::embedding(table->tensor, ids->tensor));
}

int owl_tensor_backward_seed(OwlTensor* t, OwlTensor* seed) {
  if (!check_tensor(t) || !check_tensor(seed)) return -1;
  try {
    if (t->tensor.shape() != seed->tensor.shape()) throw std::runtime_error("backward seed shape mismatch");
    t->tensor.backward(seed->tensor);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

OwlTensor* owl_tensor_detach(OwlTensor* t, int requires_grad) {
  if (!check_tensor(t)) return nullptr;
  try {
    owl::Tensor d = t->tensor.detached();
    d.set_requires_grad(requires_grad != 0);
    return wrap(d);
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

OwlTensor* owl_lora_add(OwlTensor* y, OwlTensor* ax, OwlTensor* b, float scale) {
  OWL_CAPI_TRY(check_tensor(y) && check_tensor(ax) && check_tensor(b),
               owl::lora_add(y->tensor, ax->tensor, b->tensor, scale));
}

int owl_context_reset_profile(OwlContext* ctx) {
  if (!ctx || !ctx->ctx) return -1;
  ctx->ctx->reset_profile();
  return 0;
}

int owl_debug_dispatch(OwlContext* ctx, const char* shader, OwlTensor** ts, int n,
                       const void* push, int push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
  if (!ctx || !shader || n < 0 || (n > 0 && !ts) || push_size < 0 || push_size > 256) return -1;
  try {
    std::vector<const owl::Buffer*> bufs;
    for (int i = 0; i < n; ++i) {
      if (!check_tensor(ts[i])) return -1;
      bufs.push_back(ts[i]->tensor.buffer().get());
    }
    ctx->ctx->dispatch(shader, bufs, push, static_cast<std::uint32_t>(push_size), gx, gy, gz);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_context_memory(OwlContext* ctx, uint64_t* allocated, uint64_t* pooled) {
  if (!ctx || !ctx->ctx) return -1;
  if (allocated) *allocated = ctx->ctx->allocated_bytes();
  if (pooled) *pooled = ctx->ctx->pooled_bytes();
  return 0;
}

int owl_context_trim(OwlContext* ctx, uint64_t keep_bytes) {
  if (!ctx || !ctx->ctx) return -1;
  try {
    ctx->ctx->flush();
    ctx->ctx->trim_pool(keep_bytes);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

OwlTensor* owl_matmul_gguf(OwlTensor* a, OwlTensor* w, int64_t N, int64_t K, int ggml_type,
                           OwlTensor* bias) {
  OWL_CAPI_TRY(check_tensor(a) && check_tensor(w),
               owl::matmul_gguf(a->tensor, w->tensor, N, K, ggml_type,
                                bias ? &bias->tensor : nullptr));
}

OwlTensor* owl_conv1d_silu(OwlTensor* x, OwlTensor* w, OwlTensor* state) {
  OWL_CAPI_TRY(check_tensor(x) && check_tensor(w) && check_tensor(state),
               owl::conv1d_silu_(x->tensor, w->tensor, state->tensor));
}
OwlTensor* owl_deltanet(OwlTensor* qkv, OwlTensor* alpha, OwlTensor* beta, OwlTensor* a_param,
                        OwlTensor* dt_bias, OwlTensor* state, int nk, int nv) {
  OWL_CAPI_TRY(check_tensor(qkv) && check_tensor(alpha) && check_tensor(beta) &&
                   check_tensor(a_param) && check_tensor(dt_bias) && check_tensor(state),
               owl::deltanet_(qkv->tensor, alpha->tensor, beta->tensor, a_param->tensor,
                              dt_bias->tensor, state->tensor, nk, nv));
}
OwlTensor* owl_qgate_split(OwlTensor* qg, int heads, int head_dim, OwlTensor** gate_out) {
  if (!check_tensor(qg) || !gate_out) return nullptr;
  try {
    g_error.clear();
    auto qg_pair = owl::qgate_split(qg->tensor, heads, head_dim);
    *gate_out = wrap(qg_pair.second);
    return wrap(qg_pair.first);
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}
int owl_gated_rmsnorm(OwlTensor* x, OwlTensor* z, OwlTensor* w, float eps) {
  if (!check_tensor(x) || !check_tensor(z) || !check_tensor(w)) return -1;
  try {
    g_error.clear();
    owl::gated_rmsnorm_(x->tensor, z->tensor, w->tensor, eps);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}
int owl_sigmoid_mul(OwlTensor* x, OwlTensor* g) {
  if (!check_tensor(x) || !check_tensor(g)) return -1;
  try {
    g_error.clear();
    owl::sigmoid_mul_(x->tensor, g->tensor);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_rope_pos(OwlTensor* x, int heads, int head_dim, int pos0, float theta, int mode,
                 int rot_dim) {
  if (!check_tensor(x)) return -1;
  try {
    g_error.clear();
    owl::rope_pos_(x->tensor, heads, head_dim, pos0, theta, mode, rot_dim);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_kv_cache_write(OwlTensor* k, OwlTensor* v, OwlTensor* k_cache, OwlTensor* v_cache,
                       int pos0) {
  if (!check_tensor(k) || !check_tensor(v) || !check_tensor(k_cache) || !check_tensor(v_cache))
    return -1;
  try {
    g_error.clear();
    owl::kv_cache_write_(k->tensor, v->tensor, k_cache->tensor, v_cache->tensor, pos0);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

OwlTensor* owl_attn_kv(OwlTensor* q, OwlTensor* k_cache, OwlTensor* v_cache, int heads,
                       int kv_heads, int head_dim, int pos0, float scale) {
  OWL_CAPI_TRY(check_tensor(q) && check_tensor(k_cache) && check_tensor(v_cache),
               owl::attn_kv(q->tensor, k_cache->tensor, v_cache->tensor, heads, kv_heads, head_dim,
                            pos0, scale));
}

OwlTensor* owl_conv2d(OwlTensor* x, OwlTensor* w, OwlTensor* bias, int stride, int pad, int groups,
                      int act) {
  OWL_CAPI_TRY(check_tensor(x) && check_tensor(w),
               owl::conv2d(x->tensor, w->tensor, bias ? &bias->tensor : nullptr, stride, pad,
                           groups, act));
}

OwlTensor* owl_maxpool2d(OwlTensor* x, int k, int stride, int pad) {
  OWL_CAPI_TRY(check_tensor(x), owl::maxpool2d(x->tensor, k, stride, pad));
}

OwlTensor* owl_upsample2d(OwlTensor* x, int scale) {
  OWL_CAPI_TRY(check_tensor(x), owl::upsample2d(x->tensor, scale));
}

OwlTensor* owl_concat_ch(OwlTensor* a, OwlTensor* b) {
  OWL_CAPI_TRY(check_tensor(a) && check_tensor(b), owl::concat_ch(a->tensor, b->tensor));
}

struct LoraOverlay {
  owl::Tensor a, b;
  int r = 0;
  float scale = 0.0f;
  bool valid() const { return r > 0 && a.valid() && b.valid(); }
};

struct OwlGGUFRunner {
  std::shared_ptr<owl::Context> ctx;
  int n_layers = 0, hidden = 0, ffn = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
  float eps = 1e-6f, theta = 10000.0f, scale = 1.0f;
  int rope_mode = 0;
  owl::Tensor emb_w, final_norm, lm_head_w;
  int emb_type = 0, lm_head_type = 0;

  struct Layer {
    owl::Tensor ln1, ln2, wq, bq, wk, bk, wv, bv, wo, bo, wgate, wup, wdown, kc, vc;
    owl::Tensor q_norm, k_norm;
    int tq = 0, tk = 0, tv = 0, to = 0, tgate = 0, tup = 0, tdown = 0;
    LoraOverlay lora[7];
  };
  std::vector<Layer> layers;

  // Pre-allocated M=1 scratch buffers (reused across all layers & tokens)
  owl::Tensor h, xn, xn_f16, q, k, v, att, att_f16, att_part_o, att_part_ml;
  owl::Tensor wo_out, gate, up, f, f_f16, down_out, logits, pval, lora_tmp;
  std::shared_ptr<owl::Buffer> pidx_host;
  std::shared_ptr<owl::Buffer> out_ids_host;
};

namespace {
const char* gguf_shader_name(int gtype) {
  if (gtype == 1) return "matmul_f16_vec";
  if (gtype == 8) return "matmul_q8_0";
  if (gtype == 12) return "matmul_q4k";
  if (gtype == 13) return "matmul_q5k";
  if (gtype == 14) return "matmul_q6k";
  return nullptr;
}
void dispatch_gguf_mv(owl::Context& ctx, const owl::Tensor& a, const owl::Tensor& w,
                      const owl::Tensor& out, const owl::Tensor& bias, int N, int K, int gtype,
                      const owl::Tensor* a_f16 = nullptr) {
  const char* sh = gguf_shader_name(gtype);
  if (!sh) throw std::runtime_error("unsupported ggml_type in GGUFRunner");
  int cols_per_wg = 8;
  const owl::Buffer* abuf = a.buffer().get();
  if (gtype == 12) {
    if (a_f16 && a_f16->valid()) {
      sh = ((K % 1024) == 0) ? "matmul_q4k_f16a_v4" : "matmul_q4k_f16a";
      abuf = a_f16->buffer().get();
      cols_per_wg = 4;
    } else if (N <= 2048 && K >= 4096) {
      sh = "matmul_q4k_v4";
      cols_per_wg = 2;
    } else {
      cols_per_wg = 4;
    }
  } else if (gtype == 14) {
    if (N >= 2048 && a_f16 && a_f16->valid()) {
      sh = "matmul_q6k_wide_f16a";
      abuf = a_f16->buffer().get();
      cols_per_wg = 2;
    } else {
      sh = (N >= 2048) ? "matmul_q6k_wide" : "matmul_q6k";
      cols_per_wg = 4;
    }
  } else if (gtype == 13) {
    if (a_f16 && a_f16->valid()) {
      sh = ((K % 1024) == 0) ? "matmul_q5k_f16a_v4" : "matmul_q5k_f16a";
      abuf = a_f16->buffer().get();
    } else {
      sh = "matmul_q5k";
    }
    cols_per_wg = 4;
  }
  struct Push { int M, N, K, has_bias; } pc{1, N, K, bias.valid() ? 1 : 0};
  const owl::Buffer* bbuf = bias.valid() ? bias.buffer().get() : abuf;
  // Only binding 2 (out) is written; read-only weights/inputs stay clean so Q/K/V overlap.
  ctx.dispatch(sh, {abuf, w.buffer().get(), out.buffer().get(), bbuf}, &pc,
               sizeof(pc), static_cast<std::uint32_t>((N + cols_per_wg - 1) / cols_per_wg),
               1u, 1u, 1u << 2);
}

void dispatch_lora_decode(owl::Context& ctx, const owl::Tensor& x, const owl::Tensor& out,
                          const LoraOverlay& lora, const owl::Tensor& tmp, int N, int K) {
  if (!lora.valid()) return;
  struct APush { int M, K, R; } ap{1, K, lora.r};
  ctx.dispatch("lora_vec_a", {x.buffer().get(), lora.a.buffer().get(), tmp.buffer().get()}, &ap,
               sizeof(ap), static_cast<std::uint32_t>(lora.r), 1u, 1u, 1u << 2);
  struct BPush { int M, N, R; float scale; } bp{1, N, lora.r, lora.scale};
  ctx.dispatch("lora_vec_b_add", {tmp.buffer().get(), lora.b.buffer().get(), out.buffer().get()},
               &bp, sizeof(bp), static_cast<std::uint32_t>((N + 255) / 256), 1u, 1u, 1u << 2);
}

owl::Tensor apply_lora_prefill(const owl::Tensor& x, const owl::Tensor& y,
                               const LoraOverlay& lora) {
  if (!lora.valid()) return y;
  return owl::lora_add(y, owl::matmul(x, lora.a, false, true), lora.b, lora.scale);
}

void argmax_rows_to_host(owl::Context& ctx, const owl::Tensor& logits, int K, int vocab,
                         const owl::Tensor& pval, const std::shared_ptr<owl::Buffer>& pidx_host,
                         const std::shared_ptr<owl::Buffer>& out_ids_host, int* out_ids) {
  struct ArgPush { int n, stage, out_slot; };
  for (int t = 0; t < K; ++t) {
    owl::Tensor row = (K > 1) ? owl::slice_rows(logits, t, 1) : logits;
    ArgPush a0{vocab, 0, -1};
    ctx.dispatch("argmax",
                 {row.buffer().get(), pval.buffer().get(), pidx_host.get(), out_ids_host.get()},
                 &a0, sizeof(a0), 256u, 1u, 1u, (1u << 1) | (1u << 2));
    ArgPush a1{256, 1, t};
    ctx.dispatch("argmax",
                 {row.buffer().get(), pval.buffer().get(), pidx_host.get(), out_ids_host.get()},
                 &a1, sizeof(a1), 1u, 1u, 1u, (1u << 1) | (1u << 2) | (1u << 3));
  }
  ctx.download(*out_ids_host, out_ids, static_cast<std::size_t>(K) * sizeof(int));
}
}  // namespace

OwlGGUFRunner* owl_gguf_runner_create(OwlContext* ctx, int n_layers, int hidden, int ffn,
                                      int heads, int kv_heads, int head_dim, int vocab,
                                      float eps, float theta, int rope_mode,
                                      OwlTensor* emb_w, int emb_type,
                                      OwlTensor* final_norm, OwlTensor* lm_head_w,
                                      int lm_head_type) {
  if (!ctx || !ctx->ctx || !check_tensor(emb_w) || !check_tensor(final_norm) ||
      !check_tensor(lm_head_w))
    return nullptr;
  try {
    auto* r = new OwlGGUFRunner();
    r->ctx = ctx->ctx;
    r->n_layers = n_layers;
    r->hidden = hidden;
    r->ffn = ffn;
    r->heads = heads;
    r->kv_heads = kv_heads;
    r->head_dim = head_dim;
    r->vocab = vocab;
    r->eps = eps;
    r->theta = theta;
    r->scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    r->rope_mode = rope_mode;
    r->emb_w = emb_w->tensor;
    r->emb_type = emb_type;
    r->final_norm = final_norm->tensor;
    r->lm_head_w = lm_head_w->tensor;
    r->lm_head_type = lm_head_type;
    r->layers.resize(static_cast<std::size_t>(n_layers));

    auto mk = [&](std::vector<std::int64_t> sh, owl::DType dt = owl::DType::Float32) {
      return owl::tensor_zeros(r->ctx, std::move(sh), dt, false);
    };
    r->h = mk({1, hidden});
    r->xn = mk({1, hidden});
    r->xn_f16 = mk({1, hidden}, owl::DType::Float16);
    r->q = mk({1, heads * head_dim});
    r->k = mk({1, kv_heads * head_dim});
    r->v = mk({1, kv_heads * head_dim});
    r->att = mk({1, heads * head_dim});
    r->att_f16 = mk({1, heads * head_dim}, owl::DType::Float16);
    r->att_part_o = mk({4, heads * head_dim});
    r->att_part_ml = mk({4, heads * 2});
    r->wo_out = mk({1, hidden});
    r->gate = mk({1, ffn});
    r->up = mk({1, ffn});
    r->f = mk({1, ffn});
    r->f_f16 = mk({1, ffn}, owl::DType::Float16);
    r->down_out = mk({4, hidden});
    r->logits = mk({1, vocab});
    r->pval = mk({256});
    r->lora_tmp = mk({1, 256});
    r->pidx_host = r->ctx->create_buffer(256 * sizeof(int), /*prefer_device_local=*/false);
    r->out_ids_host = r->ctx->create_buffer(1024 * sizeof(int), /*prefer_device_local=*/false);
    return r;
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void owl_gguf_runner_destroy(OwlGGUFRunner* r) { delete r; }

int owl_gguf_runner_set_layer(OwlGGUFRunner* r, int idx, OwlTensor* const* tensors,
                              const int* types) {
  if (!r || idx < 0 || idx >= r->n_layers || !tensors || !types) return -1;
  auto& L = r->layers[static_cast<std::size_t>(idx)];
  auto get = [&](int i) { return tensors[i] ? tensors[i]->tensor : owl::Tensor(); };
  L.ln1 = get(0);  L.ln2 = get(1);
  L.wq = get(2);   L.bq = get(3);
  L.wk = get(4);   L.bk = get(5);
  L.wv = get(6);   L.bv = get(7);
  L.wo = get(8);   L.bo = get(9);
  L.wgate = get(10); L.wup = get(11); L.wdown = get(12);
  L.kc = get(13);  L.vc = get(14);
  L.q_norm = get(15); L.k_norm = get(16);
  L.tq = types[0]; L.tk = types[1]; L.tv = types[2]; L.to = types[3];
  L.tgate = types[4]; L.tup = types[5]; L.tdown = types[6];
  return 0;
}

int owl_gguf_runner_set_lora(OwlGGUFRunner* r, int layer_idx, int slot, OwlTensor* lora_a,
                             OwlTensor* lora_b, float scale) {
  if (!r || layer_idx < 0 || layer_idx >= r->n_layers || slot < 0 || slot >= 7) return -1;
  auto& ov = r->layers[static_cast<std::size_t>(layer_idx)].lora[slot];
  if (!lora_a || !lora_b) {
    ov = LoraOverlay{};
    return 0;
  }
  if (!check_tensor(lora_a) || !check_tensor(lora_b)) return -1;
  const int rank = static_cast<int>(lora_a->tensor.shape()[0]);
  if (rank > r->lora_tmp.numel()) {
    r->lora_tmp = owl::tensor_zeros(r->ctx, {1, rank}, owl::DType::Float32, false);
  }
  ov.a = lora_a->tensor;
  ov.b = lora_b->tensor;
  ov.r = rank;
  ov.scale = scale;
  return 0;
}

namespace {
void record_decode_step(OwlGGUFRunner* r, int token_id, int tok_slot, int pos0, int out_slot) {
  auto& ctx = *r->ctx;
  const int H = r->hidden, F = r->ffn, nH = r->heads, nKV = r->kv_heads, D = r->head_dim;
  const int q_cols = nH * D, kv_cols = nKV * D;

  // 1. GPU Embedding lookup (Q4_K or F16 directly in VRAM; optionally chained from out_ids_host[tok_slot]!)
  if (r->emb_type == 12) {
    struct EmbPush { int token_id, H, tok_slot; } ep{token_id, H, tok_slot};
    ctx.dispatch("embedding_q4k",
                 {r->emb_w.buffer().get(), r->h.buffer().get(), r->out_ids_host.get()}, &ep,
                 sizeof(ep), static_cast<std::uint32_t>(H / 256), 1u, 1u, 1u << 1);
  } else if (r->emb_type == 1) {
    struct EmbPush { int token_id, H, tok_slot; } ep{token_id, H, tok_slot};
    ctx.dispatch("embedding_f16_slot",
                 {r->emb_w.buffer().get(), r->h.buffer().get(), r->out_ids_host.get()}, &ep,
                 sizeof(ep), static_cast<std::uint32_t>(((H / 2) + 255) / 256), 1u, 1u, 1u << 1);
  } else {
    throw std::runtime_error("owl_gguf_decode_greedy supports Q4_K and F16 embeddings");
  }

  // 2. Initial RMSNorm for layer 0 (writes both xn fp32 and pre-swizzled xn_f16)
  struct AddRmsPush { int rows, cols; float eps; int has_res; };
  {
    AddRmsPush rp{1, H, r->eps, 0};
    ctx.dispatch("add_rmsnorm",
                 {r->h.buffer().get(), r->h.buffer().get(), r->layers[0].ln1.buffer().get(),
                  r->xn.buffer().get(), r->xn_f16.buffer().get()},
                 &rp, sizeof(rp), 1u, 1u, 1u, (1u << 3) | (1u << 4));
  }

  // 3. All transformer layers
  for (int i = 0; i < r->n_layers; ++i) {
    const auto& L = r->layers[static_cast<std::size_t>(i)];
    if (L.tq == 12 && L.tk == 12 && (q_cols % 4) == 0 && (kv_cols % 4) == 0) {
      const bool fuse_v = (L.tv == 12);
      const int nv = fuse_v ? kv_cols : 0;
      struct QkvPush { int Nq, Nk, Nv, K, has_bq, has_bk, has_bv; };
      QkvPush qp{q_cols, kv_cols, nv, H, L.bq.valid() ? 1 : 0, L.bk.valid() ? 1 : 0,
                 (fuse_v && L.bv.valid()) ? 1 : 0};
      const owl::Buffer* abuf = r->xn_f16.buffer().get();
      const owl::Buffer* wvb = fuse_v ? L.wv.buffer().get() : L.wk.buffer().get();
      const owl::Buffer* bqb = L.bq.valid() ? L.bq.buffer().get() : abuf;
      const owl::Buffer* bkb = L.bk.valid() ? L.bk.buffer().get() : abuf;
      const owl::Buffer* bvb = (fuse_v && L.bv.valid()) ? L.bv.buffer().get() : abuf;
      const std::uint32_t wmask = (1u << 7) | (1u << 8) | (fuse_v ? (1u << 9) : 0u);
      ctx.dispatch("matmul_q4k_qkv_f16a",
                   {abuf, L.wq.buffer().get(), L.wk.buffer().get(), wvb, bqb, bkb, bvb,
                    r->q.buffer().get(), r->k.buffer().get(), r->v.buffer().get()},
                   &qp, sizeof(qp), static_cast<std::uint32_t>((q_cols + kv_cols + nv + 3) / 4),
                   1u, 1u, wmask);
      if (!fuse_v) {
        dispatch_gguf_mv(ctx, r->xn, L.wv, r->v, L.bv, kv_cols, H, L.tv, &r->xn_f16);
      }
    } else {
      dispatch_gguf_mv(ctx, r->xn, L.wq, r->q, L.bq, q_cols, H, L.tq, &r->xn_f16);
      dispatch_gguf_mv(ctx, r->xn, L.wk, r->k, L.bk, kv_cols, H, L.tk, &r->xn_f16);
      dispatch_gguf_mv(ctx, r->xn, L.wv, r->v, L.bv, kv_cols, H, L.tv, &r->xn_f16);
    }
    dispatch_lora_decode(ctx, r->xn, r->q, L.lora[0], r->lora_tmp, q_cols, H);
    dispatch_lora_decode(ctx, r->xn, r->k, L.lora[1], r->lora_tmp, kv_cols, H);
    dispatch_lora_decode(ctx, r->xn, r->v, L.lora[2], r->lora_tmp, kv_cols, H);

    if (L.q_norm.valid() && L.k_norm.valid()) {
      struct QkNormPush { int T, H, kv_heads, D; float eps; } qnp{1, nH, nKV, D, r->eps};
      ctx.dispatch("qk_norm_inplace",
                   {r->q.buffer().get(), r->k.buffer().get(), L.q_norm.buffer().get(),
                    L.k_norm.buffer().get()},
                   &qnp, sizeof(qnp), static_cast<std::uint32_t>(nH + nKV), 1u, 1u,
                   (1u << 0) | (1u << 1));
    }

    struct RopeKvPush { int H, kv_heads, dim, pos0; float theta; int mode; };
    RopeKvPush rkp{nH, nKV, D, pos0, r->theta, r->rope_mode};
    ctx.dispatch("rope_kv_write",
                 {r->q.buffer().get(), r->k.buffer().get(), r->v.buffer().get(),
                  L.kc.buffer().get(), L.vc.buffer().get()},
                 &rkp, sizeof(rkp),
                 static_cast<std::uint32_t>(((nH + nKV) * (D / 2) + 255) / 256), 1u, 1u,
                 (1u << 0) | (1u << 3) | (1u << 4));

    const owl::Tensor* att_f16_ptr = nullptr;
    if (D == 128 && pos0 >= 63) {
      constexpr int S = 4;
      struct SplitPush { int H, kv_heads, pos0, S; float scale; } sp{nH, nKV, pos0, S, r->scale};
      ctx.dispatch("attn_kv_split",
                   {r->q.buffer().get(), L.kc.buffer().get(), L.vc.buffer().get(),
                    r->att_part_o.buffer().get(), r->att_part_ml.buffer().get()},
                   &sp, sizeof(sp), static_cast<std::uint32_t>(S), static_cast<std::uint32_t>(nH),
                   1u, (1u << 3) | (1u << 4));
      struct RedPush { int H, S; } redp{nH, S};
      ctx.dispatch("attn_kv_reduce",
                   {r->att_part_o.buffer().get(), r->att_part_ml.buffer().get(),
                    r->att.buffer().get(), r->att_f16.buffer().get()},
                   &redp, sizeof(redp), 1u, static_cast<std::uint32_t>(nH), 1u,
                   (1u << 2) | (1u << 3));
      att_f16_ptr = &r->att_f16;
    } else {
      struct AttnPush { int T, H, kv_heads, D, pos0; float scale; } ap{1, nH, nKV, D, pos0, r->scale};
      ctx.dispatch("attn_kv",
                   {r->q.buffer().get(), L.kc.buffer().get(), L.vc.buffer().get(),
                    r->att.buffer().get()},
                   &ap, sizeof(ap), 1u, static_cast<std::uint32_t>(nH), 1u, 1u << 3);
    }

    dispatch_gguf_mv(ctx, r->att, L.wo, r->wo_out, L.bo, H, q_cols, L.to, att_f16_ptr);
    dispatch_lora_decode(ctx, r->att, r->wo_out, L.lora[3], r->lora_tmp, H, q_cols);

    // Fused h += wo_out; xn = rms_norm(h, ln2)
    AddRmsPush rp2{1, H, r->eps, 1};
    ctx.dispatch("add_rmsnorm",
                 {r->h.buffer().get(), r->wo_out.buffer().get(), L.ln2.buffer().get(),
                  r->xn.buffer().get(), r->xn_f16.buffer().get()},
                 &rp2, sizeof(rp2), 1u, 1u, 1u, (1u << 0) | (1u << 3) | (1u << 4));

    owl::Tensor no_bias;
    const owl::Tensor* f_f16_ptr = nullptr;
    if (L.tgate == 12 && L.tup == 12 && (F % 4) == 0 && !L.lora[4].valid() && !L.lora[5].valid()) {
      struct SwiPush { int M, N, K; } swp{1, F, H};
      const char* sw_sh = ((H % 1024) == 0) ? "matmul_q4k_swiglu_f16a_v4" : "matmul_q4k_swiglu_f16a";
      ctx.dispatch(sw_sh,
                   {r->xn_f16.buffer().get(), L.wgate.buffer().get(), L.wup.buffer().get(),
                    r->f.buffer().get(), r->f_f16.buffer().get()},
                   &swp, sizeof(swp), static_cast<std::uint32_t>((F + 3) / 4), 1u, 1u,
                   (1u << 3) | (1u << 4));
      f_f16_ptr = &r->f_f16;
    } else {
      dispatch_gguf_mv(ctx, r->xn, L.wgate, r->gate, no_bias, F, H, L.tgate, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->gate, L.lora[4], r->lora_tmp, F, H);
      dispatch_gguf_mv(ctx, r->xn, L.wup, r->up, no_bias, F, H, L.tup, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->up, L.lora[5], r->lora_tmp, F, H);
      struct NPush { int n; } sp{F};
      ctx.dispatch("silu_mul",
                   {r->gate.buffer().get(), r->up.buffer().get(), r->f.buffer().get()}, &sp,
                   sizeof(sp), static_cast<std::uint32_t>((F + 255) / 256), 1u, 1u, 1u << 2);
    }

    int down_res = 1;
    if (H <= 1536 && F >= 4096 && L.tdown == 14 && !L.lora[6].valid()) {
      constexpr int SK = 2;
      struct SkPush { int N, K, split_k; } skp{H, F, SK};
      ctx.dispatch("matmul_q6k_sk",
                   {r->f.buffer().get(), L.wdown.buffer().get(), r->down_out.buffer().get()},
                   &skp, sizeof(skp), static_cast<std::uint32_t>((H + 3) / 4),
                   static_cast<std::uint32_t>(SK), 1u, 1u << 2);
      down_res = SK;
    } else {
      dispatch_gguf_mv(ctx, r->f, L.wdown, r->down_out, no_bias, H, F, L.tdown, f_f16_ptr);
      dispatch_lora_decode(ctx, r->f, r->down_out, L.lora[6], r->lora_tmp, H, F);
    }

    // Fused h += sum(down_out[0..down_res-1]); xn = rms_norm(h, next_ln1 or final_norm)
    const owl::Tensor& next_gamma =
        (i + 1 < r->n_layers) ? r->layers[static_cast<std::size_t>(i + 1)].ln1 : r->final_norm;
    AddRmsPush rp_down{1, H, r->eps, down_res};
    ctx.dispatch("add_rmsnorm",
                 {r->h.buffer().get(), r->down_out.buffer().get(), next_gamma.buffer().get(),
                  r->xn.buffer().get(), r->xn_f16.buffer().get()},
                 &rp_down, sizeof(rp_down), 1u, 1u, 1u, (1u << 0) | (1u << 3) | (1u << 4));
  }

  // 4. LM Head + 2-stage GPU argmax (skip argmax when out_slot == -2 for decode_logits)
  owl::Tensor no_bias;
  dispatch_gguf_mv(ctx, r->xn, r->lm_head_w, r->logits, no_bias, r->vocab, H, r->lm_head_type,
                   &r->xn_f16);
  if (out_slot == -2) return;

  struct ArgPush { int n, stage, out_slot; };
  ArgPush a0{r->vocab, 0, -1};
  ctx.dispatch("argmax",
               {r->logits.buffer().get(), r->pval.buffer().get(), r->pidx_host.get(),
                r->out_ids_host.get()},
               &a0, sizeof(a0), 256u, 1u, 1u, (1u << 1) | (1u << 2));
  ArgPush a1{256, 1, out_slot};
  const std::uint32_t wmask = (1u << 1) | (1u << 2) | (out_slot >= 0 ? (1u << 3) : 0u);
  ctx.dispatch("argmax",
               {r->logits.buffer().get(), r->pval.buffer().get(), r->pidx_host.get(),
                r->out_ids_host.get()},
               &a1, sizeof(a1), 1u, 1u, 1u, wmask);
}
}  // namespace

int owl_gguf_decode_greedy(OwlGGUFRunner* r, int token_id, int pos0) {
  if (!r) return -1;
  try {
    record_decode_step(r, token_id, -1, pos0, -1);
    int next_id = 0;
    r->ctx->download(*r->pidx_host, &next_id, sizeof(next_id));
    return next_id;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_gguf_decode_logits(OwlGGUFRunner* r, int token_id, int pos0, float* out_logits) {
  if (!r || !out_logits) return -1;
  try {
    record_decode_step(r, token_id, -1, pos0, -2);
    r->logits.download(out_logits, static_cast<std::size_t>(r->vocab) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_gguf_decode_greedy_batch(OwlGGUFRunner* r, int first_token_id, int pos0,
                                 int n_tokens, int* out_ids) {
  if (!r || n_tokens <= 0 || n_tokens > 1024 || !out_ids) return -1;
  try {
    auto& ctx = *r->ctx;
    for (int s = 0; s < n_tokens; ++s) {
      record_decode_step(r, (s == 0) ? first_token_id : 0, (s == 0) ? -1 : (s - 1),
                         pos0 + s, s);
      // Submit every 8 tokens (non-blocking) so GPU runs while CPU records the next chunk!
      if ((s & 7) == 7 && s + 1 < n_tokens) {
        ctx.submit();
      }
    }
    ctx.download(*r->out_ids_host, out_ids, static_cast<std::size_t>(n_tokens) * sizeof(int));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

namespace {
owl::Tensor gguf_forward_layers(OwlGGUFRunner* r, const int* token_ids, int T, int pos0) {
  auto& ctx = *r->ctx;
  const int H = r->hidden, F = r->ffn, nH = r->heads, nKV = r->kv_heads, D = r->head_dim;
  const int q_cols = nH * D, kv_cols = nKV * D;
  ctx.upload_inline(*r->out_ids_host, token_ids, static_cast<std::size_t>(T) * sizeof(int));
  owl::Tensor h = owl::tensor_zeros(r->ctx, {T, H}, owl::DType::Float32, false);
  struct EmbPush { int token_id, H, tok_slot; } ep{0, H, -2};
  if (r->emb_type == 12) {
    ctx.dispatch("embedding_q4k",
                 {r->emb_w.buffer().get(), h.buffer().get(), r->out_ids_host.get()}, &ep,
                 sizeof(ep), static_cast<std::uint32_t>(H / 256), static_cast<std::uint32_t>(T),
                 1u, 1u << 1);
  } else if (r->emb_type == 1) {
    ctx.dispatch("embedding_f16_slot",
                 {r->emb_w.buffer().get(), h.buffer().get(), r->out_ids_host.get()}, &ep,
                 sizeof(ep), static_cast<std::uint32_t>(((H / 2) + 255) / 256),
                 static_cast<std::uint32_t>(T), 1u, 1u << 1);
  } else {
    throw std::runtime_error("owl_gguf_prefill supports Q4_K and F16 embeddings");
  }
  for (int i = 0; i < r->n_layers; ++i) {
    const auto& L = r->layers[static_cast<std::size_t>(i)];
    owl::Tensor xn = owl::rms_norm(h, L.ln1, r->eps);
    owl::Tensor q = apply_lora_prefill(
        xn, owl::matmul_gguf(xn, L.wq, q_cols, H, L.tq, L.bq.valid() ? &L.bq : nullptr),
        L.lora[0]);
    owl::Tensor k = apply_lora_prefill(
        xn, owl::matmul_gguf(xn, L.wk, kv_cols, H, L.tk, L.bk.valid() ? &L.bk : nullptr),
        L.lora[1]);
    owl::Tensor v = apply_lora_prefill(
        xn, owl::matmul_gguf(xn, L.wv, kv_cols, H, L.tv, L.bv.valid() ? &L.bv : nullptr),
        L.lora[2]);
    if (L.q_norm.valid() && L.k_norm.valid()) {
      struct QkNormPush { int T, H, kv_heads, D; float eps; } qnp{T, nH, nKV, D, r->eps};
      ctx.dispatch("qk_norm_inplace",
                   {q.buffer().get(), k.buffer().get(), L.q_norm.buffer().get(),
                    L.k_norm.buffer().get()},
                   &qnp, sizeof(qnp), static_cast<std::uint32_t>(nH + nKV),
                   static_cast<std::uint32_t>(T), 1u, (1u << 0) | (1u << 1));
    }
    owl::rope_pos_(q, nH, D, pos0, r->theta, r->rope_mode);
    owl::rope_pos_(k, nKV, D, pos0, r->theta, r->rope_mode);
    owl::kv_cache_write_(k, v, L.kc, L.vc, pos0);
    owl::Tensor att = owl::attn_kv(q, L.kc, L.vc, nH, nKV, D, pos0, r->scale);
    owl::Tensor wo = apply_lora_prefill(
        att, owl::matmul_gguf(att, L.wo, H, q_cols, L.to, L.bo.valid() ? &L.bo : nullptr),
        L.lora[3]);
    h = owl::add(h, wo);
    owl::Tensor xn2 = owl::rms_norm(h, L.ln2, r->eps);
    owl::Tensor g = apply_lora_prefill(
        xn2, owl::matmul_gguf(xn2, L.wgate, F, H, L.tgate, nullptr), L.lora[4]);
    owl::Tensor u = apply_lora_prefill(
        xn2, owl::matmul_gguf(xn2, L.wup, F, H, L.tup, nullptr), L.lora[5]);
    owl::Tensor f = owl::silu_mul(g, u);
    owl::Tensor dn = apply_lora_prefill(
        f, owl::matmul_gguf(f, L.wdown, H, F, L.tdown, nullptr), L.lora[6]);
    h = owl::add(h, dn);
    if ((i % 6) == 5 && i + 1 < r->n_layers) {
      ctx.submit();
    }
  }
  return h;
}
}  // namespace

int owl_gguf_prefill(OwlGGUFRunner* r, const int* token_ids, int T, int pos0, float* out_logits) {
  if (!r || !token_ids || T <= 0 || T > 1024 || !out_logits) return -1;
  try {
    owl::Tensor h = gguf_forward_layers(r, token_ids, T, pos0);
    owl::Tensor h_last = (T > 1) ? owl::slice_rows(h, T - 1, 1) : h;
    h_last = owl::rms_norm(h_last, r->final_norm, r->eps);
    owl::Tensor logits =
        owl::matmul_gguf(h_last, r->lm_head_w, r->vocab, r->hidden, r->lm_head_type, nullptr);
    logits.download(out_logits, static_cast<std::size_t>(r->vocab) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_gguf_verify_batch(OwlGGUFRunner* r, const int* token_ids, int K, int pos0,
                          int* out_argmax_ids) {
  if (!r || !token_ids || K <= 0 || K > 1024) return -1;
  try {
    owl::Tensor h = gguf_forward_layers(r, token_ids, K, pos0);
    if (!out_argmax_ids) {
      r->ctx->submit();
      return 0;
    }
    h = owl::rms_norm(h, r->final_norm, r->eps);
    owl::Tensor logits =
        owl::matmul_gguf(h, r->lm_head_w, r->vocab, r->hidden, r->lm_head_type, nullptr);
    argmax_rows_to_host(*r->ctx, logits, K, r->vocab, r->pval, r->pidx_host, r->out_ids_host,
                        out_argmax_ids);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

// =============================================================================================
// Qwen3.5 hybrid runner (Gated DeltaNet + gated attention): zero-Python decode & prefill.
// =============================================================================================
struct OwlQwen35Runner {
  std::shared_ptr<owl::Context> ctx;
  int n_layers = 0, hidden = 0, ffn = 0, heads = 0, kv_heads = 0, head_dim = 0, rot_dim = 0;
  int vocab = 0, nk = 0, nv = 0;
  float eps = 1e-6f, theta = 1e7f, scale = 1.0f;
  owl::Tensor emb_w, final_norm, lm_head_w;
  int emb_type = 0, lm_head_type = 0;

  struct Layer {
    bool attn = false;
    owl::Tensor ln1, ln2, wgate, wup, wdown;
    int tgate = 0, tup = 0, tdown = 0;
    // DeltaNet
    owl::Tensor wqkv, wz, walpha, wbeta, wout, conv_w, a, dt, norm, conv_state, ssm_state, wab;
    int tqkv = 0, tz = 0, talpha = 0, tbeta = 0, tout = 0;
    // Attention
    owl::Tensor wq, wk, wv, wo, qn, kn, kc, vc;
    int tq = 0, tk = 0, tv = 0, to = 0;
    LoraOverlay lora[7];
  };
  std::vector<Layer> layers;

  owl::Tensor h, xn, xn_f16, qkv, conv, z, al, be, o, o_f16, qg, q, gate, k, v, att, att_f16, mix;
  owl::Tensor gbuf, ubuf, f, f_f16, down_out, logits, pval, att_po, att_ml, lora_tmp;
  std::shared_ptr<owl::Buffer> pidx_host, out_ids_host;
  std::vector<owl::Tensor> snap_conv, snap_ssm;
  static constexpr int kAttnSplits = 16;
};

namespace {
void q35_embed(OwlQwen35Runner* r, const owl::Tensor& out, int token_id, int tok_slot, int rows) {
  const char* sh = r->emb_type == 12 ? "embedding_q4k" : (r->emb_type == 14 ? "embedding_q6k" : nullptr);
  if (!sh) throw std::runtime_error("Qwen35 runner supports Q4_K/Q6_K embeddings");
  struct EmbPush { int token_id, H, tok_slot; } ep{token_id, r->hidden, tok_slot};
  r->ctx->dispatch(sh, {r->emb_w.buffer().get(), out.buffer().get(), r->out_ids_host.get()}, &ep,
                   sizeof(ep), static_cast<std::uint32_t>(r->hidden / 256),
                   static_cast<std::uint32_t>(rows), 1u, 1u << 1);
}

struct AddRmsPush { int rows, cols; float eps; int has_res; };

void q35_add_rmsnorm(OwlQwen35Runner* r, const owl::Tensor& res, const owl::Tensor& gamma, int has_res) {
  AddRmsPush rp{1, r->hidden, r->eps, has_res};
  const std::uint32_t mask = (has_res ? 1u : 0u) | (1u << 3) | (1u << 4);
  r->ctx->dispatch("add_rmsnorm",
                   {r->h.buffer().get(), res.buffer().get(), gamma.buffer().get(),
                    r->xn.buffer().get(), r->xn_f16.buffer().get()},
                   &rp, sizeof(rp), 1u, 1u, 1u, mask);
}

void q35_ffn(OwlQwen35Runner* r, const OwlQwen35Runner::Layer& L, int& down_res) {
  auto& ctx = *r->ctx;
  const int H = r->hidden, F = r->ffn;
  owl::Tensor no_bias;
  const owl::Tensor* f_f16_ptr = nullptr;
  if (L.tgate == 12 && L.tup == 12 && (F % 4) == 0 && !L.lora[4].valid() && !L.lora[5].valid()) {
    struct SwiPush { int M, N, K; } swp{1, F, H};
    const char* sw_sh = ((H % 1024) == 0) ? "matmul_q4k_swiglu_f16a_v4" : "matmul_q4k_swiglu_f16a";
    ctx.dispatch(sw_sh,
                 {r->xn_f16.buffer().get(), L.wgate.buffer().get(), L.wup.buffer().get(),
                  r->f.buffer().get(), r->f_f16.buffer().get()},
                 &swp, sizeof(swp), static_cast<std::uint32_t>((F + 3) / 4), 1u, 1u,
                 (1u << 3) | (1u << 4));
    f_f16_ptr = &r->f_f16;
  } else {
    dispatch_gguf_mv(ctx, r->xn, L.wgate, r->gbuf, no_bias, F, H, L.tgate, &r->xn_f16);
    dispatch_lora_decode(ctx, r->xn, r->gbuf, L.lora[4], r->lora_tmp, F, H);
    dispatch_gguf_mv(ctx, r->xn, L.wup, r->ubuf, no_bias, F, H, L.tup, &r->xn_f16);
    dispatch_lora_decode(ctx, r->xn, r->ubuf, L.lora[5], r->lora_tmp, F, H);
    struct NPush { int n; } sp{F};
    ctx.dispatch("silu_mul", {r->gbuf.buffer().get(), r->ubuf.buffer().get(), r->f.buffer().get()},
                 &sp, sizeof(sp), static_cast<std::uint32_t>((F + 255) / 256), 1u, 1u, 1u << 2);
  }
  down_res = 1;
  if (H <= 1536 && F >= 4096 && L.tdown == 14 && !L.lora[6].valid()) {
    const int SK = 2;
    struct SkPush { int N, K, split_k; } skp{H, F, SK};
    ctx.dispatch("matmul_q6k_sk",
                 {r->f.buffer().get(), L.wdown.buffer().get(), r->down_out.buffer().get()},
                 &skp, sizeof(skp), static_cast<std::uint32_t>((H + 3) / 4),
                 static_cast<std::uint32_t>(SK), 1u, 1u << 2);
    down_res = SK;
  } else {
    dispatch_gguf_mv(ctx, r->f, L.wdown, r->down_out, no_bias, H, F, L.tdown, f_f16_ptr);
    dispatch_lora_decode(ctx, r->f, r->down_out, L.lora[6], r->lora_tmp, H, F);
  }
}

void q35_record_decode(OwlQwen35Runner* r, int token_id, int tok_slot, int pos0, int out_slot) {
  auto& ctx = *r->ctx;
  const int H = r->hidden, nH = r->heads, nKV = r->kv_heads, D = r->head_dim;
  const int qd = nH * D, kvd = nKV * D, conv_ch = (2 * r->nk + r->nv) * 128, vd = r->nv * 128;
  owl::Tensor no_bias;
  q35_embed(r, r->h, token_id, tok_slot, 1);
  q35_add_rmsnorm(r, r->h, r->layers[0].ln1, 0);

  for (int i = 0; i < r->n_layers; ++i) {
    const auto& L = r->layers[static_cast<std::size_t>(i)];
    int mix_res = 1;
    if (!L.attn) {
      dispatch_gguf_mv(ctx, r->xn, L.wqkv, r->qkv, no_bias, conv_ch, H, L.tqkv, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->qkv, L.lora[0], r->lora_tmp, conv_ch, H);
      dispatch_gguf_mv(ctx, r->xn, L.wz, r->z, no_bias, vd, H, L.tz, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->z, L.lora[1], r->lora_tmp, vd, H);
      const bool fab = L.wab.valid();
      if (!fab) {
        dispatch_gguf_mv(ctx, r->xn, L.walpha, r->al, no_bias, r->nv, H, L.talpha, &r->xn_f16);
        dispatch_gguf_mv(ctx, r->xn, L.wbeta, r->be, no_bias, r->nv, H, L.tbeta, &r->xn_f16);
      }
      struct ConvPush { int T, C; } cp{1, conv_ch};
      ctx.dispatch("conv1d_silu", {r->qkv.buffer().get(), L.conv_w.buffer().get(),
                                   L.conv_state.buffer().get(), r->conv.buffer().get()},
                   &cp, sizeof(cp), static_cast<std::uint32_t>((conv_ch + 255) / 256), 1u, 1u,
                   (1u << 2) | (1u << 3));
      struct DnPush { int T, nk, nv, Hd; } dp{1, r->nk, r->nv, H};
      const bool f16s = (L.ssm_state.dtype() == owl::DType::Float16);
      const char* dn_sh = fab ? (f16s ? "deltanet_fab_f16" : "deltanet_fab")
                              : (f16s ? "deltanet_f16" : "deltanet");
      ctx.dispatch(dn_sh,
                   {r->conv.buffer().get(), fab ? r->xn.buffer().get() : r->al.buffer().get(),
                    fab ? L.wab.buffer().get() : r->be.buffer().get(),
                                L.a.buffer().get(), L.dt.buffer().get(), L.ssm_state.buffer().get(),
                                r->o.buffer().get()},
                   &dp, sizeof(dp), static_cast<std::uint32_t>(r->nv), 4u, 1u, (1u << 5) | (1u << 6));
      struct GnPush { int T, H; float eps; int write_f16; } gp{1, r->nv, r->eps, 1};
      ctx.dispatch("gated_rmsnorm",
                   {r->o.buffer().get(), r->z.buffer().get(), L.norm.buffer().get(),
                    r->o_f16.buffer().get()},
                   &gp, sizeof(gp), static_cast<std::uint32_t>(r->nv), 1u, 1u,
                   (1u << 0) | (1u << 3));
      dispatch_gguf_mv(ctx, r->o, L.wout, r->mix, no_bias, H, vd, L.tout, &r->o_f16);
      dispatch_lora_decode(ctx, r->o, r->mix, L.lora[3], r->lora_tmp, H, vd);
    } else {
      dispatch_gguf_mv(ctx, r->xn, L.wq, r->qg, no_bias, 2 * qd, H, L.tq, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->qg, L.lora[0], r->lora_tmp, 2 * qd, H);
      dispatch_gguf_mv(ctx, r->xn, L.wk, r->k, no_bias, kvd, H, L.tk, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->k, L.lora[1], r->lora_tmp, kvd, H);
      dispatch_gguf_mv(ctx, r->xn, L.wv, r->v, no_bias, kvd, H, L.tv, &r->xn_f16);
      dispatch_lora_decode(ctx, r->xn, r->v, L.lora[2], r->lora_tmp, kvd, H);
      if (D <= 256 && (D % 4) == 0 && r->rot_dim <= D && (r->rot_dim % 2) == 0) {
        struct PrepPush { int H, kv_heads, D, rot, pos0; float theta, eps; } pp{
            nH, nKV, D, r->rot_dim, pos0, r->theta, r->eps};
        ctx.dispatch("q35_attn_prep",
                     {r->qg.buffer().get(), r->gate.buffer().get(), r->q.buffer().get(),
                      r->k.buffer().get(), r->v.buffer().get(), L.qn.buffer().get(),
                      L.kn.buffer().get(), L.kc.buffer().get(), L.vc.buffer().get()},
                     &pp, sizeof(pp), static_cast<std::uint32_t>(nH + nKV), 1u, 1u,
                     (1u << 1) | (1u << 2) | (1u << 7) | (1u << 8));
      } else {
        struct SplitPush { int n4, d4; } sp{qd / 4, D / 4};
        ctx.dispatch("qgate_split", {r->qg.buffer().get(), r->q.buffer().get(), r->gate.buffer().get()},
                     &sp, sizeof(sp), static_cast<std::uint32_t>((qd / 4 + 255) / 256), 1u, 1u,
                     (1u << 1) | (1u << 2));
        struct QkNormPush { int T, H, kv_heads, D; float eps; } qnp{1, nH, nKV, D, r->eps};
        ctx.dispatch("qk_norm_inplace", {r->q.buffer().get(), r->k.buffer().get(), L.qn.buffer().get(),
                                         L.kn.buffer().get()},
                     &qnp, sizeof(qnp), static_cast<std::uint32_t>(nH + nKV), 1u, 1u, (1u << 0) | (1u << 1));
        struct RopePush { int T, heads, dim, pos0; float theta; int mode, rot; };
        RopePush rq{1, nH, D, pos0, r->theta, 0, r->rot_dim};
        ctx.dispatch("rope_pos", {r->q.buffer().get()}, &rq, sizeof(rq),
                     static_cast<std::uint32_t>((nH * r->rot_dim / 2 + 255) / 256), 1u, 1u, 1u);
        RopePush rk{1, nKV, D, pos0, r->theta, 0, r->rot_dim};
        ctx.dispatch("rope_pos", {r->k.buffer().get()}, &rk, sizeof(rk),
                     static_cast<std::uint32_t>((nKV * r->rot_dim / 2 + 255) / 256), 1u, 1u, 1u);
        struct KvPush { int T, kv_cols, pos0; } kp{1, kvd, pos0};
        ctx.dispatch("kv_cache_write", {r->k.buffer().get(), r->v.buffer().get(), L.kc.buffer().get(),
                                        L.vc.buffer().get()},
                     &kp, sizeof(kp), static_cast<std::uint32_t>((kvd + 255) / 256), 1u, 1u,
                     (1u << 2) | (1u << 3));
      }
      const owl::Tensor* att_f16_ptr = nullptr;
      if (D == 256) {
        constexpr int S = OwlQwen35Runner::kAttnSplits;
        struct SplitPush { int H, kv_heads, pos0, S; float scale; } spp{nH, nKV, pos0, S, r->scale};
        ctx.dispatch("attn_split256", {r->q.buffer().get(), L.kc.buffer().get(), L.vc.buffer().get(),
                                       r->att_po.buffer().get(), r->att_ml.buffer().get()},
                     &spp, sizeof(spp), static_cast<std::uint32_t>(S), static_cast<std::uint32_t>(nH),
                     1u, (1u << 3) | (1u << 4));
        struct RedPush { int H, S; } rdp{nH, S};
        ctx.dispatch("attn_reduce256_gate", {r->att_po.buffer().get(), r->att_ml.buffer().get(),
                                             r->gate.buffer().get(), r->att.buffer().get(),
                                             r->att_f16.buffer().get()},
                     &rdp, sizeof(rdp), 1u, static_cast<std::uint32_t>(nH), 1u,
                     (1u << 3) | (1u << 4));
        att_f16_ptr = &r->att_f16;
      } else {
        struct AttnPush { int T, H, kv_heads, D, pos0; float scale; } ap{1, nH, nKV, D, pos0, r->scale};
        ctx.dispatch("attn_kv", {r->q.buffer().get(), L.kc.buffer().get(), L.vc.buffer().get(),
                                 r->att.buffer().get()},
                     &ap, sizeof(ap), 1u, static_cast<std::uint32_t>(nH), 1u, 1u << 3);
        struct SmPush { int n4; } smp{qd / 4};
        ctx.dispatch("sigmoid_mul", {r->att.buffer().get(), r->gate.buffer().get()}, &smp,
                     sizeof(smp), static_cast<std::uint32_t>((qd / 4 + 255) / 256), 1u, 1u, 1u << 0);
      }
      if (L.to == 12 && qd >= 4096 && !(att_f16_ptr && H >= 2048) && !L.lora[3].valid()) {
        constexpr int SK = 2;
        struct SkPush { int N, K, split_k; } skp{H, qd, SK};
        ctx.dispatch("matmul_q4k_sk", {r->att.buffer().get(), L.wo.buffer().get(), r->mix.buffer().get()},
                     &skp, sizeof(skp), static_cast<std::uint32_t>((H + 3) / 4),
                     static_cast<std::uint32_t>(SK), 1u, 1u << 2);
        mix_res = SK;
      } else {
        dispatch_gguf_mv(ctx, r->att, L.wo, r->mix, no_bias, H, qd, L.to, att_f16_ptr);
        dispatch_lora_decode(ctx, r->att, r->mix, L.lora[3], r->lora_tmp, H, qd);
      }
    }
    q35_add_rmsnorm(r, r->mix, L.ln2, mix_res);
    int down_res = 1;
    q35_ffn(r, L, down_res);
    const owl::Tensor& next_gamma =
        (i + 1 < r->n_layers) ? r->layers[static_cast<std::size_t>(i + 1)].ln1 : r->final_norm;
    q35_add_rmsnorm(r, r->down_out, next_gamma, down_res);
  }

  owl::Tensor nb;
  dispatch_gguf_mv(ctx, r->xn, r->lm_head_w, r->logits, nb, r->vocab, H, r->lm_head_type, &r->xn_f16);
  struct ArgPush { int n, stage, out_slot; };
  ArgPush a0{r->vocab, 0, -1};
  ctx.dispatch("argmax", {r->logits.buffer().get(), r->pval.buffer().get(), r->pidx_host.get(),
                          r->out_ids_host.get()},
               &a0, sizeof(a0), 256u, 1u, 1u, (1u << 1) | (1u << 2));
  ArgPush a1{256, 1, out_slot};
  ctx.dispatch("argmax", {r->logits.buffer().get(), r->pval.buffer().get(), r->pidx_host.get(),
                          r->out_ids_host.get()},
               &a1, sizeof(a1), 1u, 1u, 1u, (1u << 1) | (1u << 2) | (out_slot >= 0 ? (1u << 3) : 0u));
}
}  // namespace

OwlQwen35Runner* owl_qwen35_runner_create(OwlContext* ctx, const int* dims, const float* fparams,
                                          OwlTensor* emb_w, int emb_type, OwlTensor* final_norm,
                                          OwlTensor* lm_head_w, int lm_head_type) {
  if (!ctx || !ctx->ctx || !dims || !fparams || !check_tensor(emb_w) || !check_tensor(final_norm) ||
      !check_tensor(lm_head_w))
    return nullptr;
  try {
    auto* r = new OwlQwen35Runner();
    r->ctx = ctx->ctx;
    r->n_layers = dims[0]; r->hidden = dims[1]; r->ffn = dims[2]; r->heads = dims[3];
    r->kv_heads = dims[4]; r->head_dim = dims[5]; r->rot_dim = dims[6]; r->vocab = dims[7];
    r->nk = dims[8]; r->nv = dims[9];
    r->eps = fparams[0]; r->theta = fparams[1];
    r->scale = 1.0f / std::sqrt(static_cast<float>(r->head_dim));
    r->emb_w = emb_w->tensor; r->emb_type = emb_type;
    r->final_norm = final_norm->tensor;
    r->lm_head_w = lm_head_w->tensor; r->lm_head_type = lm_head_type;
    r->layers.resize(static_cast<std::size_t>(r->n_layers));
    auto mk = [&](std::vector<std::int64_t> sh, owl::DType dt = owl::DType::Float32) {
      return owl::tensor_zeros(r->ctx, std::move(sh), dt, false);
    };
    const std::int64_t H = r->hidden, qd = static_cast<std::int64_t>(r->heads) * r->head_dim;
    const std::int64_t kvd = static_cast<std::int64_t>(r->kv_heads) * r->head_dim;
    const std::int64_t conv_ch = (2 * r->nk + r->nv) * 128, vd = r->nv * 128;
    r->h = mk({1, H}); r->xn = mk({1, H}); r->xn_f16 = mk({1, H}, owl::DType::Float16);
    r->qkv = mk({1, conv_ch}); r->conv = mk({1, conv_ch}); r->z = mk({1, vd});
    r->al = mk({1, r->nv}); r->be = mk({1, r->nv}); r->o = mk({1, vd}); r->o_f16 = mk({1, vd}, owl::DType::Float16);
    r->qg = mk({1, 2 * qd}); r->q = mk({1, qd}); r->gate = mk({1, qd});
    r->k = mk({1, kvd}); r->v = mk({1, kvd}); r->att = mk({1, qd}); r->att_f16 = mk({1, qd}, owl::DType::Float16);
    r->mix = mk({4, H});
    r->gbuf = mk({1, r->ffn}); r->ubuf = mk({1, r->ffn}); r->f = mk({1, r->ffn});
    r->f_f16 = mk({1, r->ffn}, owl::DType::Float16);
    r->down_out = mk({4, H}); r->logits = mk({1, r->vocab}); r->pval = mk({256});
    r->lora_tmp = mk({1, 256});
    r->att_po = mk({OwlQwen35Runner::kAttnSplits, qd});
    r->att_ml = mk({OwlQwen35Runner::kAttnSplits, 2 * r->heads});
    r->pidx_host = r->ctx->create_buffer(256 * sizeof(int), false);
    r->out_ids_host = r->ctx->create_buffer(1024 * sizeof(int), false);
    return r;
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void owl_qwen35_runner_destroy(OwlQwen35Runner* r) { delete r; }

int owl_qwen35_runner_set_layer(OwlQwen35Runner* r, int idx, int is_attn, OwlTensor* const* t,
                                const int* ty) {
  if (!r || idx < 0 || idx >= r->n_layers || !t || !ty) return -1;
  auto& L = r->layers[static_cast<std::size_t>(idx)];
  auto get = [&](int i) { return t[i] ? t[i]->tensor : owl::Tensor(); };
  L.attn = is_attn != 0;
  L.ln1 = get(0); L.ln2 = get(1); L.wgate = get(2); L.wup = get(3); L.wdown = get(4);
  L.tgate = ty[0]; L.tup = ty[1]; L.tdown = ty[2];
  if (!L.attn) {
    L.wqkv = get(5); L.wz = get(6); L.walpha = get(7); L.wbeta = get(8); L.wout = get(9);
    L.conv_w = get(10); L.a = get(11); L.dt = get(12); L.norm = get(13);
    L.conv_state = get(14); L.ssm_state = get(15); L.wab = get(16);
    L.tqkv = ty[3]; L.tz = ty[4]; L.talpha = ty[5]; L.tbeta = ty[6]; L.tout = ty[7];
  } else {
    L.wq = get(5); L.wk = get(6); L.wv = get(7); L.wo = get(8);
    L.qn = get(9); L.kn = get(10); L.kc = get(11); L.vc = get(12);
    L.tq = ty[3]; L.tk = ty[4]; L.tv = ty[5]; L.to = ty[6];
  }
  return 0;
}

int owl_qwen35_runner_set_lora(OwlQwen35Runner* r, int layer_idx, int slot, OwlTensor* lora_a,
                               OwlTensor* lora_b, float scale) {
  if (!r || layer_idx < 0 || layer_idx >= r->n_layers || slot < 0 || slot >= 7) return -1;
  auto& ov = r->layers[static_cast<std::size_t>(layer_idx)].lora[slot];
  if (!lora_a || !lora_b) {
    ov = LoraOverlay{};
    return 0;
  }
  if (!check_tensor(lora_a) || !check_tensor(lora_b)) return -1;
  const int rank = static_cast<int>(lora_a->tensor.shape()[0]);
  if (rank > r->lora_tmp.numel()) {
    r->lora_tmp = owl::tensor_zeros(r->ctx, {1, rank}, owl::DType::Float32, false);
  }
  ov.a = lora_a->tensor;
  ov.b = lora_b->tensor;
  ov.r = rank;
  ov.scale = scale;
  return 0;
}

int owl_qwen35_reset_state(OwlQwen35Runner* r) {
  if (!r) return -1;
  try {
    for (auto& L : r->layers) {
      if (L.attn) continue;
      for (const owl::Tensor* t : {&L.conv_state, &L.ssm_state}) {
        const std::int64_t n = t->numel();
        struct { int n; } pc{static_cast<int>(
            (t->dtype() == owl::DType::Float16) ? ((n + 1) / 2) : n)};
        r->ctx->dispatch("zero", {t->buffer().get()}, &pc, sizeof(pc),
                         static_cast<std::uint32_t>((pc.n + 255) / 256), 1u, 1u, 1u);
      }
    }
    r->ctx->submit();
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_qwen35_decode_greedy_batch(OwlQwen35Runner* r, int first_token_id, int pos0, int n_tokens,
                                   int* out_ids) {
  if (!r || n_tokens <= 0 || n_tokens > 1024 || !out_ids) return -1;
  try {
    for (int s = 0; s < n_tokens; ++s) {
      q35_record_decode(r, s == 0 ? first_token_id : 0, s == 0 ? -1 : s - 1, pos0 + s, s);
      if ((s & 7) == 7 && s + 1 < n_tokens) r->ctx->submit();
    }
    r->ctx->download(*r->out_ids_host, out_ids, static_cast<std::size_t>(n_tokens) * sizeof(int));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_qwen35_decode_logits(OwlQwen35Runner* r, int token_id, int pos0, float* out_logits) {
  if (!r || !out_logits) return -1;
  try {
    q35_record_decode(r, token_id, -1, pos0, -1);
    r->logits.download(out_logits, static_cast<std::size_t>(r->vocab) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

namespace {
owl::Tensor q35_forward_layers(OwlQwen35Runner* r, const int* token_ids, int T, int pos0) {
  auto& ctx = *r->ctx;
  const int H = r->hidden, F = r->ffn, nH = r->heads, nKV = r->kv_heads, D = r->head_dim;
  const int qd = nH * D, kvd = nKV * D, conv_ch = (2 * r->nk + r->nv) * 128, vd = r->nv * 128;
  ctx.upload_inline(*r->out_ids_host, token_ids, static_cast<std::size_t>(T) * sizeof(int));
  owl::Tensor h = owl::tensor_zeros(r->ctx, {T, H}, owl::DType::Float32, false);
  q35_embed(r, h, 0, -2, T);
  for (int i = 0; i < r->n_layers; ++i) {
    const auto& L = r->layers[static_cast<std::size_t>(i)];
    owl::Tensor xn = owl::rms_norm(h, L.ln1, r->eps);
    owl::Tensor mix;
    if (!L.attn) {
      owl::Tensor qkv = apply_lora_prefill(
          xn, owl::matmul_gguf(xn, L.wqkv, conv_ch, H, L.tqkv, nullptr), L.lora[0]);
      owl::Tensor z = apply_lora_prefill(
          xn, owl::matmul_gguf(xn, L.wz, vd, H, L.tz, nullptr), L.lora[1]);
      owl::Tensor al = owl::matmul_gguf(xn, L.walpha, r->nv, H, L.talpha, nullptr);
      owl::Tensor be = owl::matmul_gguf(xn, L.wbeta, r->nv, H, L.tbeta, nullptr);
      owl::Tensor conv = owl::conv1d_silu_(qkv, L.conv_w, L.conv_state);
      owl::Tensor o = owl::deltanet_(conv, al, be, L.a, L.dt, L.ssm_state, r->nk, r->nv);
      owl::gated_rmsnorm_(o, z, L.norm, r->eps);
      mix = apply_lora_prefill(
          o, owl::matmul_gguf(o, L.wout, H, vd, L.tout, nullptr), L.lora[3]);
    } else {
      owl::Tensor qg = apply_lora_prefill(
          xn, owl::matmul_gguf(xn, L.wq, 2 * qd, H, L.tq, nullptr), L.lora[0]);
      auto qgp = owl::qgate_split(qg, nH, D);
      owl::Tensor k = apply_lora_prefill(
          xn, owl::matmul_gguf(xn, L.wk, kvd, H, L.tk, nullptr), L.lora[1]);
      owl::Tensor v = apply_lora_prefill(
          xn, owl::matmul_gguf(xn, L.wv, kvd, H, L.tv, nullptr), L.lora[2]);
      struct QkNormPush { int T, H, kv_heads, D; float eps; } qnp{T, nH, nKV, D, r->eps};
      ctx.dispatch("qk_norm_inplace", {qgp.first.buffer().get(), k.buffer().get(),
                                       L.qn.buffer().get(), L.kn.buffer().get()},
                   &qnp, sizeof(qnp), static_cast<std::uint32_t>(nH + nKV),
                   static_cast<std::uint32_t>(T), 1u, (1u << 0) | (1u << 1));
      owl::rope_pos_(qgp.first, nH, D, pos0, r->theta, 0, r->rot_dim);
      owl::rope_pos_(k, nKV, D, pos0, r->theta, 0, r->rot_dim);
      owl::kv_cache_write_(k, v, L.kc, L.vc, pos0);
      owl::Tensor att = owl::attn_kv(qgp.first, L.kc, L.vc, nH, nKV, D, pos0, r->scale);
      owl::sigmoid_mul_(att, qgp.second);
      mix = apply_lora_prefill(
          att, owl::matmul_gguf(att, L.wo, H, qd, L.to, nullptr), L.lora[3]);
    }
    h = owl::add(h, mix);
    owl::Tensor xn2 = owl::rms_norm(h, L.ln2, r->eps);
    owl::Tensor g = apply_lora_prefill(
        xn2, owl::matmul_gguf(xn2, L.wgate, F, H, L.tgate, nullptr), L.lora[4]);
    owl::Tensor u = apply_lora_prefill(
        xn2, owl::matmul_gguf(xn2, L.wup, F, H, L.tup, nullptr), L.lora[5]);
    owl::Tensor f = owl::silu_mul(g, u);
    owl::Tensor dn = apply_lora_prefill(
        f, owl::matmul_gguf(f, L.wdown, H, F, L.tdown, nullptr), L.lora[6]);
    h = owl::add(h, dn);
    if ((i % 6) == 5 && i + 1 < r->n_layers) ctx.submit();
  }
  return h;
}

void copy_q35_state(OwlQwen35Runner* r, bool to_snap) {
  std::size_t idx = 0;
  for (const auto& L : r->layers) {
    if (L.attn) continue;
    for (int k = 0; k < 2; ++k) {
      const owl::Tensor& live = (k == 0) ? L.conv_state : L.ssm_state;
      auto& vec = (k == 0) ? r->snap_conv : r->snap_ssm;
      if (to_snap && vec.size() <= idx) {
        vec.push_back(owl::tensor_zeros(r->ctx, live.shape(), live.dtype(), false));
      }
      const owl::Tensor& dst = to_snap ? vec[idx] : live;
      const owl::Tensor& src = to_snap ? live : vec[idx];
      const std::int64_t n = live.numel();
      struct { int n; } pc{static_cast<int>(
          (live.dtype() == owl::DType::Float16) ? ((n + 1) / 2) : n)};
      r->ctx->dispatch("copy", {src.buffer().get(), dst.buffer().get()}, &pc, sizeof(pc),
                       static_cast<std::uint32_t>((pc.n + 255) / 256), 1u, 1u, 1u << 1);
    }
    ++idx;
  }
}
}  // namespace

int owl_qwen35_snapshot_state(OwlQwen35Runner* r) {
  if (!r) return -1;
  try {
    copy_q35_state(r, true);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_qwen35_restore_state(OwlQwen35Runner* r) {
  if (!r || r->snap_conv.empty()) return -1;
  try {
    copy_q35_state(r, false);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_qwen35_prefill(OwlQwen35Runner* r, const int* token_ids, int T, int pos0, float* out_logits) {
  if (!r || !token_ids || T <= 0 || T > 1024 || !out_logits) return -1;
  try {
    owl::Tensor h = q35_forward_layers(r, token_ids, T, pos0);
    owl::Tensor h_last = (T > 1) ? owl::slice_rows(h, T - 1, 1) : h;
    h_last = owl::rms_norm(h_last, r->final_norm, r->eps);
    owl::Tensor logits =
        owl::matmul_gguf(h_last, r->lm_head_w, r->vocab, r->hidden, r->lm_head_type, nullptr);
    logits.download(out_logits, static_cast<std::size_t>(r->vocab) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_qwen35_verify_batch(OwlQwen35Runner* r, const int* token_ids, int K, int pos0,
                            int* out_argmax_ids) {
  if (!r || !token_ids || K <= 0 || K > 1024) return -1;
  try {
    owl::Tensor h = q35_forward_layers(r, token_ids, K, pos0);
    if (!out_argmax_ids) {
      r->ctx->submit();
      return 0;
    }
    h = owl::rms_norm(h, r->final_norm, r->eps);
    owl::Tensor logits =
        owl::matmul_gguf(h, r->lm_head_w, r->vocab, r->hidden, r->lm_head_type, nullptr);
    argmax_rows_to_host(*r->ctx, logits, K, r->vocab, r->pval, r->pidx_host, r->out_ids_host,
                        out_argmax_ids);
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

// ---------------------------------------------------------------------------
// Compiled NHWC FP16 Vision/YOLO Graph Runner
// ---------------------------------------------------------------------------

struct OwlVisionRunner {
  struct Op {
    std::string shader;
    std::vector<std::shared_ptr<owl::Buffer>> owned_bufs;  // W, optional Bias
    std::vector<const owl::Buffer*> bindings;
    std::uint8_t pc[96]{};
    std::uint32_t pc_size = 0;
    std::uint32_t gx = 1, gy = 1, gz = 1;
    std::uint32_t write_mask = 0;
  };
  struct OutputSpec {
    const owl::Buffer* src = nullptr;
    int hw = 0, c = 0, in_off = 0, in_stride = 0, dst_offset = 0;
  };

  std::shared_ptr<owl::Context> ctx;
  int in_c = 0, in_h = 0, in_w = 0, in_c_pad = 0, total_out = 0;
  std::shared_ptr<owl::Buffer> in_host_buf;
  std::shared_ptr<owl::Buffer> out_host_buf;
  std::vector<std::shared_ptr<owl::Buffer>> bufs;
  std::vector<Op> ops;
  std::vector<OutputSpec> outputs;
};

namespace {

inline std::uint16_t vision_f32_to_f16(float value) {
  std::uint32_t f = 0;
  std::memcpy(&f, &value, sizeof(f));
  const std::uint32_t sign = (f >> 16) & 0x8000u;
  const std::uint32_t rest = f & 0x7FFFFFFFu;
  if (rest >= 0x7F800000u) {
    if (rest > 0x7F800000u) return static_cast<std::uint16_t>(sign | 0x7E00u);
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  if (rest < 0x33000000u) return static_cast<std::uint16_t>(sign);
  if (rest < 0x38800000u) {
    const std::uint32_t mant = 0x00800000u | (rest & 0x007FFFFFu);
    const std::uint32_t shift = 126u - (rest >> 23);
    const std::uint32_t sub = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1u);
    const std::uint32_t round_up = (rem > half || (rem == half && (sub & 1u))) ? 1u : 0u;
    return static_cast<std::uint16_t>(sign | (sub + round_up));
  }
  const std::uint32_t rounded = rest + 0x00000FFFu + ((rest >> 13) & 1u);
  if (rounded >= 0x47800000u) return static_cast<std::uint16_t>(sign | 0x7C00u);
  return static_cast<std::uint16_t>(sign | ((rounded - 0x38000000u) >> 13));
}

inline int align_up_int(int v, int a) { return ((v + a - 1) / a) * a; }
inline std::uint32_t div_ceil_u32(int v, int d) {
  return static_cast<std::uint32_t>((v + d - 1) / d);
}

bool valid_vision_buf(const OwlVisionRunner* r, int idx) {
  return r && idx >= 0 && static_cast<std::size_t>(idx) < r->bufs.size() && r->bufs[idx];
}

template <typename PushT>
void set_op_pc(OwlVisionRunner::Op& op, const PushT& pc) {
  static_assert(sizeof(PushT) <= sizeof(op.pc), "push constant overflow");
  std::memcpy(op.pc, &pc, sizeof(PushT));
  op.pc_size = static_cast<std::uint32_t>(sizeof(PushT));
}

}  // namespace

OwlVisionRunner* owl_vision_runner_create(OwlContext* ctx, int in_c, int in_h, int in_w,
                                          int total_out_floats) {
  if (!ctx || in_c <= 0 || in_h <= 0 || in_w <= 0 || total_out_floats <= 0) {
    set_error("invalid owl_vision_runner_create arguments");
    return nullptr;
  }
  try {
    g_error.clear();
    auto* r = new OwlVisionRunner();
    r->ctx = ctx->ctx;
    r->in_c = in_c;
    r->in_h = in_h;
    r->in_w = in_w;
    r->in_c_pad = align_up_int(in_c, 16);
    r->total_out = total_out_floats;

    const std::size_t in_bytes =
        static_cast<std::size_t>(in_c) * static_cast<std::size_t>(in_h) *
        static_cast<std::size_t>(in_w) * sizeof(float);
    const std::size_t out_bytes =
        static_cast<std::size_t>(total_out_floats) * sizeof(float);
    r->in_host_buf = r->ctx->create_buffer(in_bytes, false);
    r->out_host_buf = r->ctx->create_buffer(out_bytes, false);

    const std::size_t dev_in_elems =
        static_cast<std::size_t>(in_h) * static_cast<std::size_t>(in_w) *
        static_cast<std::size_t>(r->in_c_pad);
    auto buf0 = r->ctx->create_buffer(dev_in_elems * sizeof(std::uint16_t), true);
    r->bufs.push_back(std::move(buf0));
    return r;
  } catch (const std::exception& e) {
    set_error(e);
    return nullptr;
  }
}

void owl_vision_runner_destroy(OwlVisionRunner* r) { delete r; }

int owl_vision_runner_alloc_buf(OwlVisionRunner* r, int h, int w, int c_stride) {
  if (!r || h <= 0 || w <= 0 || c_stride <= 0 || (c_stride % 8) != 0) {
    set_error("invalid owl_vision_runner_alloc_buf arguments");
    return -1;
  }
  try {
    const std::size_t elems = static_cast<std::size_t>(h) * static_cast<std::size_t>(w) *
                              static_cast<std::size_t>(c_stride);
    auto buf = r->ctx->create_buffer(elems * sizeof(std::uint16_t), true);
    const int n_words = static_cast<int>((elems * sizeof(std::uint16_t) + 3) / 4);
    struct {
      int n;
    } zpc{n_words};
    r->ctx->dispatch("zero", {buf.get()}, &zpc, sizeof(zpc), div_ceil_u32(n_words, 256), 1u, 1u,
                     1u);
    r->ctx->submit();
    const int id = static_cast<int>(r->bufs.size());
    r->bufs.push_back(std::move(buf));
    return id;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_vision_runner_add_conv2d(
    OwlVisionRunner* r, int in_buf, int in_off, int in_stride, int out_buf, int out_off,
    int out_stride, int skip_buf, int skip_off, int skip_stride, int h, int w, int c_in, int c_out,
    int kh, int kw, int stride, int pad, int groups, int act, const float* w_f32,
    const float* bias_f32) {
  if (!valid_vision_buf(r, in_buf) || !valid_vision_buf(r, out_buf) || !w_f32 || h <= 0 ||
      w <= 0 || c_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0) {
    set_error("invalid owl_vision_runner_add_conv2d arguments");
    return -1;
  }
  if ((in_off & 7) != 0 || (in_stride & 7) != 0 || (out_off & 7) != 0 || (out_stride & 7) != 0) {
    set_error("owl_vision_runner_add_conv2d requires 8-channel-aligned offsets/strides");
    return -1;
  }
  if (skip_buf >= 0 && (!valid_vision_buf(r, skip_buf) || (skip_off & 7) != 0 ||
                        (skip_stride & 7) != 0)) {
    set_error("invalid skip buffer in owl_vision_runner_add_conv2d");
    return -1;
  }
  try {
    const int h_out = (h + 2 * pad - kh) / stride + 1;
    const int w_out = (w + 2 * pad - kw) / stride + 1;
    const int hw_out = h_out * w_out;
    const int has_bias = bias_f32 != nullptr ? 1 : 0;
    const int act_skip = (act & 3) | (skip_buf >= 0 ? 4 : 0);

    if (groups == c_in && c_out == c_in) {
      const int c_pad = align_up_int(c_out, 8);
      std::vector<std::uint16_t> w_pack(
          static_cast<std::size_t>(kh) * static_cast<std::size_t>(kw) *
          static_cast<std::size_t>(c_pad),
          0);
      for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
          for (int c = 0; c < c_out; ++c) {
            const float val = w_f32[((c * kh + ky) * kw) + kx];
            w_pack[((ky * kw + kx) * c_pad) + c] = vision_f32_to_f16(val);
          }
        }
      }
      auto w_dev = r->ctx->create_buffer(w_pack.size() * sizeof(std::uint16_t), true);
      r->ctx->upload(*w_dev, w_pack.data(), w_pack.size() * sizeof(std::uint16_t));

      std::shared_ptr<owl::Buffer> b_dev;
      if (has_bias) {
        std::vector<float> b_pad(static_cast<std::size_t>(c_pad), 0.0f);
        std::memcpy(b_pad.data(), bias_f32, static_cast<std::size_t>(c_out) * sizeof(float));
        b_dev = r->ctx->create_buffer(b_pad.size() * sizeof(float), true);
        r->ctx->upload(*b_dev, b_pad.data(), b_pad.size() * sizeof(float));
      }

      OwlVisionRunner::Op op;
      op.shader = "dwconv2d_nhwc_f16";
      const owl::Buffer* in_ptr = r->bufs[in_buf].get();
      const owl::Buffer* w_ptr = w_dev.get();
      const owl::Buffer* out_ptr = r->bufs[out_buf].get();
      const owl::Buffer* b_ptr = b_dev ? b_dev.get() : w_ptr;
      const owl::Buffer* sk_ptr = (skip_buf >= 0) ? r->bufs[skip_buf].get() : w_ptr;
      op.owned_bufs.push_back(std::move(w_dev));
      if (b_dev) op.owned_bufs.push_back(std::move(b_dev));
      op.bindings = {in_ptr, w_ptr, out_ptr, b_ptr, sk_ptr};
      struct {
        int H, W, H_out, W_out, HW_out, C, C_pad, KH, KW, stride, pad;
        int in_off, in_stride, out_off, out_stride, skip_off, skip_stride, has_bias, act_skip;
      } pc{h, w, h_out, w_out, hw_out, c_out, c_pad, kh, kw, stride, pad, in_off, in_stride,
           out_off, out_stride, skip_buf >= 0 ? skip_off : 0, skip_buf >= 0 ? skip_stride : 0,
           has_bias, act_skip};
      set_op_pc(op, pc);
      op.gx = div_ceil_u32(hw_out * ((c_out + 3) / 4), 256);
      op.write_mask = 1u << 2;
      r->ops.push_back(std::move(op));
      return 0;
    }

    if (groups != 1) {
      set_error("owl_vision_runner_add_conv2d only supports groups==1 or depthwise");
      return -1;
    }

    const bool is_1x1 = (kh == 1 && kw == 1 && stride == 1 && pad == 0);
    int bm = 64, bn = 64;
    const char* variant = nullptr;
    if (hw_out < 1600) {
      bm = 32;
      bn = 32;
      variant = is_1x1 ? "conv1x1_nhwc_32x32" : "conv2d_nhwc_32x32";
    } else if (c_out >= 64 && (c_out % 64) == 0) {
      bm = 64;
      bn = 64;
      variant = is_1x1 ? "conv1x1_nhwc_64x64" : "conv2d_nhwc_64x64";
    } else {
      bm = 64;
      bn = 32;
      variant = is_1x1 ? "conv1x1_nhwc_64x32" : "conv2d_nhwc_64x32";
    }

    const int c_in_pad = align_up_int(c_in, 16);
    if (in_off + c_in_pad > in_stride) {
      set_error("owl_vision_runner_add_conv2d: in_off + align16(c_in) exceeds in_stride");
      return -1;
    }
    const int ci_blocks = c_in_pad / 16;
    const int c_out_pad = align_up_int(c_out, bn);
    const int ns = kh * kw * ci_blocks;
    std::vector<std::uint16_t> w_pack(
        static_cast<std::size_t>(ns) * static_cast<std::size_t>(c_out_pad) * 16u, 0);
    for (int ky = 0; ky < kh; ++ky) {
      for (int kx = 0; kx < kw; ++kx) {
        for (int cb = 0; cb < ci_blocks; ++cb) {
          const int s = ((ky * kw + kx) * ci_blocks) + cb;
          const std::size_t slice_base =
              static_cast<std::size_t>(s) * static_cast<std::size_t>(c_out_pad) * 16u;
          for (int co = 0; co < c_out; ++co) {
            const std::size_t dst_base = slice_base + static_cast<std::size_t>(co) * 16u;
            for (int kk = 0; kk < 16; ++kk) {
              const int ci = cb * 16 + kk;
              if (ci < c_in) {
                const float val = w_f32[(((co * c_in + ci) * kh + ky) * kw) + kx];
                w_pack[dst_base + static_cast<std::size_t>(kk)] = vision_f32_to_f16(val);
              }
            }
          }
        }
      }
    }
    auto w_dev = r->ctx->create_buffer(w_pack.size() * sizeof(std::uint16_t), true);
    r->ctx->upload(*w_dev, w_pack.data(), w_pack.size() * sizeof(std::uint16_t));

    std::shared_ptr<owl::Buffer> b_dev;
    if (has_bias) {
      std::vector<float> b_pad(static_cast<std::size_t>(c_out_pad), 0.0f);
      std::memcpy(b_pad.data(), bias_f32, static_cast<std::size_t>(c_out) * sizeof(float));
      b_dev = r->ctx->create_buffer(b_pad.size() * sizeof(float), true);
      r->ctx->upload(*b_dev, b_pad.data(), b_pad.size() * sizeof(float));
    }

    OwlVisionRunner::Op op;
    op.shader = variant;
    const owl::Buffer* in_ptr = r->bufs[in_buf].get();
    const owl::Buffer* w_ptr = w_dev.get();
    const owl::Buffer* out_ptr = r->bufs[out_buf].get();
    const owl::Buffer* b_ptr = b_dev ? b_dev.get() : w_ptr;
    const owl::Buffer* sk_ptr = (skip_buf >= 0) ? r->bufs[skip_buf].get() : w_ptr;
    op.owned_bufs.push_back(std::move(w_dev));
    if (b_dev) op.owned_bufs.push_back(std::move(b_dev));
    op.bindings = {in_ptr, w_ptr, out_ptr, b_ptr, sk_ptr};
    struct {
      int H, W, H_out, W_out, HW_out, C_in_pad, C_out, C_out_pad, KH, KW, stride, pad;
      int in_off, in_stride, out_off, out_stride, skip_off, skip_stride, has_bias, act_skip;
    } pc{h, w, h_out, w_out, hw_out, c_in_pad, c_out, c_out_pad, kh, kw, stride, pad, in_off,
         in_stride, out_off, out_stride, skip_buf >= 0 ? skip_off : 0,
         skip_buf >= 0 ? skip_stride : 0, has_bias, act_skip};
    set_op_pc(op, pc);
    op.gx = static_cast<std::uint32_t>(c_out_pad / bn);
    op.gy = div_ceil_u32(hw_out, bm);
    op.write_mask = 1u << 2;
    r->ops.push_back(std::move(op));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_vision_runner_add_maxpool2d(OwlVisionRunner* r, int in_buf, int in_off, int in_stride,
                                    int out_buf, int out_off, int out_stride, int h, int w, int c,
                                    int k, int stride, int pad) {
  if (!valid_vision_buf(r, in_buf) || !valid_vision_buf(r, out_buf) || h <= 0 || w <= 0 ||
      c <= 0 || k <= 0 || stride <= 0) {
    set_error("invalid owl_vision_runner_add_maxpool2d arguments");
    return -1;
  }
  try {
    const int h_out = (h + 2 * pad - k) / stride + 1;
    const int w_out = (w + 2 * pad - k) / stride + 1;
    OwlVisionRunner::Op op;
    op.shader = "maxpool2d_nhwc_f16";
    op.bindings = {r->bufs[in_buf].get(), r->bufs[out_buf].get()};
    struct {
      int H, W, H_out, W_out, C, K, stride, pad, in_off, in_stride, out_off, out_stride;
    } pc{h, w, h_out, w_out, c, k, stride, pad, in_off, in_stride, out_off, out_stride};
    set_op_pc(op, pc);
    op.gx = div_ceil_u32(h_out * w_out * ((c + 3) / 4), 256);
    op.write_mask = 1u << 1;
    r->ops.push_back(std::move(op));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_vision_runner_add_upsample2d(OwlVisionRunner* r, int in_buf, int in_off, int in_stride,
                                     int out_buf, int out_off, int out_stride, int h, int w,
                                     int c, int scale) {
  if (!valid_vision_buf(r, in_buf) || !valid_vision_buf(r, out_buf) || h <= 0 || w <= 0 ||
      c <= 0 || scale <= 0) {
    set_error("invalid owl_vision_runner_add_upsample2d arguments");
    return -1;
  }
  try {
    OwlVisionRunner::Op op;
    op.shader = "upsample2d_nhwc_f16";
    op.bindings = {r->bufs[in_buf].get(), r->bufs[out_buf].get()};
    struct {
      int H, W, C, scale, in_off, in_stride, out_off, out_stride;
    } pc{h, w, c, scale, in_off, in_stride, out_off, out_stride};
    set_op_pc(op, pc);
    op.gx = div_ceil_u32((h * scale) * (w * scale) * ((c + 3) / 4), 256);
    op.write_mask = 1u << 1;
    r->ops.push_back(std::move(op));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_vision_runner_add_copy_slice(OwlVisionRunner* r, int in_buf, int in_off, int in_stride,
                                     int out_buf, int out_off, int out_stride, int h, int w,
                                     int c) {
  if (!valid_vision_buf(r, in_buf) || !valid_vision_buf(r, out_buf) || h <= 0 || w <= 0 ||
      c <= 0) {
    set_error("invalid owl_vision_runner_add_copy_slice arguments");
    return -1;
  }
  try {
    OwlVisionRunner::Op op;
    op.shader = "copy_slice_nhwc_f16";
    op.bindings = {r->bufs[in_buf].get(), r->bufs[out_buf].get()};
    struct {
      int HW, C, in_off, in_stride, out_off, out_stride;
    } pc{h * w, c, in_off, in_stride, out_off, out_stride};
    set_op_pc(op, pc);
    op.gx = div_ceil_u32(h * w * ((c + 3) / 4), 256);
    op.write_mask = 1u << 1;
    r->ops.push_back(std::move(op));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_vision_runner_add_add(OwlVisionRunner* r, int a_buf, int a_off, int a_stride, int b_buf,
                              int b_off, int b_stride, int out_buf, int out_off, int out_stride,
                              int h, int w, int c) {
  if (!valid_vision_buf(r, a_buf) || !valid_vision_buf(r, b_buf) || !valid_vision_buf(r, out_buf) ||
      h <= 0 || w <= 0 || c <= 0) {
    set_error("invalid owl_vision_runner_add_add arguments");
    return -1;
  }
  try {
    OwlVisionRunner::Op op;
    op.shader = "add_nhwc_f16";
    op.bindings = {r->bufs[a_buf].get(), r->bufs[b_buf].get(), r->bufs[out_buf].get()};
    struct {
      int HW, C, a_off, a_stride, b_off, b_stride, out_off, out_stride;
    } pc{h * w, c, a_off, a_stride, b_off, b_stride, out_off, out_stride};
    set_op_pc(op, pc);
    op.gx = div_ceil_u32(h * w * ((c + 3) / 4), 256);
    op.write_mask = 1u << 2;
    r->ops.push_back(std::move(op));
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}

int owl_vision_runner_add_output(OwlVisionRunner* r, int in_buf, int in_off, int in_stride, int h,
                                 int w, int c, int dst_offset) {
  if (!valid_vision_buf(r, in_buf) || h <= 0 || w <= 0 || c <= 0 || dst_offset < 0 ||
      dst_offset + c * h * w > r->total_out) {
    set_error("invalid owl_vision_runner_add_output arguments");
    return -1;
  }
  OwlVisionRunner::OutputSpec spec;
  spec.src = r->bufs[in_buf].get();
  spec.hw = h * w;
  spec.c = c;
  spec.in_off = in_off;
  spec.in_stride = in_stride;
  spec.dst_offset = dst_offset;
  r->outputs.push_back(spec);
  return 0;
}

int owl_vision_runner_run(OwlVisionRunner* r, const float* in_nchw, float* out_flat) {
  if (!r) {
    set_error("null OwlVisionRunner");
    return -1;
  }
  try {
    if (in_nchw != nullptr) {
      if (r->ctx->recording()) r->ctx->flush();
      const std::size_t in_bytes =
          static_cast<std::size_t>(r->in_c) * static_cast<std::size_t>(r->in_h) *
          static_cast<std::size_t>(r->in_w) * sizeof(float);
      std::memcpy(r->in_host_buf->mapped(), in_nchw, in_bytes);
      struct {
        int C, HW, C_pad;
      } npc{r->in_c, r->in_h * r->in_w, r->in_c_pad};
      r->ctx->dispatch("nchw_f32_to_nhwc_f16", {r->in_host_buf.get(), r->bufs[0].get()}, &npc,
                       sizeof(npc), div_ceil_u32(r->in_h * r->in_w, 256), 1u, 1u, 1u << 1);
    }

    for (const auto& op : r->ops) {
      r->ctx->dispatch(op.shader.c_str(), op.bindings, op.pc, op.pc_size, op.gx, op.gy, op.gz,
                       op.write_mask);
    }

    if (out_flat != nullptr) {
      for (const auto& out : r->outputs) {
        struct {
          int HW, C, in_off, in_stride, dst_offset;
        } opc{out.hw, out.c, out.in_off, out.in_stride, out.dst_offset};
        r->ctx->dispatch("nhwc_f16_to_nchw_f32", {out.src, r->out_host_buf.get()}, &opc, sizeof(opc),
                         div_ceil_u32(out.c * out.hw, 256), 1u, 1u, 1u << 1);
      }
    }

    r->ctx->flush();

    if (out_flat != nullptr) {
      const std::size_t out_bytes = static_cast<std::size_t>(r->total_out) * sizeof(float);
      std::memcpy(out_flat, r->out_host_buf->mapped(), out_bytes);
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e);
    return -1;
  }
}
