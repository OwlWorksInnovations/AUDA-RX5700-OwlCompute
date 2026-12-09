#include "owl/tensor.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace owl {

Tensor cast(const Tensor& x, DType dtype);

struct Node {
  std::shared_ptr<Context> ctx;
  std::vector<std::int64_t> shape;
  DType dtype = DType::Float32;
  std::shared_ptr<Buffer> buffer;
  bool requires_grad = false;
  std::shared_ptr<Node> grad;
  std::vector<Tensor> parents;
  std::function<void()> backward_fn;
  mutable std::string debug_name;
  mutable std::shared_ptr<Node> fp16_cache;
  mutable std::uint64_t fp16_cache_version = 0;
  // Gradient nodes only: the buffer is shared with another tensor (borrowed
  // instead of copied), so it must never be written in place.
  bool grad_borrowed = false;
};

std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::Int8:
      return 1;
    case DType::Float16:
      return 2;
    case DType::Float32:
    case DType::Int32:
      return 4;
  }
  return 4;
}

const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::Float32: return "float32";
    case DType::Int32: return "int32";
    case DType::Float16: return "float16";
    case DType::Int8: return "int8";
  }
  return "unknown";
}

namespace {

// IEEE 754 binary16 -> float32.
float half_to_float(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  std::uint32_t mant = h & 0x3FFu;
  std::uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // Subnormal half: normalise.
      std::uint32_t e = 0;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        ++e;
      }
      mant &= 0x3FFu;
      bits = sign | ((127 - 15 - e + 1) << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::size_t shape_numel(const std::vector<std::int64_t>& shape) {
  if (shape.empty()) return 1;
  std::size_t n = 1;
  for (std::int64_t d : shape) {
    if (d <= 0) fail("tensor dimensions must be positive");
    n *= static_cast<std::size_t>(d);
  }
  return n;
}

struct ZeroPush {
  int n;
};

struct FillPush {
  int n;
  float value;
};

struct CopyPush {
  int n;
};

struct AddPush {
  int n;
};

void ensure_same_shape(const Tensor& a, const Tensor& b, const char* op) {
  if (a.shape() != b.shape()) fail(std::string(op) + ": shape mismatch");
  if (a.dtype() != b.dtype()) fail(std::string(op) + ": dtype mismatch");
}

void visit_topo(const std::shared_ptr<Node>& node, std::unordered_set<Node*>& seen,
                std::vector<std::shared_ptr<Node>>& order) {
  if (!node || !seen.insert(node.get()).second) return;
  for (const Tensor& p : node->parents) {
    visit_topo(p.node_ptr(), seen, order);
  }
  order.push_back(node);
}

}  // namespace

Tensor grad_of(Node* node) { return node ? Tensor(node->grad) : Tensor(); }

Tensor owned_grad(const Tensor& t) {
  const std::shared_ptr<Node> n = t.node_ptr();
  if (!n || !n->grad || n->grad->grad_borrowed || !n->grad->buffer) return Tensor();
  return Tensor(n->grad);
}

void accumulate_grad(const Tensor& parent, const Tensor& contribution) {
  if (!parent.requires_grad()) return;
  std::shared_ptr<Node> pn = parent.node_ptr();
  if (!pn->grad) {
    pn->grad = std::make_shared<Node>();
    pn->grad->ctx = pn->ctx;
    pn->grad->shape = pn->shape;
    pn->grad->dtype = DType::Float32;
    pn->grad->requires_grad = false;
    // Take the contribution's buffer instead of copying it. When nothing
    // else can see it (the caller's tensor is the only owner of its node and
    // the node the only owner of the buffer) the grad owns it outright.
    // Otherwise (add's dC goes to both inputs, reshape shares buffers) it is
    // borrowed: copy-on-write, so a later contribution adds out of place.
    const auto& cn = contribution.node_ptr();
    const bool exclusive = cn && cn.use_count() == 1 && cn->buffer &&
                           cn->buffer.use_count() == 1 && cn->parents.empty() &&
                           !cn->backward_fn && cn->dtype == DType::Float32 &&
                           cn->shape == pn->shape;
    const bool borrowable = cn && cn->buffer && cn->dtype == DType::Float32 &&
                            shape_numel(cn->shape) == shape_numel(pn->shape);
    if (exclusive || borrowable) {
      pn->grad->buffer = cn->buffer;
      pn->grad->grad_borrowed = !exclusive;
    } else {
      pn->grad->buffer = pn->ctx->create_buffer(shape_numel(pn->shape) * sizeof(float));
      Tensor dst(pn->grad);
      copy_into(dst, contribution);
    }
  } else if (pn->grad->grad_borrowed) {
    Tensor old(pn->grad);
    auto fresh = pn->ctx->create_buffer(shape_numel(pn->shape) * sizeof(float));
    AddPush pc{static_cast<int>(old.numel())};
    pn->ctx->dispatch("add", {pn->grad->buffer.get(), contribution.buffer().get(), fresh.get()},
                      &pc, sizeof(pc), (static_cast<std::uint32_t>(old.numel()) + 255u) / 256u);
    pn->grad->buffer = fresh;
    pn->grad->grad_borrowed = false;
  } else {
    add_inplace(Tensor(pn->grad), contribution);
  }
}

Tensor make_tensor(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                   bool requires_grad) {
  if (!ctx) fail("null context");
  auto node = std::make_shared<Node>();
  node->ctx = std::move(ctx);
  node->shape = std::move(shape);
  node->dtype = dtype;
  node->requires_grad = requires_grad;
  const std::size_t bytes = shape_numel(node->shape) * dtype_size(dtype);
  node->buffer = node->ctx->create_buffer(bytes);
  return Tensor(node);
}

Tensor tensor_from_host(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                        const void* data, bool requires_grad) {
  Tensor t = make_tensor(std::move(ctx), std::move(shape), dtype, requires_grad);
  if (data && t.bytes() > 0) {
    // Small tensors (token ids, row indices, layouts) go into the command
    // stream instead of waiting for the GPU to drain.
    if (t.bytes() <= 65536 && t.bytes() % 4 == 0)
      t.context().upload_inline(*t.buffer(), data, t.bytes());
    else
      t.upload(data, t.bytes());
  }
  return t;
}

Tensor tensor_zeros(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                    bool requires_grad) {
  return tensor_full(std::move(ctx), std::move(shape), dtype, 0.0f, requires_grad);
}

Tensor tensor_full(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                   float value, bool requires_grad) {
  if (dtype == DType::Float16) {
    Tensor f = tensor_full(ctx, shape, DType::Float32, value, false);
    Tensor h = cast(f, DType::Float16);
    h.set_requires_grad(requires_grad);
    return h;
  }
  Tensor t = make_tensor(std::move(ctx), std::move(shape), dtype, requires_grad);
  if (dtype == DType::Int32) {
    // Integer tensors are normally tiny; use a host transfer for exact bytes.
    std::vector<int> data(static_cast<std::size_t>(t.numel()), static_cast<int>(value));
    t.upload(data.data(), t.bytes());
    return t;
  }
  if (dtype == DType::Int8) {
    std::vector<std::int8_t> data(static_cast<std::size_t>(t.numel()),
                                  static_cast<std::int8_t>(value));
    t.upload(data.data(), t.bytes());
    return t;
  }
  FillPush pc{static_cast<int>(t.numel()), value};
  t.context().dispatch("fill", {t.buffer().get()}, &pc, sizeof(pc),
                       (static_cast<std::uint32_t>(t.numel()) + 255u) / 256u);
  return t;
}

Context& Tensor::context() const {
  if (!node_) fail("invalid tensor");
  return *node_->ctx;
}

std::shared_ptr<Context> Tensor::context_ptr() const {
  if (!node_) fail("invalid tensor");
  return node_->ctx;
}

const std::vector<std::int64_t>& Tensor::shape() const {
  if (!node_) fail("invalid tensor");
  return node_->shape;
}

std::size_t Tensor::numel() const {
  if (!node_) fail("invalid tensor");
  return shape_numel(node_->shape);
}

std::size_t Tensor::bytes() const { return numel() * dtype_size(dtype()); }

DType Tensor::dtype() const {
  if (!node_) fail("invalid tensor");
  return node_->dtype;
}

bool Tensor::requires_grad() const { return node_ && node_->requires_grad; }

void Tensor::set_requires_grad(bool value) {
  if (!node_) fail("invalid tensor");
  node_->requires_grad = value;
}

const std::shared_ptr<Buffer>& Tensor::buffer() const {
  if (!node_) fail("invalid tensor");
  return node_->buffer;
}

std::shared_ptr<Buffer> Tensor::buffer_ptr() const {
  if (!node_) fail("invalid tensor");
  return node_->buffer;
}

Tensor Tensor::grad() const {
  if (!node_) fail("invalid tensor");
  return Tensor(node_->grad);
}

void Tensor::set_grad(const Tensor& grad) {
  if (!node_) fail("invalid tensor");
  node_->grad = grad.node_;
}

bool Tensor::has_grad() const { return node_ && node_->grad != nullptr; }

void Tensor::zero_grad() {
  if (!node_ || !node_->requires_grad) return;
  if (!node_->grad || node_->grad->grad_borrowed) {
    node_->grad = std::make_shared<Node>();
    node_->grad->ctx = node_->ctx;
    node_->grad->shape = node_->shape;
    node_->grad->dtype = DType::Float32;
    node_->grad->buffer = node_->ctx->create_buffer(numel() * sizeof(float));
    node_->grad->requires_grad = false;
    FillPush pc{static_cast<int>(numel()), 0.0f};
    node_->ctx->dispatch("fill", {node_->grad->buffer.get()}, &pc, sizeof(pc),
                         (static_cast<std::uint32_t>(numel()) + 255u) / 256u);
  } else {
    ZeroPush pc{static_cast<int>(numel())};
    node_->ctx->dispatch("zero", {node_->grad->buffer.get()}, &pc, sizeof(pc),
                         (static_cast<std::uint32_t>(numel()) + 255u) / 256u);
  }
}

void Tensor::upload(const void* data, std::size_t bytes, std::size_t offset) {
  if (node_ && node_->buffer) node_->buffer->bump_version();
  context().upload(*buffer(), data, bytes, offset);
}

void Tensor::download(void* data, std::size_t bytes, std::size_t offset) const {
  context().download(*buffer(), data, bytes, offset);
}

std::vector<float> Tensor::to_float_vector() const {
  if (dtype() == DType::Float16) {
    std::vector<std::uint16_t> raw(numel());
    if (!raw.empty()) download(raw.data(), raw.size() * sizeof(std::uint16_t));
    std::vector<float> data(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) data[i] = half_to_float(raw[i]);
    return data;
  }
  if (dtype() != DType::Float32) fail("to_float_vector on non-float tensor");
  std::vector<float> data(numel());
  if (!data.empty()) download(data.data(), data.size() * sizeof(float));
  return data;
}

std::vector<int> Tensor::to_int_vector() const {
  if (dtype() != DType::Int32) fail("to_int_vector on non-int tensor");
  std::vector<int> data(numel());
  if (!data.empty()) download(data.data(), data.size() * sizeof(int));
  return data;
}

float Tensor::item() const {
  if (numel() != 1) fail("item() requires a scalar tensor");
  if (dtype() == DType::Float16) {
    std::uint16_t h = 0;
    download(&h, sizeof(h));
    return half_to_float(h);
  }
  if (dtype() == DType::Int32) {
    int v = 0;
    download(&v, sizeof(v));
    return static_cast<float>(v);
  }
  float value = 0.0f;
  download(&value, sizeof(value));
  return value;
}

void Tensor::backward() {
  if (!node_ || !node_->requires_grad) fail("backward on tensor that does not require grad");
  if (!node_->grad) {
    node_->grad = std::make_shared<Node>();
    node_->grad->ctx = node_->ctx;
    node_->grad->shape = node_->shape;
    node_->grad->dtype = DType::Float32;
    node_->grad->buffer = node_->ctx->create_buffer(numel() * sizeof(float));
    node_->grad->requires_grad = false;
    FillPush pc{static_cast<int>(numel()), 1.0f};
    node_->ctx->dispatch("fill", {node_->grad->buffer.get()}, &pc, sizeof(pc),
                         (static_cast<std::uint32_t>(numel()) + 255u) / 256u);
  }

  std::unordered_set<Node*> seen;
  std::vector<std::shared_ptr<Node>> order;
  visit_topo(node_, seen, order);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    if ((*it)->backward_fn) (*it)->backward_fn();
  }
}

void Tensor::backward(const Tensor& seed) {
  set_grad(seed);
  backward();
}

const std::vector<Tensor>& Tensor::parents() const {
  if (!node_) fail("invalid tensor");
  return node_->parents;
}

void Tensor::set_backward(std::function<void()> fn) {
  if (!node_) fail("invalid tensor");
  node_->backward_fn = std::move(fn);
}

void Tensor::add_parent(const Tensor& parent) {
  if (!node_) fail("invalid tensor");
  node_->parents.push_back(parent);
}

Tensor Tensor::reshaped(std::vector<std::int64_t> shape) const {
  if (shape_numel(shape) != numel()) fail("reshape changes element count");
  auto node = std::make_shared<Node>();
  node->ctx = node_->ctx;
  node->shape = std::move(shape);
  node->dtype = node_->dtype;
  node->buffer = node_->buffer;
  node->requires_grad = false;
  return Tensor(node);
}

Tensor reshape(const Tensor& x, std::vector<std::int64_t> shape) {
  if (shape_numel(shape) != x.numel()) fail("reshape changes element count");
  auto node = std::make_shared<Node>();
  node->ctx = x.context_ptr();
  node->shape = std::move(shape);
  node->dtype = x.dtype();
  node->buffer = x.buffer_ptr();
  node->requires_grad = x.requires_grad();
  Tensor out(node);
  if (x.requires_grad()) {
    out.add_parent(x);
    Node* out_node = node.get();
    Tensor X = x;
    out.set_backward([X, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      accumulate_grad(X, reshape(dy, X.shape()));
    });
  }
  return out;
}

void Tensor::set_name(std::string name) const {
  if (node_) node_->debug_name = std::move(name);
}

const std::string& Tensor::name() const {
  static const std::string empty;
  return node_ ? node_->debug_name : empty;
}

Tensor Tensor::detached() const {
  if (!node_) return Tensor();
  auto n = std::make_shared<Node>();
  n->ctx = node_->ctx;
  n->shape = node_->shape;
  n->dtype = node_->dtype;
  n->buffer = node_->buffer;
  return Tensor(n);
}

bool Tensor::is_leaf() const {
  return node_ && node_->parents.empty() && !node_->backward_fn;
}

Tensor Tensor::fp16_cache() const {
  return node_ && node_->fp16_cache ? Tensor(node_->fp16_cache) : Tensor();
}

std::uint64_t Tensor::fp16_cache_version() const {
  return node_ ? node_->fp16_cache_version : 0;
}

void Tensor::set_fp16_cache(const Tensor& copy, std::uint64_t version) const {
  if (!node_) return;
  node_->fp16_cache = copy.node_ptr();
  node_->fp16_cache_version = version;
}

void copy_into(const Tensor& dst, const Tensor& src) {
  ensure_same_shape(dst, src, "copy");
  dst.buffer()->bump_version();
  const std::uint32_t groups = (static_cast<std::uint32_t>(dst.numel()) + 255u) / 256u;
  CopyPush pc{static_cast<int>(dst.numel())};
  dst.context().dispatch("copy", {src.buffer().get(), dst.buffer().get()}, &pc, sizeof(pc),
                         groups);
}

void add_inplace(const Tensor& dst, const Tensor& src) {
  ensure_same_shape(dst, src, "add_");
  dst.buffer()->bump_version();
  const std::uint32_t groups = (static_cast<std::uint32_t>(dst.numel()) + 255u) / 256u;
  AddPush pc{static_cast<int>(dst.numel())};
  dst.context().dispatch("add", {dst.buffer().get(), src.buffer().get(), dst.buffer().get()},
                         &pc, sizeof(pc), groups);
}

}  // namespace owl
