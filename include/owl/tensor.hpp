#pragma once

#include "owl/vulkan.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace owl {

enum class DType : std::uint32_t { Float32 = 0, Int32 = 1, Float16 = 2, Int8 = 3 };

std::size_t dtype_size(DType dtype);
const char* dtype_name(DType dtype);

struct Node;
class Tensor;

Tensor make_tensor(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                   bool requires_grad = false);
Tensor tensor_from_host(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                        const void* data, bool requires_grad = false);
Tensor tensor_zeros(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                    bool requires_grad = false);
Tensor tensor_full(std::shared_ptr<Context> ctx, std::vector<std::int64_t> shape, DType dtype,
                   float value, bool requires_grad = false);

class Tensor {
 public:
  Tensor() = default;
  explicit Tensor(std::shared_ptr<Node> node) : node_(std::move(node)) {}

  bool valid() const { return node_ != nullptr; }
  Context& context() const;
  std::shared_ptr<Context> context_ptr() const;
  const std::vector<std::int64_t>& shape() const;
  std::size_t numel() const;
  std::size_t bytes() const;
  DType dtype() const;
  bool requires_grad() const;
  void set_requires_grad(bool value);

  const std::shared_ptr<Buffer>& buffer() const;
  std::shared_ptr<Buffer> buffer_ptr() const;
  const Node& node() const { return *node_; }
  std::shared_ptr<Node> node_ptr() const { return node_; }

  Tensor grad() const;
  void set_grad(const Tensor& grad);
  bool has_grad() const;
  void zero_grad();

  void upload(const void* data, std::size_t bytes, std::size_t offset = 0);
  void download(void* data, std::size_t bytes, std::size_t offset = 0) const;
  std::vector<float> to_float_vector() const;
  std::vector<int> to_int_vector() const;
  float item() const;

  void backward();
  void backward(const Tensor& seed);

  const std::vector<Tensor>& parents() const;
  void set_backward(std::function<void()> fn);
  void add_parent(const Tensor& parent);

  Tensor reshaped(std::vector<std::int64_t> shape) const;  // view, no copy
  // Same buffer, no autograd links. Backward closures must capture detached
  // aliases of their own outputs: capturing the output itself makes the node
  // own a closure that owns the node, which leaks the whole upstream graph.
  Tensor detached() const;

  // True for tensors not produced by a differentiable op (parameters, frozen
  // weights, uploaded inputs).
  bool is_leaf() const;
  // Cached fp16 copy (used by mixed-precision matmul) and the buffer version it
  // was made from. Freed together with the tensor.
  Tensor fp16_cache() const;
  std::uint64_t fp16_cache_version() const;
  void set_fp16_cache(const Tensor& copy, std::uint64_t version) const;

  // Debug helper: name is used by the profiler and error messages.
  void set_name(std::string name) const;
  const std::string& name() const;

 private:
  std::shared_ptr<Node> node_;
};

Tensor grad_of(Node* node);
void add_inplace(const Tensor& dst, const Tensor& src);
void copy_into(const Tensor& dst, const Tensor& src);
void accumulate_grad(const Tensor& parent, const Tensor& contribution);
// The gradient t owns outright (safe to add into in place), else invalid.
Tensor owned_grad(const Tensor& t);

// Differentiable shape view (no copy). Gradients are reshaped back.
Tensor reshape(const Tensor& x, std::vector<std::int64_t> shape);

}  // namespace owl
