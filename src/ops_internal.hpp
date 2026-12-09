#pragma once
// Helpers shared between ops.cpp and the fused Qwen layer (not public API).

#include "owl/tensor.hpp"

#include <cstdint>
#include <vector>

namespace owl::detail {

// fp32 -> fp16 cast of x * scale (scale > 1 keeps small gradients normal).
Tensor cast_to_f16(const Tensor& x, float scale);

// LoRA weight gradient reduced over rows (lora_grad.comp):
//   out[n * s_n + r * s_r] = alpha * sum_m Y[m, n] * Z[m, zoff(n) + r]
Tensor lora_weight_grad(const Tensor& y, const Tensor& z, std::int64_t M, std::int64_t N,
                        std::int64_t ldy, int R, int ldz, float alpha, int s_n, int s_r,
                        const std::vector<std::int64_t>& shape, int pair = 0,
                        std::int64_t seg1 = -1, std::int64_t seg2 = -1);

// lora_weight_grad added straight into param's gradient when param owns one
// (no separate result tensor and add); otherwise accumulate_grad.
void lora_weight_grad_acc(const Tensor& param, const Tensor& y, const Tensor& z, std::int64_t M,
                          std::int64_t N, std::int64_t ldy, int R, int ldz, float alpha, int s_n,
                          int s_r, const std::vector<std::int64_t>& shape, int pair = 0,
                          std::int64_t seg1 = -1, std::int64_t seg2 = -1);

// out (+)= column sums of x [rows, cols].
void sum_rows_into(const Tensor& x, const Tensor& out, bool accumulate);

// Loss scale applied to gradients before an fp16 cast.
float grad_scale();

}  // namespace owl::detail
