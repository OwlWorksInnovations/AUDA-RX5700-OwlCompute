#include "owl/nn.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace owl {

namespace {

void gemm(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& c,
          int m, int k, int n) {
  c.assign(static_cast<std::size_t>(m) * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int p = 0; p < k; ++p) {
      const float av = a[static_cast<std::size_t>(i) * k + p];
      for (int j = 0; j < n; ++j) {
        c[static_cast<std::size_t>(i) * n + j] += av * b[static_cast<std::size_t>(p) * n + j];
      }
    }
  }
}

}  // namespace

CpuMlp cpu_mlp_from_weights(const MlpWeights& weights) {
  CpuMlp mlp;
  mlp.weights = weights;
  mlp.dw1.assign(weights.w1.size(), 0.0f);
  mlp.db1.assign(weights.b1.size(), 0.0f);
  mlp.dw2.assign(weights.w2.size(), 0.0f);
  mlp.db2.assign(weights.b2.size(), 0.0f);
  mlp.mw1.assign(weights.w1.size(), 0.0f);
  mlp.mb1.assign(weights.b1.size(), 0.0f);
  mlp.mw2.assign(weights.w2.size(), 0.0f);
  mlp.mb2.assign(weights.b2.size(), 0.0f);
  mlp.vw1.assign(weights.w1.size(), 0.0f);
  mlp.vb1.assign(weights.b1.size(), 0.0f);
  mlp.vw2.assign(weights.w2.size(), 0.0f);
  mlp.vb2.assign(weights.b2.size(), 0.0f);
  return mlp;
}

float cpu_mlp_forward_backward(CpuMlp& mlp, const Dataset& data, bool compute_grad) {
  const int B = data.samples;
  const int I = mlp.weights.inputs;
  const int H = mlp.weights.hidden;
  const int C = mlp.weights.classes;
  if (data.features != I) fail("CPU reference feature mismatch");

  std::vector<float> z1(static_cast<std::size_t>(B) * H);
  std::vector<float> h(static_cast<std::size_t>(B) * H);
  std::vector<float> z2(static_cast<std::size_t>(B) * C);
  std::vector<float> prob(static_cast<std::size_t>(B) * C);

  gemm(data.x, mlp.weights.w1, z1, B, I, H);
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < H; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * H + j;
      z1[idx] += mlp.weights.b1[static_cast<std::size_t>(j)];
      h[idx] = std::max(z1[idx], 0.0f);
    }
  }
  gemm(h, mlp.weights.w2, z2, B, H, C);

  double loss = 0.0;
  for (int i = 0; i < B; ++i) {
    float maxv = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < C; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * C + j;
      z2[idx] += mlp.weights.b2[static_cast<std::size_t>(j)];
      maxv = std::max(maxv, z2[idx]);
    }
    double sum = 0.0;
    for (int j = 0; j < C; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * C + j;
      const double e = std::exp(static_cast<double>(z2[idx] - maxv));
      prob[idx] = static_cast<float>(e);
      sum += e;
    }
    for (int j = 0; j < C; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * C + j;
      prob[idx] = static_cast<float>(static_cast<double>(prob[idx]) / sum);
    }
    const int label = data.y[static_cast<std::size_t>(i)];
    const double p = std::max(static_cast<double>(prob[static_cast<std::size_t>(i) * C + label]),
                              1.0e-30);
    loss += -std::log(p) / static_cast<double>(B);
  }

  if (!compute_grad) return static_cast<float>(loss);

  std::fill(mlp.dw1.begin(), mlp.dw1.end(), 0.0f);
  std::fill(mlp.db1.begin(), mlp.db1.end(), 0.0f);
  std::fill(mlp.dw2.begin(), mlp.dw2.end(), 0.0f);
  std::fill(mlp.db2.begin(), mlp.db2.end(), 0.0f);

  std::vector<float> dlogits(static_cast<std::size_t>(B) * C);
  for (int i = 0; i < B; ++i) {
    const int label = data.y[static_cast<std::size_t>(i)];
    for (int j = 0; j < C; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * C + j;
      dlogits[idx] = (prob[idx] - (j == label ? 1.0f : 0.0f)) / static_cast<float>(B);
    }
  }

  std::vector<float> dh(static_cast<std::size_t>(B) * H, 0.0f);
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < C; ++j) {
      const float d = dlogits[static_cast<std::size_t>(i) * C + j];
      mlp.db2[static_cast<std::size_t>(j)] += d;
      for (int k = 0; k < H; ++k) {
        mlp.dw2[static_cast<std::size_t>(k) * C + j] +=
            h[static_cast<std::size_t>(i) * H + k] * d;
        dh[static_cast<std::size_t>(i) * H + k] +=
            d * mlp.weights.w2[static_cast<std::size_t>(k) * C + j];
      }
    }
  }

  std::vector<float> dz1(static_cast<std::size_t>(B) * H);
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < H; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * H + j;
      dz1[idx] = z1[idx] > 0.0f ? dh[idx] : 0.0f;
      mlp.db1[static_cast<std::size_t>(j)] += dz1[idx];
    }
  }
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < H; ++j) {
      const float d = dz1[static_cast<std::size_t>(i) * H + j];
      for (int k = 0; k < I; ++k) {
        mlp.dw1[static_cast<std::size_t>(k) * H + j] +=
            data.x[static_cast<std::size_t>(i) * I + k] * d;
      }
    }
  }
  return static_cast<float>(loss);
}

std::vector<float> cpu_mlp_logits(const CpuMlp& mlp, const Dataset& data) {
  const int B = data.samples;
  const int I = mlp.weights.inputs;
  const int H = mlp.weights.hidden;
  const int C = mlp.weights.classes;
  std::vector<float> z1(static_cast<std::size_t>(B) * H);
  std::vector<float> h(static_cast<std::size_t>(B) * H);
  std::vector<float> z2(static_cast<std::size_t>(B) * C);
  gemm(data.x, mlp.weights.w1, z1, B, I, H);
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < H; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * H + j;
      z1[idx] += mlp.weights.b1[static_cast<std::size_t>(j)];
      h[idx] = std::max(z1[idx], 0.0f);
    }
  }
  gemm(h, mlp.weights.w2, z2, B, H, C);
  for (int i = 0; i < B; ++i) {
    for (int j = 0; j < C; ++j) {
      z2[static_cast<std::size_t>(i) * C + j] += mlp.weights.b2[static_cast<std::size_t>(j)];
    }
  }
  return z2;
}

void cpu_mlp_sgd(CpuMlp& mlp, float lr, float weight_decay) {
  auto step = [&](std::vector<float>& p, const std::vector<float>& g) {
    for (std::size_t i = 0; i < p.size(); ++i) {
      p[i] -= lr * (g[i] + weight_decay * p[i]);
    }
  };
  step(mlp.weights.w1, mlp.dw1);
  step(mlp.weights.b1, mlp.db1);
  step(mlp.weights.w2, mlp.dw2);
  step(mlp.weights.b2, mlp.db2);
}

void cpu_mlp_adam(CpuMlp& mlp, int step_idx, float lr, float beta1, float beta2, float eps,
                  float weight_decay) {
  const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step_idx));
  const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step_idx));
  auto step = [&](std::vector<float>& p, const std::vector<float>& g, std::vector<float>& m,
                  std::vector<float>& v) {
    for (std::size_t i = 0; i < p.size(); ++i) {
      m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
      v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
      const float mh = m[i] / bc1;
      const float vh = v[i] / bc2;
      p[i] -= lr * (mh / (std::sqrt(vh) + eps) + weight_decay * p[i]);
    }
  };
  step(mlp.weights.w1, mlp.dw1, mlp.mw1, mlp.vw1);
  step(mlp.weights.b1, mlp.db1, mlp.mb1, mlp.vb1);
  step(mlp.weights.w2, mlp.dw2, mlp.mw2, mlp.vw2);
  step(mlp.weights.b2, mlp.db2, mlp.mb2, mlp.vb2);
}

}  // namespace owl
