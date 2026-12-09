#include "owl/nn.hpp"
#include "owl/ops.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect_close(float got, float want, float tol, const char* what) {
  if (std::fabs(got - want) > tol) {
    std::cerr << "FAIL " << what << ": got " << got << " want " << want << " tol " << tol << "\n";
    ++failures;
  }
}

void expect_vec(const std::vector<float>& got, const std::vector<float>& want, float tol,
                const char* what) {
  if (got.size() != want.size()) {
    std::cerr << "FAIL " << what << ": size mismatch\n";
    ++failures;
    return;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::fabs(got[i] - want[i]) > tol) {
      std::cerr << "FAIL " << what << "[" << i << "]: got " << got[i] << " want " << want[i]
                << " tol " << tol << "\n";
      ++failures;
      return;
    }
  }
}

void check_matmul_variant(const std::shared_ptr<owl::Context>& ctx, const std::string& variant,
                          int M, int N, int K, bool ta, bool tb, std::mt19937& rng) {
  owl::set_matmul_variant(variant);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const int a_rows = ta ? K : M;
  const int a_cols = ta ? M : K;
  const int b_rows = tb ? N : K;
  const int b_cols = tb ? K : N;
  std::vector<float> a(static_cast<std::size_t>(a_rows) * a_cols);
  std::vector<float> b(static_cast<std::size_t>(b_rows) * b_cols);
  for (float& v : a) v = dist(rng);
  for (float& v : b) v = dist(rng);

  std::vector<float> want(static_cast<std::size_t>(M) * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        const float av = ta ? a[static_cast<std::size_t>(k) * M + m]
                            : a[static_cast<std::size_t>(m) * K + k];
        const float bv = tb ? b[static_cast<std::size_t>(n) * K + k]
                            : b[static_cast<std::size_t>(k) * N + n];
        sum += av * bv;
      }
      want[static_cast<std::size_t>(m) * N + n] = sum;
    }
  }

  auto ta_t = owl::tensor_from_host(ctx, {a_rows, a_cols}, owl::DType::Float32, a.data());
  auto tb_t = owl::tensor_from_host(ctx, {b_rows, b_cols}, owl::DType::Float32, b.data());
  auto got = owl::matmul(ta_t, tb_t, ta, tb).to_float_vector();

  const std::string label = "matmul " + variant + " " + std::to_string(M) + "x" +
                            std::to_string(N) + "x" + std::to_string(K) +
                            (ta ? " ta" : "") + (tb ? " tb" : "");
  // Component-wise tolerance scaled to the reduction length.
  const float tol = 1.0e-3f * std::max(1.0f, static_cast<float>(K) * 0.1f);
  expect_vec(got, want, tol, label.c_str());
  if (failures == 0) {
    std::cout << "  ok " << label << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool experimental = argc > 1 && std::string(argv[1]) == "--experimental";
    auto ctx = owl::Context::create();
    std::cout << "Testing on " << ctx->info().name << "\n";

    {
      std::vector<float> a = {1, 2, 3, 4, 5, 6};
      std::vector<float> b = {7, 8, 9, 10, 11, 12};
      auto ta = owl::tensor_from_host(ctx, {2, 3}, owl::DType::Float32, a.data());
      auto tb = owl::tensor_from_host(ctx, {3, 2}, owl::DType::Float32, b.data());
      auto tc = owl::matmul(ta, tb);
      expect_vec(tc.to_float_vector(), {58, 64, 139, 154}, 1e-4f, "matmul");
    }

    {
      // Split-K path (auto, untracked X^T @ Y with few output tiles) against
      // the single-pass 16x16 kernel.
      std::mt19937 rng(77);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      const int shapes[][3] = {{768, 64, 4096}, {64, 768, 4096}, {100, 70, 3000}};
      for (const auto& sh : shapes) {
        const int M = sh[0], N = sh[1], K = sh[2];
        std::vector<float> av(static_cast<std::size_t>(K) * M), bv(static_cast<std::size_t>(K) * N);
        for (auto& v : av) v = dist(rng);
        for (auto& v : bv) v = dist(rng);
        auto ta = owl::tensor_from_host(ctx, {K, M}, owl::DType::Float32, av.data());
        auto tb = owl::tensor_from_host(ctx, {K, N}, owl::DType::Float32, bv.data());
        auto split = owl::matmul(ta, tb, true, false).to_float_vector();
        owl::set_matmul_variant("tiled16");
        auto ref = owl::matmul(ta, tb, true, false).to_float_vector();
        owl::set_matmul_variant("auto");
        expect_vec(split, ref, 2e-3f, ("split-K " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K)).c_str());
      }
    }

    {
      // Gradient buffers are borrowed copy-on-write from shared contributions
      // (add sends dC to both inputs, reshape shares its buffer). Accumulation
      // and zero_grad must never write through to the shared buffer.
      std::vector<float> xv = {1, 2, 3, 4, 5, 6};
      auto x = owl::tensor_from_host(ctx, {2, 3}, owl::DType::Float32, xv.data(), true);
      auto run = [&] {
        auto y = owl::add(owl::add(x, x), owl::reshape(owl::reshape(x, {3, 2}), {2, 3}));
        y.backward();
      };
      run();
      expect_vec(x.grad().to_float_vector(), std::vector<float>(6, 3.0f), 1e-6f, "borrowed grad");
      run();
      expect_vec(x.grad().to_float_vector(), std::vector<float>(6, 6.0f), 1e-6f, "borrowed grad accumulate");
      x.zero_grad();
      run();
      expect_vec(x.grad().to_float_vector(), std::vector<float>(6, 3.0f), 1e-6f, "borrowed grad after zero_grad");
    }

    {
      // Validate every matmul kernel against a CPU reference over edge shapes,
      // including non-tile-aligned dimensions and transposed layouts.
      std::mt19937 rng(1234);
      std::vector<std::string> variants = {"auto", "tiled16", "reg32"};
      if (experimental) variants.push_back("reg64");
      variants.push_back("reg128");
      const int shapes[][3] = {{1, 1, 1},    {3, 2, 4},    {16, 16, 16}, {17, 19, 16},
                               {32, 32, 17}, {65, 63, 33}, {128, 32, 64}, {320, 320, 17}, {257, 130, 77}, {256, 256, 256}};
      for (const auto& variant : variants) {
        for (const auto& s : shapes) {
          check_matmul_variant(ctx, variant, s[0], s[1], s[2], false, false, rng);
        }
        check_matmul_variant(ctx, variant, 19, 17, 21, true, false, rng);
        check_matmul_variant(ctx, variant, 19, 17, 21, false, true, rng);
        check_matmul_variant(ctx, variant, 19, 17, 21, true, true, rng);
      }
      owl::set_matmul_variant("auto");
    }

    {
      // fp16 kernels vs a CPU reference on fp16-rounded inputs. "f16" uses fp32
      // math (tight tolerance); "f16p" sums 16-term slices in fp16 (looser).
      std::mt19937 rng(99);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      const int shapes[][5] = {{1, 1, 1, 0, 0},     {3, 5, 7, 0, 0},      {64, 64, 64, 0, 0},
                               {65, 63, 33, 0, 0},  {130, 70, 257, 0, 0}, {19, 17, 21, 1, 0},
                               {19, 17, 21, 0, 1},  {19, 17, 21, 1, 1},   {256, 256, 512, 0, 1},
                               {257, 130, 77, 0, 0}, {257, 130, 77, 1, 0}, {200, 300, 96, 1, 1},
                               {130, 129, 50, 0, 1}};
      for (int packed = 0; packed < 3; ++packed) {
        const char* kname = packed == 0 ? "fp16" : (packed == 1 ? "fp16p" : "fp16p128");
        for (const auto& sh : shapes) {
          const int M = sh[0], N = sh[1], K = sh[2];
          const bool ta = sh[3] != 0, tb = sh[4] != 0;
          std::vector<float> a(static_cast<std::size_t>(M) * K), b(static_cast<std::size_t>(K) * N);
          for (float& v : a) v = dist(rng);
          for (float& v : b) v = dist(rng);
          auto a32 = owl::tensor_from_host(ctx, {ta ? K : M, ta ? M : K}, owl::DType::Float32, a.data());
          auto b32 = owl::tensor_from_host(ctx, {tb ? N : K, tb ? K : N}, owl::DType::Float32, b.data());
          auto a16 = owl::cast(a32, owl::DType::Float16);
          auto b16 = owl::cast(b32, owl::DType::Float16);
          const auto ar = owl::cast(a16, owl::DType::Float32).to_float_vector();
          const auto br = owl::cast(b16, owl::DType::Float32).to_float_vector();
          std::vector<float> want(static_cast<std::size_t>(M) * N, 0.0f);
          for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
              double sum = 0.0;
              for (int k = 0; k < K; ++k) {
                const float av = ta ? ar[static_cast<std::size_t>(k) * M + m] : ar[static_cast<std::size_t>(m) * K + k];
                const float bv = tb ? br[static_cast<std::size_t>(n) * K + k] : br[static_cast<std::size_t>(k) * N + n];
                sum += static_cast<double>(av) * bv;
              }
              want[static_cast<std::size_t>(m) * N + n] = static_cast<float>(sum);
            }
          }
          const auto got = owl::matmul_f16(a16, b16, ta, tb, kname).to_float_vector();
          float max_err = 0.0f;
          for (std::size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - want[i]));
          const float tol = packed ? 0.02f * std::sqrt(static_cast<float>(K)) + 0.02f
                                   : 1.0e-4f * static_cast<float>(K) + 1.0e-4f;
          const std::string label = std::string("matmul_") + kname + " " +
                                    std::to_string(M) + "x" + std::to_string(N) + "x" +
                                    std::to_string(K) + (ta ? " ta" : "") + (tb ? " tb" : "");
          if (max_err > tol) {
            std::cerr << "FAIL " << label << ": max err " << max_err << " tol " << tol << "\n";
            ++failures;
          } else {
            std::cout << "  ok " << label << " (max err " << max_err << ")\n";
          }
        }
      }
    }

    {
      // Mixed-precision autograd: forward and both gradients of a large matmul
      // must track the fp32 result, including tiny gradients (loss scaling).
      std::mt19937 rng(7);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      // Large enough that forward, dA and dB all take the fp16 path.
      const int M = 384, K = 320, N = 384;
      std::vector<float> a(M * K), b(K * N), seed(M * N);
      for (float& v : a) v = dist(rng);
      for (float& v : b) v = dist(rng);
      for (float& v : seed) v = dist(rng) * 1.0e-5f;
      auto run = [&](const char* precision) {
        owl::set_matmul_precision(precision);
        auto ta = owl::tensor_from_host(ctx, {M, K}, owl::DType::Float32, a.data(), true);
        auto tb = owl::tensor_from_host(ctx, {K, N}, owl::DType::Float32, b.data(), true);
        auto ts = owl::tensor_from_host(ctx, {M, N}, owl::DType::Float32, seed.data());
        auto tc = owl::matmul(ta, tb);
        tc.backward(ts);
        return std::vector<std::vector<float>>{tc.to_float_vector(), ta.grad().to_float_vector(),
                                               tb.grad().to_float_vector()};
      };
      const auto ref = run("fp32");
      for (const char* precision : {"fp16", "fp16p", "fp16p128"}) {
        const auto got = run(precision);
        const char* names[] = {"C", "dA", "dB"};
        for (int t = 0; t < 3; ++t) {
          double num = 0.0, den = 0.0;
          for (std::size_t i = 0; i < ref[t].size(); ++i) {
            const double d = got[t][i] - ref[t][i];
            num += d * d;
            den += static_cast<double>(ref[t][i]) * ref[t][i];
          }
          const double rel = std::sqrt(num / std::max(den, 1e-30));
          const std::string label = std::string("mixed ") + precision + " " + names[t];
          if (!(rel < 5e-3)) {
            std::cerr << "FAIL " << label << ": rel err " << rel << "\n";
            ++failures;
          } else {
            std::cout << "  ok " << label << " (rel err " << rel << ")\n";
          }
        }
      }
      owl::set_matmul_precision("fp32");
    }

    {
      // FP16 weight cache: a leaf weight is cast once, reused while unchanged,
      // and rebuilt after every kind of in-place write. Results must match an
      // uncached run exactly.
      std::mt19937 rng(11);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      const int M = 384, K = 256, N = 384;
      std::vector<float> x(M * K), w(K * N), w2(K * N), g(K * N, 0.01f);
      for (float& v : x) v = dist(rng);
      for (float& v : w) v = dist(rng);
      for (float& v : w2) v = dist(rng);
      owl::set_matmul_precision("fp16p");
      auto tx = owl::tensor_from_host(ctx, {M, K}, owl::DType::Float32, x.data());
      auto tw = owl::tensor_from_host(ctx, {K, N}, owl::DType::Float32, w.data(), true);
      auto tg = owl::tensor_from_host(ctx, {K, N}, owl::DType::Float32, g.data());
      auto uncached = [&]() {
        owl::set_fp16_weight_cache(false);
        auto r = owl::matmul(tx, tw).to_float_vector();
        owl::set_fp16_weight_cache(true);
        return r;
      };
      auto check = [&](const char* what, std::uint64_t want_misses) {
        const auto before = owl::fp16_cache_stats();
        const auto got = owl::matmul(tx, tw).to_float_vector();
        const auto after = owl::fp16_cache_stats();
        const auto want = uncached();
        const std::uint64_t misses = after.misses - before.misses;
        bool same = got == want;
        if (!same || misses != want_misses) {
          std::cerr << "FAIL fp16 cache " << what << ": identical=" << same << " misses=" << misses
                    << " want " << want_misses << "\n";
          ++failures;
        } else {
          std::cout << "  ok fp16 cache " << what << " (misses " << misses << ")\n";
        }
      };
      check("first use", 2);  // both leaf operands cast
      check("reuse", 0);
      owl::sgd_step(tw, tg, 0.1f);
      check("after sgd_step", 1);
      owl::fill_(tw, 0.25f);
      check("after fill_", 1);
      tw.upload(w2.data(), w2.size() * sizeof(float));
      check("after upload", 1);
      owl::zero_(tw);
      check("after zero_", 1);
      check("reuse again", 0);
      owl::set_matmul_precision("fp32");
    }

    {
      // sum_rows (bias gradients): single-chunk and two-pass paths, odd sizes.
      const int shapes[][2] = {{1, 1}, {5, 3}, {256, 33}, {257, 40}, {1000, 777}, {4096, 3072}};
      std::mt19937 rng(5);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (const auto& sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        std::vector<float> x(static_cast<std::size_t>(rows) * cols);
        for (float& v : x) v = dist(rng);
        std::vector<float> want(cols, 0.0f);
        for (int c = 0; c < cols; ++c) {
          double s = 0.0;
          for (int r = 0; r < rows; ++r) s += x[static_cast<std::size_t>(r) * cols + c];
          want[c] = static_cast<float>(s);
        }
        auto tx = owl::tensor_from_host(ctx, {rows, cols}, owl::DType::Float32, x.data());
        const std::string label = "sum_rows " + std::to_string(rows) + "x" + std::to_string(cols);
        const int before = failures;
        expect_vec(owl::sum_rows(tx).to_float_vector(), want, 1e-4f * std::sqrt(static_cast<float>(rows)) + 1e-5f, label.c_str());
        if (failures == before) std::cout << "  ok " << label << "\n";
      }
    }

    {
      // Autograd graphs must be freed once the output is dropped. A backward
      // closure that captures its own output forms a shared_ptr cycle and
      // leaks the whole upstream graph every step (softmax did this).
      std::vector<float> xv(64 * 32), gv(32, 1.0f), bv(32, 0.0f);
      for (std::size_t i = 0; i < xv.size(); ++i) xv[i] = static_cast<float>(i % 7) * 0.1f - 0.3f;
      auto x = owl::tensor_from_host(ctx, {64, 32}, owl::DType::Float32, xv.data(), true);
      auto w = owl::tensor_from_host(ctx, {32, 32}, owl::DType::Float32, xv.data(), true);
      auto g = owl::tensor_from_host(ctx, {32}, owl::DType::Float32, gv.data(), true);
      auto bb = owl::tensor_from_host(ctx, {32}, owl::DType::Float32, bv.data(), true);
      auto x3 = owl::tensor_from_host(ctx, {2, 32, 32}, owl::DType::Float32, xv.data(), true);
      const std::vector<std::pair<const char*, std::function<owl::Tensor()>>> ops = {
          {"matmul", [&] { return owl::matmul(x, w); }},
          {"bias_add", [&] { return owl::bias_add(x, bb); }},
          {"bias_relu", [&] { return owl::bias_relu(x, bb); }},
          {"relu", [&] { return owl::relu(x); }},
          {"mul", [&] { return owl::mul(x, x); }},
          {"scale", [&] { return owl::scale(x, 0.5f); }},
          {"add", [&] { return owl::add(x, x); }},
          {"gelu", [&] { return owl::gelu(x); }},
          {"softmax", [&] { return owl::softmax(x, true, 8, 0.5f); }},
          {"layer_norm", [&] { return owl::layer_norm(x, g, bb); }},
          {"bmm", [&] { return owl::bmm(x3, x3, true); }},
      };
      for (const auto& op : ops) {
        std::weak_ptr<owl::Node> weak;
        {
          owl::Tensor y = op.second();
          weak = y.node_ptr();
          y.backward();
        }
        if (!weak.expired()) {
          std::cerr << "FAIL autograd leak: " << op.first << " output node not freed\n";
          ++failures;
        } else {
          std::cout << "  ok no leak " << op.first << "\n";
        }
      }
    }

    {
      // Batched matmul: every kernel path (16x16 reference, reg64, reg128,
      // packed fp16) must match forward output and both gradients, across odd
      // shapes and both trans_b settings (backward exercises trans_a).
      struct Shape { int batch, M, N, K; bool tb; };
      const Shape shapes[] = {{3, 65, 63, 33, false}, {5, 130, 129, 70, true},
                              {8, 128, 128, 64, true}, {4, 257, 64, 130, false},
                              {16, 256, 256, 64, true}, {2, 300, 200, 96, false}};
      std::mt19937 rng(21);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (const auto& sh : shapes) {
        const int brows = sh.tb ? sh.N : sh.K, bcols = sh.tb ? sh.K : sh.N;
        std::vector<float> a(static_cast<std::size_t>(sh.batch) * sh.M * sh.K);
        std::vector<float> b(static_cast<std::size_t>(sh.batch) * brows * bcols);
        std::vector<float> seed(static_cast<std::size_t>(sh.batch) * sh.M * sh.N);
        for (float& v : a) v = dist(rng);
        for (float& v : b) v = dist(rng);
        for (float& v : seed) v = dist(rng) * 1.0e-4f;
        auto run = [&](const char* kernel, const char* precision) {
          owl::set_bmm_kernel(kernel);
          owl::set_matmul_precision(precision);
          auto ta = owl::tensor_from_host(ctx, {sh.batch, sh.M, sh.K}, owl::DType::Float32, a.data(), true);
          auto tb = owl::tensor_from_host(ctx, {sh.batch, brows, bcols}, owl::DType::Float32, b.data(), true);
          auto ts = owl::tensor_from_host(ctx, {sh.batch, sh.M, sh.N}, owl::DType::Float32, seed.data());
          auto tc = owl::bmm(ta, tb, sh.tb);
          tc.backward(ts);
          auto r = std::vector<std::vector<float>>{tc.to_float_vector(), ta.grad().to_float_vector(),
                                                   tb.grad().to_float_vector()};
          owl::set_bmm_kernel("");
          owl::set_matmul_precision("fp32");
          return r;
        };
        const auto ref = run("bmm", "fp32");
        const char* names[] = {"C", "dA", "dB"};
        const std::pair<const char*, const char*> paths[] = {
            {"reg64", "fp32"}, {"reg128", "fp32"}, {"", "fp16p"}};
        for (const auto& path : paths) {
          const auto got = run(path.first, path.second);
          const bool fp16 = std::string(path.second) != "fp32";
          for (int t = 0; t < 3; ++t) {
            double num = 0.0, den = 0.0;
            for (std::size_t i = 0; i < ref[t].size(); ++i) {
              const double d = got[t][i] - ref[t][i];
              num += d * d;
              den += static_cast<double>(ref[t][i]) * ref[t][i];
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            const double tol = fp16 ? 5e-3 : 1e-5;
            const std::string label = std::string("bmm ") +
                (fp16 ? "fp16p" : path.first) + " " + std::to_string(sh.batch) + "x" +
                std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K) +
                (sh.tb ? " tb " : " ") + names[t];
            if (!(rel < tol)) {
              std::cerr << "FAIL " << label << ": rel err " << rel << "\n";
              ++failures;
            } else if (t == 0) {
              std::cout << "  ok " << label << "/dA/dB (rel err " << rel << ")\n";
            }
          }
        }
      }
    }

    {
      std::vector<float> x = {1, -2, 3, 4, -5, 6};
      std::vector<float> bias = {10, 20, 30};
      auto tx = owl::tensor_from_host(ctx, {2, 3}, owl::DType::Float32, x.data());
      auto tb = owl::tensor_from_host(ctx, {3}, owl::DType::Float32, bias.data());
      auto ty = owl::bias_add(tx, tb);
      expect_vec(ty.to_float_vector(), {11, 18, 33, 14, 15, 36}, 1e-4f, "bias_add");
      std::vector<float> neg_bias = {10, -20, 30};
      auto tnb = owl::tensor_from_host(ctx, {3}, owl::DType::Float32, neg_bias.data());
      auto tbr = owl::bias_relu(tx, tnb);
      expect_vec(tbr.to_float_vector(), {11, 0, 33, 14, 0, 36}, 1e-4f, "bias_relu");
      auto tr = owl::relu(ty);
      expect_vec(tr.to_float_vector(), {11, 18, 33, 14, 15, 36}, 1e-4f, "relu");
    }

    {
      std::vector<float> logits = {1, 2, 3, 0, 0, 0};
      std::vector<int> labels = {2, 0};
      auto tl = owl::tensor_from_host(ctx, {2, 3}, owl::DType::Float32, logits.data());
      auto ty = owl::tensor_from_host(ctx, {2}, owl::DType::Int32, labels.data());
      owl::Tensor dlogits;
      auto loss = owl::cross_entropy(tl, ty, &dlogits);
      auto lv = loss.to_float_vector();
      expect_close(lv[0] + lv[1], 0.753109f, 1e-4f, "cross_entropy loss");
      auto dv = dlogits.to_float_vector();
      const float p0 = std::exp(3.0f) / (std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f));
      expect_close(dv[2], (p0 - 1.0f) / 2.0f, 1e-4f, "cross_entropy grad");
    }

    {
      auto weights = owl::make_mlp_weights(2, 8, 4, 123);
      auto data = owl::make_blob_dataset(7, 16, 4, 0.1f);
      owl::Mlp mlp(ctx, weights);
      auto tx = owl::tensor_from_host(ctx, {data.samples, data.features}, owl::DType::Float32,
                                      data.x.data());
      auto ty = owl::tensor_from_host(ctx, {data.samples}, owl::DType::Int32, data.y.data());
      mlp.zero_grad();
      auto logits = mlp.forward(tx);
      auto loss = owl::cross_entropy(logits, ty);
      loss.backward();
      auto gpu_grads = mlp.w1().grad().to_float_vector();
      auto cpu = owl::cpu_mlp_from_weights(weights);
      owl::cpu_mlp_forward_backward(cpu, data, true);
      float max_err = 0.0f;
      for (std::size_t i = 0; i < gpu_grads.size(); ++i) {
        max_err = std::max(max_err, std::fabs(gpu_grads[i] - cpu.dw1[i]));
      }
      expect_close(max_err, 0.0f, 2e-4f, "autograd dW1 vs CPU");
    }

    {
      // ---- Layer norm: forward and backward against a CPU reference. ----
      const int rows = 3, cols = 4;
      std::mt19937 rng(99);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      std::vector<float> x(rows * cols), g(cols), b(cols), seed(rows * cols);
      for (float& v : x) v = dist(rng);
      for (float& v : g) v = dist(rng);
      for (float& v : b) v = dist(rng);
      for (float& v : seed) v = dist(rng);
      const float eps = 1e-5f;

      std::vector<float> want_y(rows * cols), want_xhat(rows * cols), want_rstd(rows);
      for (int r = 0; r < rows; ++r) {
        float mean = 0;
        for (int c = 0; c < cols; ++c) mean += x[r * cols + c];
        mean /= cols;
        float var = 0;
        for (int c = 0; c < cols; ++c) {
          const float d = x[r * cols + c] - mean;
          var += d * d;
        }
        var /= cols;
        const float inv = 1.0f / std::sqrt(var + eps);
        want_rstd[r] = inv;
        for (int c = 0; c < cols; ++c) {
          const float xh = (x[r * cols + c] - mean) * inv;
          want_xhat[r * cols + c] = xh;
          want_y[r * cols + c] = xh * g[c] + b[c];
        }
      }
      std::vector<float> want_dx(rows * cols), want_dg(cols, 0), want_db(cols, 0);
      for (int r = 0; r < rows; ++r) {
        float s1 = 0, s2 = 0;
        for (int c = 0; c < cols; ++c) {
          const float dxh = seed[r * cols + c] * g[c];
          s1 += dxh;
          s2 += dxh * want_xhat[r * cols + c];
        }
        s1 /= cols;
        s2 /= cols;
        for (int c = 0; c < cols; ++c) {
          const float dxh = seed[r * cols + c] * g[c];
          want_dx[r * cols + c] = want_rstd[r] * (dxh - s1 - want_xhat[r * cols + c] * s2);
          want_dg[c] += seed[r * cols + c] * want_xhat[r * cols + c];
          want_db[c] += seed[r * cols + c];
        }
      }

      auto tx = owl::tensor_from_host(ctx, {rows, cols}, owl::DType::Float32, x.data(), true);
      auto tg = owl::tensor_from_host(ctx, {cols}, owl::DType::Float32, g.data(), true);
      auto tb = owl::tensor_from_host(ctx, {cols}, owl::DType::Float32, b.data(), true);
      auto ty = owl::layer_norm(tx, tg, tb, eps);
      expect_vec(ty.to_float_vector(), want_y, 1e-4f, "layer_norm forward");
      auto tseed = owl::tensor_from_host(ctx, {rows, cols}, owl::DType::Float32, seed.data());
      ty.backward(tseed);
      expect_vec(tx.grad().to_float_vector(), want_dx, 1e-4f, "layer_norm dx");
      expect_vec(tg.grad().to_float_vector(), want_dg, 1e-4f, "layer_norm dgamma");
      expect_vec(tb.grad().to_float_vector(), want_db, 1e-4f, "layer_norm dbeta");
    }

    {
      // ---- GELU forward / backward. ----
      std::vector<float> x = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 3.0f};
      std::vector<float> seed = {1, 2, 3, 4, 5, 6};
      std::vector<float> want(x.size()), want_dx(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        const float v = x[i];
        const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        const float t = std::tanh(u);
        want[i] = 0.5f * v * (1.0f + t);
        const float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * v * v);
        want_dx[i] = seed[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du);
      }
      auto tx = owl::tensor_from_host(ctx, {static_cast<std::int64_t>(x.size())},
                                      owl::DType::Float32, x.data(), true);
      auto ty = owl::gelu(tx);
      expect_vec(ty.to_float_vector(), want, 1e-4f, "gelu forward");
      auto tseed = owl::tensor_from_host(ctx, {static_cast<std::int64_t>(seed.size())},
                                         owl::DType::Float32, seed.data());
      ty.backward(tseed);
      expect_vec(tx.grad().to_float_vector(), want_dx, 1e-4f, "gelu dx");
    }

    {
      // ---- Softmax: plain and causal, forward and backward. ----
      const int rows = 3, cols = 5;
      std::mt19937 rng(5);
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      std::vector<float> x(rows * cols), seed(rows * cols);
      for (float& v : x) v = dist(rng);
      for (float& v : seed) v = dist(rng);
      const int seq = 5;
      const float scale = 0.7f;

      auto softmax_cpu = [&](bool causal) {
        std::vector<float> y(rows * cols);
        for (int r = 0; r < rows; ++r) {
          const int limit = causal ? (r % seq) : cols - 1;
          float mx = -1e30f;
          for (int c = 0; c <= limit; ++c) mx = std::max(mx, x[r * cols + c] * scale);
          float sum = 0;
          for (int c = 0; c <= limit; ++c) sum += std::exp(x[r * cols + c] * scale - mx);
          for (int c = 0; c < cols; ++c) {
            y[r * cols + c] = c <= limit ? std::exp(x[r * cols + c] * scale - mx) / sum : 0.0f;
          }
        }
        return y;
      };

      for (bool causal : {false, true}) {
        auto tx = owl::tensor_from_host(ctx, {rows, cols}, owl::DType::Float32, x.data(), true);
        auto ty = owl::softmax(tx, causal, seq, scale);
        auto want_y = softmax_cpu(causal);
        expect_vec(ty.to_float_vector(), want_y, 1e-5f, causal ? "softmax causal" : "softmax");
        std::vector<float> want_dx(rows * cols);
        for (int r = 0; r < rows; ++r) {
          float dot = 0;
          for (int c = 0; c < cols; ++c) dot += seed[r * cols + c] * want_y[r * cols + c];
          for (int c = 0; c < cols; ++c) {
            want_dx[r * cols + c] = scale * want_y[r * cols + c] * (seed[r * cols + c] - dot);
          }
        }
        auto tseed = owl::tensor_from_host(ctx, {rows, cols}, owl::DType::Float32, seed.data());
        ty.backward(tseed);
        expect_vec(tx.grad().to_float_vector(), want_dx, 1e-5f, "softmax dx");
      }
    }

    {
      // ---- Batched matmul, normal and transposed B. ----
      const int batch = 2, M = 3, N = 4, K = 5;
      std::mt19937 rng(7);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (bool tb : {false, true}) {
        const int b_rows = tb ? N : K;
        const int b_cols = tb ? K : N;
        std::vector<float> a(batch * M * K), b(batch * b_rows * b_cols), seed(batch * M * N);
        for (float& v : a) v = dist(rng);
        for (float& v : b) v = dist(rng);
        for (float& v : seed) v = dist(rng);

        std::vector<float> want_c(batch * M * N);
        for (int bi = 0; bi < batch; ++bi) {
          for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
              float sum = 0;
              for (int k = 0; k < K; ++k) {
                const float av = a[(bi * M + m) * K + k];
                const float bv = tb ? b[(bi * N + n) * K + k] : b[(bi * K + k) * N + n];
                sum += av * bv;
              }
              want_c[(bi * M + m) * N + n] = sum;
            }
          }
        }
        auto ta = owl::tensor_from_host(ctx, {batch, M, K}, owl::DType::Float32, a.data(), true);
        auto tbv = owl::tensor_from_host(ctx, {batch, b_rows, b_cols}, owl::DType::Float32,
                                         b.data(), true);
        auto tc = owl::bmm(ta, tbv, tb);
        expect_vec(tc.to_float_vector(), want_c, 1e-4f, "bmm forward");

        // Analytic gradients for C = A * B (or A * B^T).
        std::vector<float> want_da(batch * M * K), want_db(batch * b_rows * b_cols);
        for (int bi = 0; bi < batch; ++bi) {
          for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
              float sum = 0;
              for (int n = 0; n < N; ++n) {
                const float bv = tb ? b[(bi * N + n) * K + k] : b[(bi * K + k) * N + n];
                sum += seed[(bi * M + m) * N + n] * bv;
              }
              want_da[(bi * M + m) * K + k] = sum;
            }
          }
          for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
              float sum = 0;
              for (int m = 0; m < M; ++m) {
                sum += seed[(bi * M + m) * N + n] * a[(bi * M + m) * K + k];
              }
              if (tb) {
                want_db[(bi * N + n) * K + k] = sum;
              } else {
                want_db[(bi * K + k) * N + n] = sum;
              }
            }
          }
        }
        auto tseed = owl::tensor_from_host(ctx, {batch, M, N}, owl::DType::Float32, seed.data());
        tc.backward(tseed);
        expect_vec(ta.grad().to_float_vector(), want_da, 1e-4f, "bmm dA");
        expect_vec(tbv.grad().to_float_vector(), want_db, 1e-4f, "bmm dB");
      }
    }

    {
      // ---- Elementwise multiply and scalar scale gradients. ----
      std::vector<float> a = {1, -2, 3, 4}, b = {2, 5, -1, 0.5f}, seed = {1, 1, 2, -1};
      auto ta = owl::tensor_from_host(ctx, {4}, owl::DType::Float32, a.data(), true);
      auto tbv = owl::tensor_from_host(ctx, {4}, owl::DType::Float32, b.data(), true);
      auto tm = owl::mul(ta, tbv);
      expect_vec(tm.to_float_vector(), {2, -10, -3, 2}, 1e-5f, "mul forward");
      auto tseed = owl::tensor_from_host(ctx, {4}, owl::DType::Float32, seed.data());
      tm.backward(tseed);
      expect_vec(ta.grad().to_float_vector(), {2, 5, -2, -0.5f}, 1e-5f, "mul dA");
      expect_vec(tbv.grad().to_float_vector(), {1, -2, 6, -4}, 1e-5f, "mul dB");

      auto ts = owl::scale(ta, 3.0f);
      expect_vec(ts.to_float_vector(), {3, -6, 9, 12}, 1e-5f, "scale forward");
      auto ta2 = owl::tensor_from_host(ctx, {4}, owl::DType::Float32, a.data(), true);
      auto ts2 = owl::scale(ta2, 3.0f);
      ts2.backward(tseed);
      expect_vec(ta2.grad().to_float_vector(), {3, 3, 6, -3}, 1e-5f, "scale dx");
    }

    {
      // ---- FP16 round trip. ----
      std::vector<float> x = {0.0f, 1.5f, -2.25f, 100.0f, -0.0001f};
      auto tx = owl::tensor_from_host(ctx, {5}, owl::DType::Float32, x.data());
      auto th = owl::cast(tx, owl::DType::Float16);
      auto back = owl::cast(th, owl::DType::Float32);
      expect_vec(back.to_float_vector(), x, 0.01f, "fp16 roundtrip");
      expect_close(static_cast<float>(th.bytes()), 10.0f, 0.0f, "fp16 byte size");
    }

    {
      // ---- Frozen int8 matmul with per-row scales. ----
      const int M = 3, N = 4, K = 6;
      std::mt19937 rng(21);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      std::vector<float> a(M * K), w(N * K);
      for (float& v : a) v = dist(rng);
      for (float& v : w) v = dist(rng);
      std::vector<std::int8_t> wq(N * K);
      std::vector<float> scales(N);
      for (int n = 0; n < N; ++n) {
        float maxabs = 0;
        for (int k = 0; k < K; ++k) maxabs = std::max(maxabs, std::fabs(w[n * K + k]));
        scales[n] = maxabs > 0 ? maxabs / 127.0f : 0.0f;
        for (int k = 0; k < K; ++k) {
          wq[n * K + k] = static_cast<std::int8_t>(
              std::lround(w[n * K + k] / (scales[n] > 0 ? scales[n] : 1.0f)));
        }
      }
      std::vector<float> want(M * N);
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          float sum = 0;
          for (int k = 0; k < K; ++k) {
            sum += a[m * K + k] * (static_cast<float>(wq[n * K + k]) * scales[n]);
          }
          want[m * N + n] = sum;
        }
      }
      auto ta = owl::tensor_from_host(ctx, {M, K}, owl::DType::Float32, a.data());
      auto twq = owl::tensor_from_host(ctx, {N, K}, owl::DType::Int8, wq.data());
      auto tsc = owl::tensor_from_host(ctx, {N}, owl::DType::Float32, scales.data());
      auto tc = owl::matmul_q8(ta, twq, tsc);
      expect_vec(tc.to_float_vector(), want, 1e-3f, "matmul_q8");
    }

    {
      // ---- Autograd through every transpose combination of matmul. ----
      const int M = 3, N = 4, K = 5;
      std::mt19937 rng(77);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (int mask = 0; mask < 4; ++mask) {
        const bool ta = (mask & 1) != 0;
        const bool tb = (mask & 2) != 0;
        const int a_rows = ta ? K : M, a_cols = ta ? M : K;
        const int b_rows = tb ? N : K, b_cols = tb ? K : N;
        std::vector<float> a(a_rows * a_cols), b(b_rows * b_cols), seed(M * N);
        for (float& v : a) v = dist(rng);
        for (float& v : b) v = dist(rng);
        for (float& v : seed) v = dist(rng);
        auto av = [&](int m, int k) { return ta ? a[k * M + m] : a[m * K + k]; };
        auto bv = [&](int k, int n) { return tb ? b[n * K + k] : b[k * N + n]; };

        std::vector<float> want_da(a_rows * a_cols), want_db(b_rows * b_cols);
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < K; ++k) {
            float sum = 0;
            for (int n = 0; n < N; ++n) sum += seed[m * N + n] * bv(k, n);
            if (ta) {
              want_da[k * M + m] = sum;
            } else {
              want_da[m * K + k] = sum;
            }
          }
        }
        for (int k = 0; k < K; ++k) {
          for (int n = 0; n < N; ++n) {
            float sum = 0;
            for (int m = 0; m < M; ++m) sum += av(m, k) * seed[m * N + n];
            if (tb) {
              want_db[n * K + k] = sum;
            } else {
              want_db[k * N + n] = sum;
            }
          }
        }

        auto tam = owl::tensor_from_host(ctx, {a_rows, a_cols}, owl::DType::Float32, a.data(), true);
        auto tbm = owl::tensor_from_host(ctx, {b_rows, b_cols}, owl::DType::Float32, b.data(), true);
        auto tc = owl::matmul(tam, tbm, ta, tb);
        auto tseed = owl::tensor_from_host(ctx, {M, N}, owl::DType::Float32, seed.data());
        tc.backward(tseed);
        const std::string tag = std::string("matmul grad ") + (ta ? "ta " : "") +
                                (tb ? "tb" : "");
        expect_vec(tam.grad().to_float_vector(), want_da, 1e-4f, (tag + " dA").c_str());
        expect_vec(tbm.grad().to_float_vector(), want_db, 1e-4f, (tag + " dB").c_str());
      }
    }

    {
      // ---- LoRA: zero initialised B must reproduce the frozen base, and
      //      gradients must reach the adapter while the base stays frozen. ----
      const int in = 3, out = 4;
      std::mt19937 rng(31);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      std::vector<float> w(out * in), bias(out), x(2 * in), seed(2 * out);
      for (float& v : w) v = dist(rng);
      for (float& v : bias) v = dist(rng);
      for (float& v : x) v = dist(rng);
      for (float& v : seed) v = dist(rng);

      std::vector<float> want(2 * out);
      for (int m = 0; m < 2; ++m) {
        for (int o = 0; o < out; ++o) {
          float sum = bias[o];
          for (int i = 0; i < in; ++i) sum += x[m * in + i] * w[o * in + i];
          want[m * out + o] = sum;
        }
      }
      auto tw = owl::tensor_from_host(ctx, {out, in}, owl::DType::Float32, w.data());
      auto tbias = owl::tensor_from_host(ctx, {out}, owl::DType::Float32, bias.data());
      auto tx = owl::tensor_from_host(ctx, {2, in}, owl::DType::Float32, x.data());
      owl::LoraLinear lora(ctx, in, out, 2, 4.0f, 123);
      lora.set_base(tw, tbias);
      auto ty = lora.forward(tx);
      expect_vec(ty.to_float_vector(), want, 1e-4f, "lora base forward");

      auto tseed = owl::tensor_from_host(ctx, {2, out}, owl::DType::Float32, seed.data());
      ty.backward(tseed);
      if (!lora.b().has_grad()) {
        std::cerr << "FAIL lora: B has no gradient\n";
        ++failures;
      } else {
        bool nonzero = false;
        for (float v : lora.b().grad().to_float_vector()) nonzero |= std::fabs(v) > 1e-6f;
        if (!nonzero) {
          std::cerr << "FAIL lora: B gradient is all zero\n";
          ++failures;
        }
      }
      if (tw.requires_grad() || tw.has_grad()) {
        std::cerr << "FAIL lora: base weight is not frozen\n";
        ++failures;
      }

      // Quantised (QLoRA) base should match the float base within int8 error.
      owl::LoraLinear qlora(ctx, in, out, 2, 4.0f, 123);
      qlora.set_base_quantized(tw, tbias);
      auto qy = qlora.forward(tx);
      expect_vec(qy.to_float_vector(), want, 2e-2f, "qlora base forward");
    }

    {
      // ---- Transformer block: forward/backward smoke plus a short training
      //      run on a copy task that must reduce the loss. ----
      owl::TransformerConfig cfg;
      cfg.vocab = 8;
      cfg.model = 8;
      cfg.ffn = 16;
      cfg.seq = 4;
      cfg.batch = 2;
      const int B = cfg.batch, T = cfg.seq, D = cfg.model;
      owl::TransformerBlock block(ctx, cfg, 2024);

      // Tokens cycle 0,1,2,... so the model has a deterministic target.
      std::vector<float> x(static_cast<std::size_t>(B) * T * D, 0.0f);
      std::vector<int> labels(static_cast<std::size_t>(B) * T);
      for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
          const int tok = (b + t) % cfg.vocab;
          x[(static_cast<std::size_t>(b) * T + t) * D + tok] = 1.0f;
          labels[static_cast<std::size_t>(b) * T + t] = (tok + 1) % cfg.vocab;
        }
      }
      auto tx = owl::tensor_from_host(ctx, {B * T, D}, owl::DType::Float32, x.data());
      auto ty = owl::tensor_from_host(ctx, {B * T}, owl::DType::Int32, labels.data());

      std::mt19937 rng(11);
      std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
      std::vector<float> wout(static_cast<std::size_t>(cfg.vocab) * D);
      for (float& v : wout) v = dist(rng);
      std::vector<float> bout(cfg.vocab, 0.0f);
      auto twout = owl::tensor_from_host(ctx, {cfg.vocab, D}, owl::DType::Float32, wout.data(),
                                         true);
      auto tbout = owl::tensor_from_host(ctx, {cfg.vocab}, owl::DType::Float32, bout.data(), true);

      std::vector<owl::Tensor> params = block.parameters();
      params.push_back(twout);
      params.push_back(tbout);
      owl::Adam opt(params, 0.01f);
      float first_loss = 0.0f;
      float last_loss = 0.0f;
      for (int step = 0; step < 40; ++step) {
        opt.zero_grad();
        auto h = block.forward(tx);
        auto logits = owl::bias_add(owl::matmul(h, twout, false, true), tbout);
        auto loss = owl::cross_entropy(logits, ty);
        float batch_loss = 0.0f;
        for (float v : loss.to_float_vector()) batch_loss += v;
        if (step == 0) first_loss = batch_loss;
        last_loss = batch_loss;
        loss.backward();
        opt.step();
      }
      ctx->flush();
      std::cout << "  transformer copy-task loss " << first_loss << " -> " << last_loss << "\n";
      if (!(last_loss < first_loss * 0.5f)) {
        std::cerr << "FAIL transformer: loss did not decrease enough\n";
        ++failures;
      }
    }

    if (failures == 0) {
      std::cout << "All tests passed\n";
      return 0;
    }
    std::cerr << failures << " test(s) failed\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "fatal: " << e.what() << "\n";
    return 1;
  }
}
