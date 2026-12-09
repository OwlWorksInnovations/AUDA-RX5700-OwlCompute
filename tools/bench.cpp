#include "owl/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct Options {
  std::vector<int> sizes = {256, 512, 1024};
  std::vector<std::string> variants;
  int iters = 10;
  int warmup = 2;
  int bandwidth_mb = 128;
  std::vector<std::string> precisions;
  std::vector<int> attention;  // batch*heads, seq, head_dim
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) owl::fail("missing value for " + a);
      return argv[++i];
    };
    if (a == "--sizes") {
      o.sizes.clear();
      std::string s = next();
      std::size_t pos = 0;
      while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        o.sizes.push_back(std::stoi(s.substr(pos, comma - pos)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else if (a == "--iters") {
      o.iters = std::stoi(next());
    } else if (a == "--warmup") {
      o.warmup = std::stoi(next());
    } else if (a == "--bandwidth-mb") {
      o.bandwidth_mb = std::stoi(next());
    } else if (a == "--variants") {
      o.variants.clear();
      std::string s = next();
      std::size_t pos = 0;
      while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        o.variants.push_back(s.substr(pos, comma - pos));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else if (a == "--precision") {
      o.precisions.clear();
      std::string s = next();
      std::size_t pos = 0;
      while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        o.precisions.push_back(s.substr(pos, comma - pos));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else if (a == "--attention") {
      o.attention.clear();
      std::string s = next();
      std::size_t pos = 0;
      while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        o.attention.push_back(std::stoi(s.substr(pos, comma - pos)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
      if (o.attention.size() != 3) owl::fail("--attention expects BH,S,D");
    } else if (a == "--help") {
      std::cout << "usage: owl_bench [--sizes 256,512,1024] [--iters N] [--warmup N]\n"
                   "                  [--variants tiled16,reg32] [--bandwidth-mb N]\n";
      std::exit(0);
    } else {
      owl::fail("unknown option: " + a);
    }
  }
  return o;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    auto ctx = owl::Context::create();
    std::cout << "OwlCompute benchmarks on " << ctx->info().name << "\n";
    std::cout << "  subgroup=" << ctx->info().subgroup_size
              << " shared=" << ctx->info().max_shared_memory
              << " maxWorkgroup=" << ctx->info().max_workgroup_invocations << "\n";

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<std::string> variants = opt.variants;
    if (variants.empty()) variants.push_back(owl::matmul_variant());
    for (const std::string& variant : variants) {
      owl::set_matmul_variant(variant);
      std::cout << "  [matmul variant " << variant << "]\n";
      for (int n : opt.sizes) {
        if (n <= 0) continue;
        const std::size_t elems = static_cast<std::size_t>(n) * n;
        std::vector<float> a(elems), b(elems);
        for (float& v : a) v = dist(rng);
        for (float& v : b) v = dist(rng);
        auto ta = owl::tensor_from_host(ctx, {n, n}, owl::DType::Float32, a.data());
        auto tb = owl::tensor_from_host(ctx, {n, n}, owl::DType::Float32, b.data());

        std::vector<double> times;
        for (int i = 0; i < opt.warmup + opt.iters; ++i) {
          const auto start = std::chrono::steady_clock::now();
          auto c = owl::matmul(ta, tb);
          ctx->flush();
          const auto end = std::chrono::steady_clock::now();
          if (i >= opt.warmup) {
            times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
          }
        }
        const double ms = median(times);
        const double flops = 2.0 * static_cast<double>(n) * n * n;
        const double gflops = flops / (ms * 1.0e6);
        std::cout << "  matmul " << std::setw(5) << n << "x" << n << "  " << std::fixed
                  << std::setprecision(4) << ms << " ms  " << std::setprecision(2) << gflops
                  << " GFLOP/s  gpu " << std::setprecision(4) << ctx->last_gpu_ms() << " ms\n";
      }
    }
    owl::set_matmul_variant("auto");

    for (const std::string& precision : opt.precisions) {
      std::cout << "  [matmul precision " << precision << "]\n";
      for (int n : opt.sizes) {
        if (n <= 0) continue;
        const std::size_t elems = static_cast<std::size_t>(n) * n;
        std::vector<float> a(elems), b(elems);
        for (float& v : a) v = dist(rng);
        for (float& v : b) v = dist(rng);
        auto ta = owl::tensor_from_host(ctx, {n, n}, owl::DType::Float32, a.data());
        auto tb = owl::tensor_from_host(ctx, {n, n}, owl::DType::Float32, b.data());
        auto ha = owl::cast(ta, owl::DType::Float16);
        auto hb = owl::cast(tb, owl::DType::Float16);
        ctx->flush();
        // kernel: fp16 operands already resident. mixed: fp32 in, casts included.
        for (int mode = 0; mode < 2; ++mode) {
          owl::set_matmul_precision(mode == 1 ? precision : "fp32");
          std::vector<double> times;
          for (int i = 0; i < opt.warmup + opt.iters; ++i) {
            const auto start = std::chrono::steady_clock::now();
            auto c = mode == 0 ? owl::matmul_f16(ha, hb, false, false, precision) : owl::matmul(ta, tb);
            ctx->flush();
            const auto end = std::chrono::steady_clock::now();
            if (i >= opt.warmup) {
              times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }
          }
          const double ms = median(times);
          const double flops = 2.0 * static_cast<double>(n) * n * n;
          const double gpu = ctx->last_gpu_ms();
          std::cout << "  " << (mode == 0 ? "kernel" : "mixed ") << std::setw(5) << n << "x" << n
                    << "  " << std::fixed << std::setprecision(4) << ms << " ms  gpu " << gpu
                    << " ms  " << std::setprecision(2) << flops / (gpu * 1.0e6)
                    << " GFLOP/s (gpu)\n";
        }
        owl::set_matmul_precision("fp32");
      }
    }

    if (!opt.attention.empty()) {
      const int BH = opt.attention[0], S = opt.attention[1], D = opt.attention[2];
      std::cout << "  [attention bmm, batch*heads=" << BH << " seq=" << S << " head_dim=" << D
                << "]\n";
      std::vector<float> q(static_cast<std::size_t>(BH) * S * D);
      std::vector<float> p(static_cast<std::size_t>(BH) * S * S);
      for (float& v : q) v = dist(rng);
      for (float& v : p) v = dist(rng);
      auto tq = owl::tensor_from_host(ctx, {BH, S, D}, owl::DType::Float32, q.data());
      auto tk = owl::tensor_from_host(ctx, {BH, S, D}, owl::DType::Float32, q.data());
      auto tp = owl::tensor_from_host(ctx, {BH, S, S}, owl::DType::Float32, p.data());
      const std::pair<const char*, const char*> paths[] = {
          {"bmm", "fp32"}, {"reg64", "fp32"}, {"reg128", "fp32"}, {"", "fp32"}, {"", "fp16p"}};
      for (const auto& path : paths) {
        owl::set_bmm_kernel(path.first);
        owl::set_matmul_precision(path.second);
        double gpu_ms[2];
        for (int which = 0; which < 2; ++which) {
          std::vector<double> times;
          for (int i = 0; i < opt.warmup + opt.iters; ++i) {
            auto c = which == 0 ? owl::bmm(tq, tk, true) : owl::bmm(tp, tq, false);
            ctx->flush();
            if (i >= opt.warmup) times.push_back(ctx->last_gpu_ms());
          }
          gpu_ms[which] = median(times);
        }
        const double flops = 2.0 * BH * static_cast<double>(S) * S * D;
        const std::string name = std::string(path.second) == "fp16p"
                                     ? "auto fp16p"
                                     : (*path.first ? path.first : "auto fp32");
        std::cout << "  " << std::setw(10) << name << "  QK^T " << std::fixed
                  << std::setprecision(4) << gpu_ms[0] << " ms " << std::setprecision(0)
                  << flops / (gpu_ms[0] * 1e6) << " GFLOP/s   PV " << std::setprecision(4)
                  << gpu_ms[1] << " ms " << std::setprecision(0) << flops / (gpu_ms[1] * 1e6)
                  << " GFLOP/s\n";
      }
      owl::set_bmm_kernel("");
      owl::set_matmul_precision("fp32");
    }

    if (opt.bandwidth_mb > 0) {
      const std::size_t bytes = static_cast<std::size_t>(opt.bandwidth_mb) * 1024 * 1024;
      const std::size_t elems = bytes / sizeof(float);
      std::vector<float> a(elems), b(elems);
      for (float& v : a) v = dist(rng);
      for (float& v : b) v = dist(rng);
      auto ta = owl::tensor_from_host(ctx, {static_cast<std::int64_t>(elems)},
                                      owl::DType::Float32, a.data());
      auto tb = owl::tensor_from_host(ctx, {static_cast<std::int64_t>(elems)},
                                      owl::DType::Float32, b.data());
      std::vector<double> times;
      for (int i = 0; i < opt.warmup + opt.iters; ++i) {
        const auto start = std::chrono::steady_clock::now();
        auto c = owl::add(ta, tb);
        ctx->flush();
        const auto end = std::chrono::steady_clock::now();
        if (i >= opt.warmup) {
          times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
      }
      const double ms = median(times);
      const double moved = 3.0 * static_cast<double>(bytes);
      std::cout << "  add   " << (bytes / (1024 * 1024)) << " MiB  " << std::fixed
                << std::setprecision(4) << ms << " ms  " << std::setprecision(2)
                << (moved / (ms * 1.0e6)) << " GB/s  gpu " << std::setprecision(4)
                << ctx->last_gpu_ms() << " ms\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
