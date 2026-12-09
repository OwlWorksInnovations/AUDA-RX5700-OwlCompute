#include "owl/nn.hpp"
#include "owl/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct Options {
  int steps = 300;
  int print_every = 50;
  int vocab = 8;
  int model = 32;
  int ffn = 64;
  int seq = 12;
  int batch = 8;
  int rank = 4;
  float alpha = 8.0f;
  float lr = 3e-3f;
  bool lora = false;
  bool qlora = false;
  std::string precision = "fp32";
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) owl::fail("missing value for " + a);
      return argv[++i];
    };
    if (a == "--steps") o.steps = std::stoi(next());
    else if (a == "--print-every") o.print_every = std::stoi(next());
    else if (a == "--vocab") o.vocab = std::stoi(next());
    else if (a == "--model") o.model = std::stoi(next());
    else if (a == "--ffn") o.ffn = std::stoi(next());
    else if (a == "--seq") o.seq = std::stoi(next());
    else if (a == "--batch") o.batch = std::stoi(next());
    else if (a == "--rank") o.rank = std::stoi(next());
    else if (a == "--alpha") o.alpha = std::stof(next());
    else if (a == "--lr") o.lr = std::stof(next());
    else if (a == "--lora") o.lora = true;
    else if (a == "--qlora") { o.lora = true; o.qlora = true; }
    else if (a == "--precision") o.precision = next();
    else if (a == "--help") {
      std::cout << "usage: owl_transformer [--steps N] [--print-every N] [--vocab N]\n"
                   "                       [--model N] [--ffn N] [--seq N] [--batch N]\n"
                   "                       [--lora | --qlora] [--rank N] [--alpha F] [--lr F]"
                   " [--precision fp32|fp16p]\n";
      std::exit(0);
    } else {
      owl::fail("unknown option: " + a);
    }
  }
  return o;
}

std::vector<float> make_uniform(std::size_t n, float limit, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-limit, limit);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    owl::set_matmul_precision(opt.precision);
    auto ctx = owl::Context::create();
    std::cout << "OwlCompute transformer\n";
    std::cout << "  GPU:       " << ctx->info().name << "\n";
    std::cout << "  mode:      " << (opt.qlora ? "qlora" : (opt.lora ? "lora" : "full")) << "\n";
    std::cout << "  model:     vocab " << opt.vocab << ", d_model " << opt.model << ", ffn "
              << opt.ffn << ", seq " << opt.seq << ", batch " << opt.batch << "\n";

    owl::TransformerConfig cfg;
    cfg.vocab = opt.vocab;
    cfg.model = opt.model;
    cfg.ffn = opt.ffn;
    cfg.seq = opt.seq;
    cfg.batch = opt.batch;
    const int B = opt.batch, T = opt.seq, D = opt.model, V = opt.vocab;

    // Deterministic next-token task: token[t+1] = (token[t] + 1) % vocab.
    std::vector<float> x(static_cast<std::size_t>(B) * T * V, 0.0f);
    std::vector<int> labels(static_cast<std::size_t>(B) * T);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int tok = (b + t) % V;
        x[(static_cast<std::size_t>(b) * T + t) * V + tok] = 1.0f;
        labels[static_cast<std::size_t>(b) * T + t] = (tok + 1) % V;
      }
    }
    auto tx = owl::tensor_from_host(ctx, {B * T, V}, owl::DType::Float32, x.data());
    auto ty = owl::tensor_from_host(ctx, {B * T}, owl::DType::Int32, labels.data());

    std::mt19937 rng(1234);
    owl::TransformerBlock block(ctx, cfg, 7);

    // Input projection (vocab -> model) and output head (model -> vocab).
    std::vector<float> w_in = make_uniform(static_cast<std::size_t>(D) * V,
                                           std::sqrt(6.0f / static_cast<float>(V)), rng);
    std::vector<float> b_in(static_cast<std::size_t>(D), 0.0f);
    std::vector<float> w_out = make_uniform(static_cast<std::size_t>(V) * D,
                                            std::sqrt(6.0f / static_cast<float>(D)), rng);
    std::vector<float> b_out(static_cast<std::size_t>(V), 0.0f);
    bool train_base = !opt.lora;
    auto tw_in = owl::tensor_from_host(ctx, {D, V}, owl::DType::Float32, w_in.data(), train_base);
    auto tb_in = owl::tensor_from_host(ctx, {D}, owl::DType::Float32, b_in.data(), train_base);
    auto tw_out = owl::tensor_from_host(ctx, {V, D}, owl::DType::Float32, w_out.data(), train_base);
    auto tb_out = owl::tensor_from_host(ctx, {V}, owl::DType::Float32, b_out.data(), train_base);

    owl::LoraLinear lora_head;
    std::vector<owl::Tensor> trainable;
    if (opt.lora) {
      lora_head = owl::LoraLinear(ctx, D, V, opt.rank, opt.alpha, 99);
      if (opt.qlora) {
        lora_head.set_base_quantized(tw_out, tb_out);
      } else {
        lora_head.set_base(tw_out, tb_out);
      }
      trainable = lora_head.parameters();
      for (owl::Tensor& p : block.parameters()) p.set_requires_grad(false);
    } else {
      trainable = block.parameters();
      trainable.push_back(tw_in);
      trainable.push_back(tb_in);
      trainable.push_back(tw_out);
      trainable.push_back(tb_out);
    }

    owl::Adam opt_adam(trainable, opt.lr);

    auto forward = [&]() -> owl::Tensor {
      auto proj = owl::bias_add(owl::matmul(tx, tw_in, false, true), tb_in);
      auto h = block.forward(proj);
      if (opt.lora) return lora_head.forward(h);
      return owl::bias_add(owl::matmul(h, tw_out, false, true), tb_out);
    };

    const auto start = std::chrono::steady_clock::now();
    float loss_now = 0.0f;
    float acc_now = 0.0f;
    for (int step = 1; step <= opt.steps; ++step) {
      opt_adam.zero_grad();
      auto logits = forward();
      auto loss = owl::cross_entropy(logits, ty);
      const bool report = (step % opt.print_every == 0) || step == 1 || step == opt.steps;
      double gpu_ms = 0.0;
      if (report) {
        const auto lv = loss.to_float_vector();
        loss_now = 0.0f;
        for (float v : lv) loss_now += v;
        const auto lg = logits.to_float_vector();
        gpu_ms = ctx->last_gpu_ms();
        int correct = 0;
        for (int r = 0; r < B * T; ++r) {
          int best = 0;
          for (int c = 1; c < V; ++c) {
            if (lg[static_cast<std::size_t>(r) * V + c] > lg[static_cast<std::size_t>(r) * V + best]) {
              best = c;
            }
          }
          if (best == labels[static_cast<std::size_t>(r)]) ++correct;
        }
        acc_now = static_cast<float>(correct) / static_cast<float>(B * T);
      }
      loss.backward();
      opt_adam.step();
      if (report) {
        std::cout << "  step " << std::setw(4) << step << "  loss " << std::fixed
                  << std::setprecision(6) << loss_now << "  acc " << std::setprecision(3)
                  << acc_now << "  gpu " << std::setprecision(3) << gpu_ms << " ms\n";
      }
    }
    ctx->flush();
    const auto end = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - start).count();
    const double tokens = static_cast<double>(B) * T * opt.steps;
    std::cout << "  final:     loss " << std::fixed << std::setprecision(6) << loss_now
              << "  acc " << std::setprecision(3) << acc_now << "\n";
    std::cout << "  timing:    " << std::setprecision(3) << (ms / opt.steps) << " ms/step, "
              << std::setprecision(0) << (tokens / (ms * 1.0e-3)) << " tokens/s\n";
    if (opt.steps == 0) return 0;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
