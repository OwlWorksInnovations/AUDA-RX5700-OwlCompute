#include "owl/nn.hpp"
#include "owl/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct Options {
  int steps = 300;
  int hidden = 32;
  int samples_per_class = 96;
  int classes = 4;
  int print_every = 25;
  float lr = 0.05f;
  float weight_decay = 0.0f;
  std::string optimizer = "adam";
  std::uint32_t seed = 1234;
  bool cpu = true;
};

int argmax(const float* row, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (row[i] > row[best]) best = i;
  }
  return best;
}

float accuracy(const std::vector<float>& logits, const std::vector<int>& labels, int classes) {
  int correct = 0;
  const int batch = static_cast<int>(labels.size());
  for (int i = 0; i < batch; ++i) {
    if (argmax(&logits[static_cast<std::size_t>(i) * classes], classes) == labels[i]) ++correct;
  }
  return static_cast<float>(correct) / static_cast<float>(batch);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) owl::fail("missing value for " + a);
      return argv[++i];
    };
    if (a == "--steps") o.steps = std::stoi(next());
    else if (a == "--hidden") o.hidden = std::stoi(next());
    else if (a == "--samples") o.samples_per_class = std::stoi(next());
    else if (a == "--classes") o.classes = std::stoi(next());
    else if (a == "--lr") o.lr = std::stof(next());
    else if (a == "--wd") o.weight_decay = std::stof(next());
    else if (a == "--optimizer") o.optimizer = next();
    else if (a == "--seed") o.seed = static_cast<std::uint32_t>(std::stoul(next()));
    else if (a == "--print-every") o.print_every = std::stoi(next());
    else if (a == "--no-cpu") o.cpu = false;
    else if (a == "--help") {
      std::cout << "usage: owl_train [--steps N] [--hidden N] [--samples N] [--classes N]\n"
                   "                 [--lr F] [--wd F] [--optimizer sgd|adam] [--seed N]\n"
                   "                 [--no-cpu] [--print-every N]\n";
      std::exit(0);
    } else {
      owl::fail("unknown option: " + a);
    }
  }
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    auto ctx = owl::Context::create();
    const auto& info = ctx->info();
    std::cout << "OwlCompute MLP training\n";
    std::cout << "  GPU:        " << info.name << " (" << info.uuid << ")\n";
    std::cout << "  Vulkan:     " << VK_API_VERSION_MAJOR(info.api_version) << "."
              << VK_API_VERSION_MINOR(info.api_version) << "."
              << VK_API_VERSION_PATCH(info.api_version) << "\n";
    std::cout << "  subgroup:   " << info.subgroup_size << "\n";

    const owl::Dataset data =
        owl::make_blob_dataset(opt.seed ^ 0x9e3779b9u, opt.samples_per_class, opt.classes, 0.18f);
    const owl::MlpWeights weights =
        owl::make_mlp_weights(data.features, opt.hidden, data.classes, opt.seed);
    const bool use_adam = opt.optimizer == "adam";
    if (!use_adam && opt.optimizer != "sgd") owl::fail("optimizer must be sgd or adam");

    auto x = owl::tensor_from_host(ctx, {data.samples, data.features}, owl::DType::Float32,
                                   data.x.data());
    auto y = owl::tensor_from_host(ctx, {data.samples}, owl::DType::Int32, data.y.data());

    owl::Mlp mlp(ctx, weights);
    owl::CpuMlp cpu;
    if (opt.cpu) cpu = owl::cpu_mlp_from_weights(weights);

    std::cout << "  dataset:    " << data.samples << " samples, " << data.features
              << " features, " << data.classes << " classes\n";
    std::cout << "  model:      " << data.features << " -> " << opt.hidden << " -> "
              << data.classes << " (" << (data.features * opt.hidden + opt.hidden +
                                          opt.hidden * data.classes + data.classes)
              << " parameters)\n";
    std::cout << "  optimizer:  " << opt.optimizer << " lr=" << opt.lr
              << " wd=" << opt.weight_decay << "\n";

    double gpu_ms_total = 0.0;
    double wall_ms_total = 0.0;
    float last_loss = 0.0f;
    float cpu_loss = 0.0f;
    std::vector<float> last_gpu_logits;
    const auto wall_start = std::chrono::steady_clock::now();

    for (int step = 1; step <= opt.steps; ++step) {
      const auto step_start = std::chrono::steady_clock::now();
      mlp.zero_grad();
      auto logits = mlp.forward(x);
      auto loss = owl::cross_entropy(logits, y);
      loss.backward();
      if (use_adam) {
        mlp.adam_update(step, opt.lr, 0.9f, 0.999f, 1e-8f, opt.weight_decay);
      } else {
        mlp.sgd_update(opt.lr, opt.weight_decay);
      }
      ctx->flush();
      gpu_ms_total += ctx->last_gpu_ms();
      const auto submit_end = std::chrono::steady_clock::now();
      wall_ms_total +=
          std::chrono::duration<double, std::milli>(submit_end - step_start).count();

      if (opt.cpu) {
        cpu_loss = owl::cpu_mlp_forward_backward(cpu, data, true);
        if (use_adam) cpu_mlp_adam(cpu, step, opt.lr);
        else cpu_mlp_sgd(cpu, opt.lr, opt.weight_decay);
      }

      const bool report = step == 1 || step == opt.steps ||
                          step % static_cast<std::uint32_t>(std::max(1, opt.print_every)) == 0;
      if (report) {
        // Only pull results back to the host when they are actually needed.
        const auto losses = loss.to_float_vector();
        last_loss = std::accumulate(losses.begin(), losses.end(), 0.0f);
        last_gpu_logits = logits.to_float_vector();
        const float acc = accuracy(last_gpu_logits, data.y, data.classes);
        std::cout << "  step " << std::setw(5) << step << "  loss " << std::fixed
                  << std::setprecision(6) << last_loss << "  acc " << std::setprecision(3)
                  << acc;
        if (opt.cpu) std::cout << "  cpu_loss " << std::setprecision(6) << cpu_loss;
        std::cout << "  gpu " << std::setprecision(3) << ctx->last_gpu_ms() << " ms\n";
      }
    }

    const auto wall_end = std::chrono::steady_clock::now();
    const double wall_s = std::chrono::duration<double>(wall_end - wall_start).count();
    const float gpu_acc = accuracy(last_gpu_logits, data.y, data.classes);
    std::cout << "  final:      loss " << std::fixed << std::setprecision(6) << last_loss
              << "  acc " << std::setprecision(4) << gpu_acc << "\n";
    std::cout << "  timing:     " << std::setprecision(3)
              << (wall_ms_total / static_cast<double>(opt.steps)) << " ms/step wall, "
              << (gpu_ms_total / static_cast<double>(opt.steps)) << " ms/step GPU, "
              << (static_cast<double>(data.samples) * opt.steps / wall_s) << " samples/s\n";

    const auto gpu_w1 = mlp.w1().to_float_vector();
    const auto gpu_b1 = mlp.b1().to_float_vector();
    const auto gpu_w2 = mlp.w2().to_float_vector();
    const auto gpu_b2 = mlp.b2().to_float_vector();
    const auto gpu_logits = mlp.forward(x).to_float_vector();
    const float gpu_eval_acc = accuracy(gpu_logits, data.y, data.classes);
    std::cout << "  eval:       loss " << last_loss << " acc " << std::setprecision(4)
              << gpu_eval_acc << "\n";

    if (opt.cpu) {
      const float cpu_eval_acc =
          accuracy(owl::cpu_mlp_logits(cpu, data), data.y, data.classes);
      const float dw1 = max_abs_diff(gpu_w1, cpu.weights.w1);
      const float db1 = max_abs_diff(gpu_b1, cpu.weights.b1);
      const float dw2 = max_abs_diff(gpu_w2, cpu.weights.w2);
      const float db2 = max_abs_diff(gpu_b2, cpu.weights.b2);
      std::cout << "  CPU check:  loss " << std::setprecision(6) << cpu_loss << " acc "
                << std::setprecision(4) << cpu_eval_acc << " max|dW1| " << std::scientific
                << dw1 << " max|db1| " << db1 << " max|dW2| " << dw2 << " max|db2| " << db2
                << "\n";
      const float tol = 5e-3f;
      const bool ok = std::fabs(last_loss - cpu_loss) < tol &&
                      std::fabs(gpu_eval_acc - cpu_eval_acc) < 1e-6f && dw1 < tol &&
                      db1 < tol && dw2 < tol && db2 < tol;
      if (!ok) {
        std::cerr << "  verification: FAIL (tolerance " << tol << ")\n";
        return 2;
      }
      std::cout << "  verification: PASS\n";
    }

    if (!(gpu_ms_total > 0.0)) {
      std::cerr << "  verification: FAIL (no GPU timestamps recorded)\n";
      return 3;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
