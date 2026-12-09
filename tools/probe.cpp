#include "owl/ops.hpp"
#include "owl/tensor.hpp"
#include "owl/vulkan.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
  try {
    auto ctx = owl::Context::create();
    const auto& info = ctx->info();
    std::cout << "OwlCompute Vulkan probe\n";
    std::cout << "  device:              " << info.name << "\n";
    std::cout << "  vendor/device:       0x" << std::hex << info.vendor_id << "/0x"
              << info.device_id << std::dec << "\n";
    std::cout << "  Vulkan API:          " << VK_API_VERSION_MAJOR(info.api_version) << "."
              << VK_API_VERSION_MINOR(info.api_version) << "."
              << VK_API_VERSION_PATCH(info.api_version) << "\n";
    std::cout << "  driver version:      " << info.driver_version << "\n";
    std::cout << "  device UUID:         " << info.uuid << "\n";
    std::cout << "  subgroup size:       " << info.subgroup_size << "\n";
    std::cout << "  max workgroup:       " << info.max_workgroup_invocations << "\n";
    std::cout << "  shared memory:       " << info.max_shared_memory << " bytes\n";
    std::cout << "  device-local memory: " << (info.device_local_memory >> 20) << " MiB\n";
    std::cout << "  host-visible memory: " << (info.host_visible_memory >> 20) << " MiB\n";
    std::cout << "  timestamp period:    " << info.timestamp_period_ns << " ns\n";
    std::cout << "  cooperative matrix:  " << (info.cooperative_matrix ? "advertised" : "no")
              << "\n";

    std::vector<float> a = {1, 2, 3, 4, 5, 6};
    std::vector<float> b = {7, 8, 9, 10, 11, 12};
    auto ta = owl::tensor_from_host(ctx, {2, 3}, owl::DType::Float32, a.data());
    auto tb = owl::tensor_from_host(ctx, {3, 2}, owl::DType::Float32, b.data());
    auto tc = owl::matmul(ta, tb);
    auto c = tc.to_float_vector();
    std::cout << "  matmul result:       ";
    for (float v : c) std::cout << v << " ";
    std::cout << "\n  last GPU command time: " << ctx->last_gpu_ms() << " ms\n";
    const float expected[] = {58, 64, 139, 154};
    for (int i = 0; i < 4; ++i) {
      if (std::fabs(c[static_cast<std::size_t>(i)] - expected[i]) > 1e-4f) {
        std::cerr << "matmul verification failed\n";
        return 2;
      }
    }
    std::cout << "  verification:        PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
