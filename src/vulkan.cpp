#include <cstdio>
#include "owl/vulkan.hpp"

#include "shaders.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace owl
{

  namespace
  {

    // memcpy split over 4 threads once it is large; the source is often a cold file mapping,
    // where page faults dominate and run in parallel.
    void copy_parallel(void *dst, const void *src, std::size_t bytes)
    {
      constexpr std::size_t kThreads = 4;
      if (bytes < (std::size_t{4} << 20))
      {
        std::memcpy(dst, src, bytes);
        return;
      }
      const std::size_t part = (bytes / kThreads + 4095) & ~std::size_t{4095};
      auto run = [=](std::size_t i)
      {
        const std::size_t begin = std::min(bytes, i * part), end = std::min(bytes, begin + part);
        std::memcpy(static_cast<std::uint8_t *>(dst) + begin,
                    static_cast<const std::uint8_t *>(src) + begin, end - begin);
      };
      std::array<std::thread, kThreads - 1> workers;
      for (std::size_t i = 1; i < kThreads; ++i)
        workers[i - 1] = std::thread(run, i);
      run(0);
      for (auto &w : workers)
        w.join();
    }

    const char *result_name(VkResult r)
    {
      switch (r)
      {
      case VK_SUCCESS:
        return "VK_SUCCESS";
      case VK_NOT_READY:
        return "VK_NOT_READY";
      case VK_TIMEOUT:
        return "VK_TIMEOUT";
      case VK_EVENT_SET:
        return "VK_EVENT_SET";
      case VK_EVENT_RESET:
        return "VK_EVENT_RESET";
      case VK_INCOMPLETE:
        return "VK_INCOMPLETE";
      case VK_ERROR_OUT_OF_HOST_MEMORY:
        return "VK_ERROR_OUT_OF_HOST_MEMORY";
      case VK_ERROR_OUT_OF_DEVICE_MEMORY:
        return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
      case VK_ERROR_INITIALIZATION_FAILED:
        return "VK_ERROR_INITIALIZATION_FAILED";
      case VK_ERROR_DEVICE_LOST:
        return "VK_ERROR_DEVICE_LOST";
      case VK_ERROR_MEMORY_MAP_FAILED:
        return "VK_ERROR_MEMORY_MAP_FAILED";
      case VK_ERROR_LAYER_NOT_PRESENT:
        return "VK_ERROR_LAYER_NOT_PRESENT";
      case VK_ERROR_EXTENSION_NOT_PRESENT:
        return "VK_ERROR_EXTENSION_NOT_PRESENT";
      case VK_ERROR_FEATURE_NOT_PRESENT:
        return "VK_ERROR_FEATURE_NOT_PRESENT";
      case VK_ERROR_INCOMPATIBLE_DRIVER:
        return "VK_ERROR_INCOMPATIBLE_DRIVER";
      case VK_ERROR_TOO_MANY_OBJECTS:
        return "VK_ERROR_TOO_MANY_OBJECTS";
      case VK_ERROR_FORMAT_NOT_SUPPORTED:
        return "VK_ERROR_FORMAT_NOT_SUPPORTED";
      case VK_ERROR_FRAGMENTED_POOL:
        return "VK_ERROR_FRAGMENTED_POOL";
      case VK_ERROR_UNKNOWN:
        return "VK_ERROR_UNKNOWN";
      case VK_ERROR_OUT_OF_POOL_MEMORY:
        return "VK_ERROR_OUT_OF_POOL_MEMORY";
      case VK_ERROR_INVALID_EXTERNAL_HANDLE:
        return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
      case VK_ERROR_SURFACE_LOST_KHR:
        return "VK_ERROR_SURFACE_LOST_KHR";
      default:
        return "VK_ERROR_<other>";
      }
    }

    std::string hex_uuid(const std::uint8_t uuid[VK_UUID_SIZE])
    {
      std::ostringstream os;
      for (int i = 0; i < VK_UUID_SIZE; ++i)
      {
        if (i == 4 || i == 6 || i == 8 || i == 10)
          os << '-';
        os << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(uuid[i]);
      }
      return os.str();
    }

    bool has_extension(const std::vector<VkExtensionProperties> &exts, const char *name)
    {
      return std::any_of(exts.begin(), exts.end(), [&](const VkExtensionProperties &e)
                         { return std::strcmp(e.extensionName, name) == 0; });
    }

    // Fence timeout in nanoseconds. OWL_FENCE_TIMEOUT_MS <= 0 means wait forever.
    // The default is generous enough for slow debug builds but still turns a hung
    // shader into a recoverable error instead of an indefinitely frozen process.
    std::uint64_t fence_timeout_ns()
    {
      const char *env = std::getenv("OWL_FENCE_TIMEOUT_MS");
      if (!env || !*env)
        return 30'000ull * 1'000'000ull;
      char *end = nullptr;
      const long ms = std::strtol(env, &end, 10);
      if (end == env)
        return 30'000ull * 1'000'000ull;
      if (ms <= 0)
        return UINT64_MAX;
      return static_cast<std::uint64_t>(ms) * 1'000'000ull;
    }

  } // namespace

  struct MemoryBlock
  {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    std::uint32_t type_index = 0;
    bool host_visible = false;
    void *mapped = nullptr;
    // offset -> size of currently free ranges, kept coalesced.
    std::map<VkDeviceSize, VkDeviceSize> free;
  };

  void fail(const std::string &message) { throw std::runtime_error("OwlCompute: " + message); }

  void check(VkResult result, const char *what)
  {
    if (result != VK_SUCCESS)
    {
      std::ostringstream os;
      os << what << " failed with " << result_name(result) << " (" << static_cast<int>(result)
         << ")";
      if (result == VK_ERROR_DEVICE_LOST)
      {
        os << "; the GPU device was lost (driver reset). Reboot or restart the display "
              "device before running again.";
      }
      fail(os.str());
    }
  }

  // ---------------------------------------------------------------------------
  // Buffer
  // ---------------------------------------------------------------------------

  Buffer::Buffer(Context &ctx, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset,
                 VkDeviceSize size, bool host_visible, void *mapped)
      : ctx_(&ctx), buffer_(buffer), memory_(memory), offset_(offset), size_(size),
        host_visible_(host_visible), mapped_(mapped) {}

  Buffer::~Buffer()
  {
    if (ctx_ && ctx_->device() != VK_NULL_HANDLE)
      ctx_->release_buffer(buffer_, memory_, offset_, size_, host_visible_, mapped_,
                           request_size_);
  }

  Buffer::Buffer(Buffer &&other) noexcept
      : ctx_(other.ctx_), buffer_(other.buffer_), memory_(other.memory_), offset_(other.offset_),
        size_(other.size_), host_visible_(other.host_visible_), mapped_(other.mapped_),
        dirty_(other.dirty_), request_size_(other.request_size_)
  {
    other.ctx_ = nullptr;
    other.buffer_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.offset_ = 0;
    other.size_ = 0;
    other.mapped_ = nullptr;
    other.dirty_ = false;
  }

  Buffer &Buffer::operator=(Buffer &&other) noexcept
  {
    if (this != &other)
    {
      if (ctx_ && ctx_->device() != VK_NULL_HANDLE)
        ctx_->release_buffer(buffer_, memory_, offset_, size_, host_visible_, mapped_,
                             request_size_);
      ctx_ = other.ctx_;
      buffer_ = other.buffer_;
      memory_ = other.memory_;
      offset_ = other.offset_;
      size_ = other.size_;
      host_visible_ = other.host_visible_;
      mapped_ = other.mapped_;
      dirty_ = other.dirty_;
      request_size_ = other.request_size_;
      other.ctx_ = nullptr;
      other.buffer_ = VK_NULL_HANDLE;
      other.memory_ = VK_NULL_HANDLE;
      other.offset_ = 0;
      other.size_ = 0;
      other.mapped_ = nullptr;
      other.dirty_ = false;
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Context
  // ---------------------------------------------------------------------------

  std::shared_ptr<Context> Context::create()
  {
    auto ctx = std::shared_ptr<Context>(new Context());
    ctx->create_instance();
    ctx->pick_device();
    ctx->create_device();
    ctx->create_command_pool();
    ctx->create_descriptor_pool();
    ctx->create_timestamp_pool();
    {
      const char *env = std::getenv("OWL_PROFILE");
      if (env && *env && *env != '0')
        ctx->set_profiling(true);
    }
    return ctx;
  }

  Context::~Context()
  {
    if (device_ != VK_NULL_HANDLE)
    {
      vkDeviceWaitIdle(device_);
      destroy_pending();
      destroy_pool();
      for (auto &[_, p] : pipelines_)
      {
        vkDestroyPipeline(device_, p.pipeline, nullptr);
        vkDestroyPipelineLayout(device_, p.layout, nullptr);
      }
      for (auto &[_, l] : descriptor_layouts_)
        vkDestroyDescriptorSetLayout(device_, l, nullptr);
      if (timestamp_pool_ != VK_NULL_HANDLE)
        vkDestroyQueryPool(device_, timestamp_pool_, nullptr);
      if (profile_pool_ != VK_NULL_HANDLE)
      {
        if (!profile_stats_.empty())
          std::fprintf(stderr, "%s", profile_report().c_str());
        vkDestroyQueryPool(device_, profile_pool_, nullptr);
      }
      if (descriptor_pool_ != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
      if (command_pool_ != VK_NULL_HANDLE)
        vkDestroyCommandPool(device_, command_pool_, nullptr);
      if (fence_ != VK_NULL_HANDLE)
        vkDestroyFence(device_, fence_, nullptr);
      for (VkFence f : ring_fence_)
        if (f != VK_NULL_HANDLE)
          vkDestroyFence(device_, f, nullptr);
      vkDestroyDevice(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE)
      vkDestroyInstance(instance_, nullptr);
  }

  void Context::create_instance()
  {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "OwlCompute";
    app.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app.pEngineName = "OwlCompute";
    app.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;

    const char *validation = std::getenv("OWL_VALIDATION");
    std::vector<const char *> layers;
    if (validation && std::strcmp(validation, "0") != 0)
    {
      layers.push_back("VK_LAYER_KHRONOS_validation");
      ci.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
      ci.ppEnabledLayerNames = layers.data();
    }

    check(vkCreateInstance(&ci, nullptr, &instance_), "vkCreateInstance");
  }

  void Context::pick_device()
  {
    std::uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
    if (count == 0)
      fail("no Vulkan physical devices found");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices");

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (VkPhysicalDevice dev : devices)
    {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(dev, &props);
      std::string name = props.deviceName;
      if (props.vendorID == 0x1002 && name == "AMD Radeon RX 5700")
      {
        chosen = dev;
        break;
      }
    }
    if (chosen == VK_NULL_HANDLE)
    {
      std::ostringstream os;
      os << "AMD Radeon RX 5700 not found. Vulkan devices:";
      for (VkPhysicalDevice dev : devices)
      {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);
        os << "\n  - " << props.deviceName;
      }
      fail(os.str() + "\nOwlCompute has no CPU fallback.");
    }
    physical_device_ = chosen;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device_, &props);
    info_.name = props.deviceName;
    info_.vendor_id = props.vendorID;
    info_.device_id = props.deviceID;
    info_.api_version = props.apiVersion;
    info_.driver_version = props.driverVersion;
    info_.max_workgroup_invocations = props.limits.maxComputeWorkGroupInvocations;
    info_.max_shared_memory = props.limits.maxComputeSharedMemorySize;
    info_.timestamp_period_ns = props.limits.timestampPeriod;

    VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &subgroup;
    subgroup.pNext = &id;
    vkGetPhysicalDeviceProperties2(physical_device_, &props2);
    info_.subgroup_size = subgroup.subgroupSize;
    info_.uuid = hex_uuid(id.deviceUUID);

    std::uint32_t ext_count = 0;
    check(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr),
          "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> exts(ext_count);
    check(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, exts.data()),
          "vkEnumerateDeviceExtensionProperties");
    info_.cooperative_matrix = has_extension(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    push_descriptors_ = has_extension(exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    {
      // OWL_SHADER_STATS=1 prints per-pipeline register/LDS usage (AMD only).
      const char *env = std::getenv("OWL_SHADER_STATS");
      shader_stats_ = env && *env && *env != '0' &&
                      has_extension(exts, VK_AMD_SHADER_INFO_EXTENSION_NAME);
    }

    vkGetPhysicalDeviceMemoryProperties(physical_device_, &memory_properties_);
    for (std::uint32_t i = 0; i < memory_properties_.memoryHeapCount; ++i)
    {
      const auto &heap = memory_properties_.memoryHeaps[i];
      if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      {
        info_.device_local_memory += heap.size;
      }
      else
      {
        info_.host_visible_memory += heap.size;
      }
    }
  }

  void Context::create_device()
  {
    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &family_count, families.data());
    bool found = false;
    for (std::uint32_t i = 0; i < family_count; ++i)
    {
      if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
      {
        queue_family_ = i;
        found = true;
        break;
      }
    }
    if (!found)
      fail("GPU has no compute queue");

    VkPhysicalDeviceVulkan12Features available12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 available2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    available2.pNext = &available12;
    vkGetPhysicalDeviceFeatures2(physical_device_, &available2);
    const VkPhysicalDeviceFeatures &available = available2.features;
    // Packed fp16 arithmetic (RDNA1 v_pk_fma_f16) for the matmul_f16p kernel.
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.shaderFloat16 = available12.shaderFloat16;
    features12.shaderInt8 = available12.shaderInt8;
    features12.storageBuffer8BitAccess = available12.storageBuffer8BitAccess;
    features12.scalarBlockLayout = available12.scalarBlockLayout;
    info_.shader_float16 = available12.shaderFloat16 == VK_TRUE;
    VkPhysicalDeviceFeatures features{};
    features.shaderInt16 = available.shaderInt16;
    features.shaderInt64 = available.shaderInt64;
    features.shaderFloat64 = available.shaderFloat64;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = queue_family_;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;

    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &q;
    ci.pEnabledFeatures = &features;
    ci.pNext = &features12;
    std::vector<const char *> device_exts;
    if (push_descriptors_)
      device_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (shader_stats_)
      device_exts.push_back(VK_AMD_SHADER_INFO_EXTENSION_NAME);
    ci.enabledExtensionCount = static_cast<std::uint32_t>(device_exts.size());
    ci.ppEnabledExtensionNames = device_exts.empty() ? nullptr : device_exts.data();
    check(vkCreateDevice(physical_device_, &ci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
    if (push_descriptors_)
    {
      cmd_push_descriptor_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
          vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
      push_descriptors_ = cmd_push_descriptor_ != nullptr;
    }
  }

  void Context::create_command_pool()
  {
    VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    ci.queueFamilyIndex = queue_family_;
    check(vkCreateCommandPool(device_, &ci, nullptr, &command_pool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = command_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kRing;
    check(vkAllocateCommandBuffers(device_, &ai, ring_cmd_), "vkAllocateCommandBuffers");
    cmd_ = ring_cmd_[0];

    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(device_, &fi, nullptr, &fence_), "vkCreateFence");
    for (VkFence &f : ring_fence_)
      check(vkCreateFence(device_, &fi, nullptr, &f), "vkCreateFence");
  }

  void Context::create_descriptor_pool()
  {
    VkDescriptorPoolSize size{};
    size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    size.descriptorCount = 65536;
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ci.flags = 0;
    ci.maxSets = 16384;
    ci.poolSizeCount = 1;
    ci.pPoolSizes = &size;
    check(vkCreateDescriptorPool(device_, &ci, nullptr, &descriptor_pool_), "vkCreateDescriptorPool");
  }

  void Context::create_timestamp_pool()
  {
    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = 2;
    check(vkCreateQueryPool(device_, &ci, nullptr, &timestamp_pool_), "vkCreateQueryPool");
  }

  namespace
  {
    constexpr std::uint32_t kProfileMaxDispatches = 8192;
  }

  void Context::set_profiling(bool enabled)
  {
    flush();  // also waits for earlier submit()s
    if (enabled && profile_pool_ == VK_NULL_HANDLE)
    {
      VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      ci.queryCount = kProfileMaxDispatches * 2;
      check(vkCreateQueryPool(device_, &ci, nullptr, &profile_pool_), "vkCreateQueryPool");
    }
    profile_ = enabled;
  }

  std::string Context::profile_report() const
  {
    std::vector<std::pair<std::string, ProfileEntry>> rows(profile_stats_.begin(),
                                                           profile_stats_.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto &a, const auto &b)
              { return a.second.ms > b.second.ms; });
    double total = 0.0;
    for (const auto &r : rows)
      total += r.second.ms;
    std::string out = "[owl] GPU profile (per-kernel, ms total / calls / us per call / share)\n";
    char line[256];
    for (const auto &r : rows)
    {
      std::snprintf(line, sizeof(line), "[owl]   %-20s %10.3f ms %8llu %10.2f us %6.1f%%\n",
                    r.first.c_str(), r.second.ms,
                    static_cast<unsigned long long>(r.second.calls),
                    r.second.calls ? 1000.0 * r.second.ms / static_cast<double>(r.second.calls) : 0.0,
                    total > 0.0 ? 100.0 * r.second.ms / total : 0.0);
      out += line;
    }
    std::snprintf(line, sizeof(line), "[owl]   %-20s %10.3f ms\n", "total", total);
    out += line;
    return out;
  }

  std::uint32_t Context::find_memory_type(std::uint32_t type_bits,
                                          VkMemoryPropertyFlags properties) const
  {
    for (std::uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i)
    {
      if ((type_bits & (1u << i)) &&
          (memory_properties_.memoryTypes[i].propertyFlags & properties) == properties)
      {
        return i;
      }
    }
    fail("no suitable Vulkan memory type");
  }

  // ---------------------------------------------------------------------------
  // Memory suballocation
  // ---------------------------------------------------------------------------

  namespace
  {

    constexpr VkDeviceSize kBlockGranularity = 4096;

    VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment)
    {
      return (value + alignment - 1) / alignment * alignment;
    }

  } // namespace

  Context::Allocation Context::allocate_memory(VkDeviceSize size, VkDeviceSize alignment,
                                               bool prefer_device_local,
                                               std::uint32_t type_bits)
  {
    const VkDeviceSize align = std::max(alignment, kBlockGranularity);
    const VkDeviceSize bytes = align_up(size, align);

    std::uint32_t type = UINT32_MAX;
    if (!prefer_device_local)
    {
      const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
      for (std::uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i)
      {
        if ((type_bits & (1u << i)) &&
            (memory_properties_.memoryTypes[i].propertyFlags & cached) == cached)
        {
          type = i;
          break;
        }
      }
    }
    if (type == UINT32_MAX)
    {
      VkMemoryPropertyFlags props = prefer_device_local
                                        ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                        : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      type = find_memory_type(type_bits, props);
    }

    Allocation best{};
    best.size = bytes;
    VkDeviceSize best_fit = ~static_cast<VkDeviceSize>(0);
    for (const auto &block : memory_blocks_)
    {
      if (block->type_index != type)
        continue;
      for (const auto &[offset, range] : block->free)
      {
        if (range >= bytes && range < best_fit)
        {
          best.block = block.get();
          best.offset = offset;
          best_fit = range;
        }
      }
    }
    if (best.block)
    {
      auto it = best.block->free.find(best.offset);
      const VkDeviceSize range = it->second;
      best.block->free.erase(it);
      if (range > bytes)
        best.block->free[best.offset + bytes] = range - bytes;
      return best;
    }

    VkDeviceSize block_size = prefer_device_local ? (64ull << 20) : (16ull << 20);
    if (block_size < bytes)
      block_size = bytes;
    block_size = align_up(block_size, kBlockGranularity);

    auto block = std::make_unique<MemoryBlock>();
    block->size = block_size;
    block->type_index = type;
    block->host_visible =
        (memory_properties_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = block_size;
    ai.memoryTypeIndex = type;
    const VkResult alloc_result = vkAllocateMemory(device_, &ai, nullptr, &block->memory);
    if (alloc_result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
        alloc_result == VK_ERROR_OUT_OF_HOST_MEMORY)
      return Allocation{};  // caller trims the pool and retries
    check(alloc_result, "vkAllocateMemory");
    if (block->host_visible)
    {
      check(vkMapMemory(device_, block->memory, 0, VK_WHOLE_SIZE, 0, &block->mapped),
            "vkMapMemory");
    }
    if (block_size > bytes)
      block->free[bytes] = block_size - bytes;
    best.block = block.get();
    best.offset = 0;
    memory_blocks_.push_back(std::move(block));
    return best;
  }

  void Context::free_memory(VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size)
  {
    for (auto &block : memory_blocks_)
    {
      if (block->memory != memory)
        continue;
      auto it = block->free.lower_bound(offset);
      if (it != block->free.begin())
      {
        auto prev = std::prev(it);
        if (prev->first + prev->second == offset)
        {
          offset = prev->first;
          size += prev->second;
          it = block->free.erase(prev);
        }
      }
      if (it != block->free.end() && offset + size == it->first)
      {
        size += it->second;
        it = block->free.erase(it);
      }
      block->free[offset] = size;
      return;
    }
    fail("freeing memory that does not belong to any block");
  }

  void Context::defer_destroy(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset,
                              VkDeviceSize size, bool host_visible, void *mapped)
  {
    pending_destroy_.push_back(
        PendingDestroy{buffer, memory, offset, size, host_visible, mapped});
  }

  void Context::release_buffer(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset,
                               VkDeviceSize size, bool host_visible, void *mapped,
                               VkDeviceSize request_size)
  {
    if (buffer == VK_NULL_HANDLE)
      return;
    // Pool the buffer with its binding intact. It may still be referenced by
    // the command buffer being recorded, so it is never destroyed here.
    const std::uint64_t key =
        (static_cast<std::uint64_t>(request_size) << 1) | (host_visible ? 1u : 0u);
    buffer_pool_[key].push_back(PooledBuffer{buffer, memory, offset, size, host_visible, mapped});
    pool_bytes_ += size;
  }

  void Context::trim_pool(VkDeviceSize keep_bytes)
  {
    // Largest buffers first: they free the most memory per destroyed handle.
    for (auto it = buffer_pool_.rbegin(); it != buffer_pool_.rend() && pool_bytes_ > keep_bytes; ++it)
    {
      auto &list = it->second;
      while (!list.empty() && pool_bytes_ > keep_bytes)
      {
        const PooledBuffer p = list.back();
        list.pop_back();
        vkDestroyBuffer(device_, p.buffer, nullptr);
        free_memory(p.memory, p.offset, p.size);
        pool_bytes_ -= p.size;
      }
    }
    for (auto it = buffer_pool_.begin(); it != buffer_pool_.end();)
      it = it->second.empty() ? buffer_pool_.erase(it) : std::next(it);
    // Return fully free blocks to the driver.
    for (auto it = memory_blocks_.begin(); it != memory_blocks_.end();)
    {
      MemoryBlock &b = **it;
      if (b.free.size() == 1 && b.free.begin()->first == 0 && b.free.begin()->second == b.size)
      {
        if (b.mapped)
          vkUnmapMemory(device_, b.memory);
        vkFreeMemory(device_, b.memory, nullptr);
        it = memory_blocks_.erase(it);
      }
      else
      {
        ++it;
      }
    }
  }

  std::size_t Context::allocated_bytes() const
  {
    std::size_t total = 0;
    for (const auto &b : memory_blocks_)
      total += static_cast<std::size_t>(b->size);
    return total;
  }

  void Context::destroy_pending()
  {
    for (const PendingDestroy &p : pending_destroy_)
    {
      release_buffer(p.buffer, p.memory, p.offset, p.size, p.host_visible, p.mapped, p.size);
    }
    pending_destroy_.clear();
  }

  void Context::destroy_pool()
  {
    for (auto &[_, list] : buffer_pool_)
    {
      for (const PooledBuffer &p : list)
      {
        if (p.buffer != VK_NULL_HANDLE)
          vkDestroyBuffer(device_, p.buffer, nullptr);
      }
    }
    buffer_pool_.clear();
    pool_bytes_ = 0;
    for (auto &block : memory_blocks_)
    {
      if (block->mapped)
        vkUnmapMemory(device_, block->memory);
      if (block->memory != VK_NULL_HANDLE)
        vkFreeMemory(device_, block->memory, nullptr);
    }
    memory_blocks_.clear();
  }

  std::shared_ptr<Buffer> Context::create_buffer(std::size_t bytes, bool prefer_device_local,
                                                 VkBufferUsageFlags extra_usage)
  {
    const VkDeviceSize requested = static_cast<VkDeviceSize>(std::max<std::size_t>(bytes, 4));
    const VkDeviceSize size = align_up(requested, kBlockGranularity);
    const bool want_host = !prefer_device_local;
    const std::uint64_t key = (static_cast<std::uint64_t>(size) << 1) | (want_host ? 1u : 0u);

    auto pit = buffer_pool_.find(key);
    if (pit != buffer_pool_.end() && !pit->second.empty())
    {
      const PooledBuffer p = pit->second.back();
      pit->second.pop_back();
      pool_bytes_ -= p.size;
      auto b = std::shared_ptr<Buffer>(
          new Buffer(*this, p.buffer, p.memory, p.offset, p.size, p.host_visible, p.mapped));
      b->request_size_ = size;
      // Earlier dispatches in this command buffer may still read this memory.
      b->dirty_ = true;
      return b;
    }

    VkBuffer buffer = VK_NULL_HANDLE;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &ci, nullptr, &buffer), "vkCreateBuffer");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buffer, &req);
    Allocation alloc = allocate_memory(size, req.alignment, prefer_device_local, req.memoryTypeBits);
    if (!alloc.block)
    {
      // Out of memory: submit pending work so pooled buffers are no longer
      // referenced, release the whole pool and retry once.
      flush();  // also waits for earlier submit()s
      trim_pool(0);
      alloc = allocate_memory(size, req.alignment, prefer_device_local, req.memoryTypeBits);
      if (!alloc.block)
      {
        vkDestroyBuffer(device_, buffer, nullptr);
        fail("out of device memory allocating " + std::to_string(size >> 20) + " MiB (" +
             std::to_string(allocated_bytes() >> 20) + " MiB held)");
      }
    }
    check(vkBindBufferMemory(device_, buffer, alloc.block->memory, alloc.offset),
          "vkBindBufferMemory");

    void *mapped = alloc.block->mapped
                       ? static_cast<std::uint8_t *>(alloc.block->mapped) + alloc.offset
                       : nullptr;
    auto b = std::shared_ptr<Buffer>(new Buffer(*this, buffer, alloc.block->memory, alloc.offset,
                                                alloc.size, alloc.block->host_visible, mapped));
    b->request_size_ = size;
    return b;
  }

  void Context::upload_inline(const Buffer &buffer, const void *data, std::size_t bytes)
  {
    if (bytes == 0)
      return;
    if (bytes > 65536 || (bytes & 3u) != 0 || bytes > buffer.size())
    {
      upload(buffer, data, bytes);
      return;
    }
    if (!recording_)
      begin();
    // Earlier dispatches may still use this memory (pooled buffers are reused):
    // order them before the transfer, and the transfer before later dispatches.
    VkBufferMemoryBarrier mb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    mb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    mb.buffer = buffer.handle();
    mb.offset = 0;
    mb.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 1, &mb, 0, nullptr);
    vkCmdUpdateBuffer(cmd_, buffer.handle(), 0, bytes, data);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &mb, 0, nullptr);
    const_cast<Buffer &>(buffer).dirty_ = false;
  }

  void Context::upload(const Buffer &buffer, const void *data, std::size_t bytes,
                       std::size_t offset)
  {
    if (bytes == 0)
      return;
    if (offset + bytes > buffer.size())
      fail("upload exceeds buffer size");
    flush();  // also waits for earlier submit()s

    if (buffer.host_visible() && buffer.mapped())
    {
      std::memcpy(static_cast<std::uint8_t *>(buffer.mapped()) + offset, data, bytes);
      return;
    }

    // Large uploads go through one fixed-size staging buffer that the pool keeps reusing: a
    // fresh host allocation per tensor costs more in page faults than the copy itself.
    constexpr std::size_t kChunk = std::size_t{32} << 20;
    const auto *src = static_cast<const std::uint8_t *>(data);
    for (; bytes > kChunk; bytes -= kChunk, src += kChunk, offset += kChunk)
      upload(buffer, src, kChunk, offset);
    const std::size_t request = bytes > (std::size_t{1} << 20) ? kChunk : bytes;
    auto staging = create_buffer(request, false, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    copy_parallel(staging->mapped(), src, bytes);
    immediate_submit([&](VkCommandBuffer cmd)
                     {
    VkBufferCopy copy{};
    copy.srcOffset = 0;
    copy.dstOffset = offset;
    copy.size = bytes;
    vkCmdCopyBuffer(cmd, staging->handle(), buffer.handle(), 1, &copy);
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer.handle();
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0,
                         nullptr); });
  }

  void Context::download(const Buffer &buffer, void *data, std::size_t bytes,
                         std::size_t offset)
  {
    if (bytes == 0)
      return;
    if (offset + bytes > buffer.size())
      fail("download exceeds buffer size");
    flush();

    if (buffer.host_visible() && buffer.mapped())
    {
      std::memcpy(data, static_cast<const std::uint8_t *>(buffer.mapped()) + offset, bytes);
      return;
    }

    auto staging = create_buffer(bytes, false, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    immediate_submit([&](VkCommandBuffer cmd)
                     {
    VkBufferCopy copy{};
    copy.srcOffset = offset;
    copy.dstOffset = 0;
    copy.size = bytes;
    vkCmdCopyBuffer(cmd, buffer.handle(), staging->handle(), 1, &copy); });
    std::memcpy(data, staging->mapped(), bytes);
  }

  void Context::begin()
  {
    if (recording_)
      return;
    if (!push_descriptors_)
    {
      check(vkResetDescriptorPool(device_, descriptor_pool_, 0), "vkResetDescriptorPool");
    }
    wait_ring(ring_idx_);
    cmd_ = ring_cmd_[ring_idx_];
    check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
    const bool first_in_span = !span_open_;
    if (first_in_span)
      vkCmdResetQueryPool(cmd_, timestamp_pool_, 0, 2);
    if (profile_)
    {
      vkCmdResetQueryPool(cmd_, profile_pool_, 0, kProfileMaxDispatches * 2);
      profile_count_ = 0;
      profile_names_.clear();
    }
    if (first_in_span)
      vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamp_pool_, 0);
    span_open_ = true;
    recording_ = true;
    last_gpu_ms_ = 0.0;
  }

  void Context::wait_ring(int i)
  {
    if (!ring_busy_[i])
      return;
    const VkResult wait = vkWaitForFences(device_, 1, &ring_fence_[i], VK_TRUE, fence_timeout_ns());
    ring_busy_[i] = false;
    if (wait == VK_TIMEOUT)
      fail("GPU command buffer did not finish within OWL_FENCE_TIMEOUT_MS; the shader may "
           "have hung the device");
    check(wait, "vkWaitForFences");
  }

  void Context::end_and_submit(VkFence fence)
  {
    check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
    check(vkResetFences(device_, 1, &fence), "vkResetFences");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd_;
    recording_ = false;
    check(vkQueueSubmit(queue_, 1, &submit, fence), "vkQueueSubmit");
    ring_busy_[ring_idx_] = true;
    ring_idx_ = (ring_idx_ + 1) % kRing;
  }

  void Context::submit()
  {
    if (!recording_)
      return;
    // Profiling reads per-command-buffer timestamps, and without push
    // descriptors the shared descriptor pool is reset per command buffer.
    if (profile_ || !push_descriptors_)
    {
      flush();
      return;
    }
    end_and_submit(ring_fence_[ring_idx_]);
  }

  void Context::flush()
  {
    bool any_busy = false;
    for (bool b : ring_busy_)
      any_busy = any_busy || b;
    if (!recording_ && !any_busy)
      return;
    if (!recording_)
      begin();  // empty command buffer that closes the timestamp span
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamp_pool_, 1);
    end_and_submit(ring_fence_[ring_idx_]);
    for (int i = 0; i < kRing; ++i)
      wait_ring(i);
    span_open_ = false;
    destroy_pending();
    // No trimming here: flushes are frequent (every download), and destroying
    // pooled buffers on each one made steady-state training reallocate constantly.
    // Device OOM in create_buffer trims the pool and retries instead.

    std::array<std::uint64_t, 2> ts{};
    VkResult r = vkGetQueryPoolResults(device_, timestamp_pool_, 0, 2, sizeof(ts), ts.data(),
                                       sizeof(std::uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r == VK_SUCCESS && ts[1] >= ts[0])
    {
      last_gpu_ms_ = static_cast<double>(ts[1] - ts[0]) * info_.timestamp_period_ns / 1.0e6;
    }

    if (profile_ && profile_count_ > 0)
    {
      std::vector<std::uint64_t> pts(static_cast<std::size_t>(profile_count_) * 2);
      if (vkGetQueryPoolResults(device_, profile_pool_, 0, profile_count_ * 2,
                                pts.size() * sizeof(std::uint64_t), pts.data(),
                                sizeof(std::uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
      {
        std::uint64_t prev_end = 0;
        for (std::uint32_t i = 0; i < profile_count_; ++i)
        {
          const std::uint64_t start = std::max(pts[2 * i], prev_end);
          const std::uint64_t end = pts[2 * i + 1];
          const double ms = end > start
                                ? static_cast<double>(end - start) * info_.timestamp_period_ns / 1.0e6
                                : 0.0;
          ProfileEntry &e = profile_stats_[profile_names_[i]];
          e.ms += ms;
          e.calls += 1;
          static const bool trace = [] {
            const char *v = std::getenv("OWL_PROFILE");
            return v && v[0] == '3';
          }();
          if (trace)
            std::fprintf(stderr, "[owl-trace] %5u %-40s stamp %+9.2f us  run %9.2f us\n", i,
                         profile_names_[i].c_str(),
                         prev_end ? (static_cast<double>(pts[2 * i]) - static_cast<double>(prev_end)) *
                                        info_.timestamp_period_ns / 1.0e3
                                  : 0.0,
                         ms * 1.0e3);
          prev_end = std::max(prev_end, end);
        }
      }
      profile_count_ = 0;
    }
  }

  void Context::immediate_submit(const std::function<void(VkCommandBuffer)> &record)
  {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = command_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    check(vkAllocateCommandBuffers(device_, &ai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    record(cmd);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
    check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
    const VkResult wait = vkWaitForFences(device_, 1, &fence_, VK_TRUE, fence_timeout_ns());
    if (wait == VK_TIMEOUT)
    {
      fail("GPU transfer did not finish within OWL_FENCE_TIMEOUT_MS; the device may have hung");
    }
    check(wait, "vkWaitForFences");
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
  }

  VkDescriptorSetLayout Context::descriptor_layout(std::uint32_t binding_count)
  {
    auto it = descriptor_layouts_.find(binding_count);
    if (it != descriptor_layouts_.end())
      return it->second;
    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (std::uint32_t i = 0; i < binding_count; ++i)
    {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (push_descriptors_)
      ci.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    ci.bindingCount = binding_count;
    ci.pBindings = bindings.data();
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    check(vkCreateDescriptorSetLayout(device_, &ci, nullptr, &layout), "vkCreateDescriptorSetLayout");
    descriptor_layouts_[binding_count] = layout;
    return layout;
  }

  VkDescriptorSet Context::allocate_descriptor_set(std::uint32_t binding_count,
                                                   const std::vector<const Buffer *> &buffers)
  {
    if (buffers.size() != binding_count)
      fail("descriptor binding count mismatch");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = descriptor_pool_;
    VkDescriptorSetLayout layout = descriptor_layout(binding_count);
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult r = vkAllocateDescriptorSets(device_, &ai, &set);
    if (r != VK_SUCCESS)
      check(r, "vkAllocateDescriptorSets");

    std::vector<VkDescriptorBufferInfo> infos(binding_count);
    std::vector<VkWriteDescriptorSet> writes(binding_count);
    for (std::uint32_t i = 0; i < binding_count; ++i)
    {
      if (!buffers[i])
        fail("null storage buffer binding");
      infos[i].buffer = buffers[i]->handle();
      infos[i].offset = 0;
      infos[i].range = VK_WHOLE_SIZE;
      writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, binding_count, writes.data(), 0, nullptr);
    return set;
  }

  Context::PipelineEntry &Context::pipeline_entry(const char *shader,
                                                  std::uint32_t binding_count)
  {
    // Zero-allocation FNV-1a fast path (avoids std::string allocations per dispatch).
    std::uint64_t h = 14695981039346656037ULL ^ static_cast<std::uint64_t>(binding_count);
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(shader); *p; ++p)
    {
      h ^= *p;
      h *= 1099511628211ULL;
    }
    if (auto fit = fast_pipelines_.find(h); fit != fast_pipelines_.end())
    {
      if (fit->second.bindings == binding_count &&
          (fit->second.name == shader || std::strcmp(fit->second.name, shader) == 0))
        return *fit->second.entry;
    }

    std::string key = std::string(shader) + "#" + std::to_string(binding_count);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end())
    {
      const char *stable_name = it->first.c_str();
      for (const auto &s : shaders::kShaders)
      {
        if (std::strcmp(s.name, shader) == 0)
        {
          stable_name = s.name;
          break;
        }
      }
      fast_pipelines_[h] = FastPipelineKey{stable_name, binding_count, &it->second};
      return it->second;
    }

    const shaders::EmbeddedShader *found = nullptr;
    for (const auto &s : shaders::kShaders)
    {
      if (std::strcmp(s.name, shader) == 0)
      {
        found = &s;
        break;
      }
    }
    // OWL_SPV_DIR=<dir>: load <dir>/<shader>.spv instead of the embedded copy
    // when present (kernel experiments without relinking).
    std::vector<std::uint32_t> override_words;
    if (const char *dir = std::getenv("OWL_SPV_DIR"))
    {
      const std::string path = std::string(dir) + "/" + shader + ".spv";
      if (FILE *f = std::fopen(path.c_str(), "rb"))
      {
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        override_words.resize(static_cast<std::size_t>(n) / 4);
        std::fread(override_words.data(), 4, override_words.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "[owl] %s from %s\n", shader, path.c_str());
      }
    }
    if (!found && override_words.empty())
      fail(std::string("SPIR-V shader not embedded: ") + shader);

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = override_words.empty() ? found->byte_size : override_words.size() * 4;
    smi.pCode = override_words.empty() ? found->words : override_words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device_, &smi, nullptr, &module), "vkCreateShaderModule");

    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkDescriptorSetLayout set_layout = descriptor_layout(binding_count);
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = 256;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    check(vkCreatePipelineLayout(device_, &pli, nullptr, &pipeline_layout),
          "vkCreatePipelineLayout");

    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = pipeline_layout;
    VkPipeline p = VK_NULL_HANDLE;
    check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p),
          "vkCreateComputePipelines");
    vkDestroyShaderModule(device_, module, nullptr);

    if (shader_stats_)
    {
      auto get_info = reinterpret_cast<PFN_vkGetShaderInfoAMD>(
          vkGetDeviceProcAddr(device_, "vkGetShaderInfoAMD"));
      VkShaderStatisticsInfoAMD st{};
      std::size_t size = sizeof(st);
      if (get_info && get_info(device_, p, VK_SHADER_STAGE_COMPUTE_BIT,
                               VK_SHADER_INFO_TYPE_STATISTICS_AMD, &size, &st) == VK_SUCCESS)
      {
        std::fprintf(stderr,
                     "[owl] %-18s vgpr %3u/%3u  sgpr %3u/%3u  lds %6zu B  scratch %zu B\n",
                     shader, st.resourceUsage.numUsedVgprs, st.numAvailableVgprs,
                     st.resourceUsage.numUsedSgprs, st.numAvailableSgprs,
                     static_cast<std::size_t>(st.resourceUsage.ldsUsageSizeInBytes),
                     static_cast<std::size_t>(st.resourceUsage.scratchMemUsageInBytes));
      }
      // OWL_SHADER_DISASM=<dir> also writes <dir>/<shader>.s (AMD ISA).
      const char *dir = std::getenv("OWL_SHADER_DISASM");
      std::size_t len = 0;
      if (get_info && dir && *dir &&
          get_info(device_, p, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD,
                   &len, nullptr) == VK_SUCCESS && len > 0)
      {
        std::string text(len, '\0');
        if (get_info(device_, p, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD,
                     &len, text.data()) == VK_SUCCESS)
        {
          const std::string path = std::string(dir) + "/" + shader + ".s";
          if (std::FILE *f = std::fopen(path.c_str(), "wb"))
          {
            std::fwrite(text.data(), 1, std::strlen(text.c_str()), f);
            std::fclose(f);
          }
        }
      }
    }

    PipelineEntry entry{p, pipeline_layout};
    auto [slot, inserted] = pipelines_.emplace(std::move(key), entry);
    (void)inserted;
    fast_pipelines_[h] = FastPipelineKey{found ? found->name : slot->first.c_str(), binding_count,
                                         &slot->second};
    return slot->second;
  }

  void Context::dispatch_impl(const char *shader, const Buffer *const *buffers,
                              std::size_t buffer_count, const void *push_constants,
                              std::uint32_t push_size, std::uint32_t groups_x,
                              std::uint32_t groups_y, std::uint32_t groups_z,
                              std::uint32_t write_mask)
  {
    if (groups_x == 0 || groups_y == 0 || groups_z == 0)
      return;
    if (push_size > 256)
      fail("push constants exceed 256 bytes");
    if (buffer_count == 0 || buffer_count > 16)
      fail("dispatch supports 1..16 buffers");
    if (!recording_)
      begin();

    PipelineEntry &entry = pipeline_entry(shader, static_cast<std::uint32_t>(buffer_count));

    // Only synchronise buffers that a previous dispatch may have written. Ops on
    // disjoint buffers can then run back-to-back without a global barrier.
    std::array<VkBufferMemoryBarrier, 16> barriers{};
    std::uint32_t barrier_count = 0;
    for (std::size_t i = 0; i < buffer_count; ++i)
    {
      const Buffer *b = buffers[i];
      if (!b->dirty_)
        continue;
      bool duplicate = false;
      for (std::size_t j = 0; j < i; ++j)
      {
        if (buffers[j] == b)
        {
          duplicate = true;
          break;
        }
      }
      if (duplicate)
        continue;
      VkBufferMemoryBarrier &mb = barriers[barrier_count++];
      mb = VkBufferMemoryBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      mb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      mb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      mb.buffer = b->buffer_;
      mb.offset = 0;
      mb.size = VK_WHOLE_SIZE;
      const_cast<Buffer *>(b)->dirty_ = false;
    }
    if (barrier_count > 0)
    {
      vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, barrier_count,
                           barriers.data(), 0, nullptr);
    }

    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);

    VkDescriptorBufferInfo infos[16];
    VkWriteDescriptorSet writes[16];
    for (std::size_t i = 0; i < buffer_count; ++i)
    {
      if (!buffers[i])
        fail("null storage buffer binding");
      infos[i].buffer = buffers[i]->handle();
      infos[i].offset = 0;
      infos[i].range = VK_WHOLE_SIZE;
      writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = VK_NULL_HANDLE;
      writes[i].dstBinding = static_cast<std::uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }

    if (push_descriptors_)
    {
      cmd_push_descriptor_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, entry.layout, 0,
                           static_cast<std::uint32_t>(buffer_count), writes);
    }
    else
    {
      VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      ai.descriptorPool = descriptor_pool_;
      VkDescriptorSetLayout set_layout = descriptor_layout(static_cast<std::uint32_t>(buffer_count));
      ai.descriptorSetCount = 1;
      ai.pSetLayouts = &set_layout;
      VkDescriptorSet set = VK_NULL_HANDLE;
      check(vkAllocateDescriptorSets(device_, &ai, &set), "vkAllocateDescriptorSets");
      for (std::size_t i = 0; i < buffer_count; ++i)
        writes[i].dstSet = set;
      vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(buffer_count), writes, 0, nullptr);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, entry.layout, 0, 1, &set, 0,
                              nullptr);
    }

    if (push_size > 0 && push_constants)
    {
      vkCmdPushConstants(cmd_, entry.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size,
                         push_constants);
    }
    const bool timed = profile_ && profile_count_ < kProfileMaxDispatches;
    // Start stamp once earlier work has drained: a top-of-pipe stamp is taken
    // before the driver's (deferred) barrier wait and charged the previous
    // kernel's tail to small kernels that follow big ones.
    if (timed)
      vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile_pool_,
                          profile_count_ * 2);
    vkCmdDispatch(cmd_, groups_x, groups_y, groups_z);
    if (timed)
    {
      vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile_pool_,
                          profile_count_ * 2 + 1);
      static const bool detail = [] {
        const char *e = std::getenv("OWL_PROFILE");
        return e && (e[0] == '2' || e[0] == '3');
      }();
      if (detail)
        profile_names_.push_back(std::string(shader) + " [" + std::to_string(groups_x) + "," +
                                 std::to_string(groups_y) + "," + std::to_string(groups_z) + "]");
      else
        profile_names_.push_back(shader);
      ++profile_count_;
    }

    for (std::size_t i = 0; i < buffer_count; ++i)
    {
      if ((write_mask & (1u << i)) != 0u)
        const_cast<Buffer *>(buffers[i])->dirty_ = true;
    }
  }

  void Context::dispatch(const char *shader, const std::vector<const Buffer *> &buffers,
                         const void *push_constants, std::uint32_t push_size,
                         std::uint32_t groups_x, std::uint32_t groups_y,
                         std::uint32_t groups_z, std::uint32_t write_mask)
  {
    dispatch_impl(shader, buffers.data(), buffers.size(), push_constants, push_size, groups_x,
                  groups_y, groups_z, write_mask);
  }

  void Context::dispatch(const char *shader, std::initializer_list<const Buffer *> buffers,
                         const void *push_constants, std::uint32_t push_size,
                         std::uint32_t groups_x, std::uint32_t groups_y,
                         std::uint32_t groups_z, std::uint32_t write_mask)
  {
    dispatch_impl(shader, buffers.begin(), buffers.size(), push_constants, push_size, groups_x,
                  groups_y, groups_z, write_mask);
  }

} // namespace owl
