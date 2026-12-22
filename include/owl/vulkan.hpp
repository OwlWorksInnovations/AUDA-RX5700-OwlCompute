#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace owl {

[[noreturn]] void fail(const std::string& message);
void check(VkResult result, const char* what);

struct DeviceInfo {
  std::string name;
  std::string driver_name;
  std::string driver_info;
  std::string uuid;
  std::uint32_t vendor_id = 0;
  std::uint32_t device_id = 0;
  std::uint32_t api_version = 0;
  std::uint32_t driver_version = 0;
  std::uint32_t subgroup_size = 0;
  std::uint32_t max_workgroup_invocations = 0;
  std::uint32_t max_shared_memory = 0;
  std::uint64_t device_local_memory = 0;
  std::uint64_t host_visible_memory = 0;
  float timestamp_period_ns = 0.0f;
  bool cooperative_matrix = false;
  bool shader_float16 = false;
};

class Context;

// One large VkDeviceMemory allocation carved into buffer-sized ranges.
struct MemoryBlock;

class Buffer {
 public:
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;

  VkBuffer handle() const { return buffer_; }
  VkDeviceSize size() const { return size_; }
  bool host_visible() const { return host_visible_; }
  void* mapped() const { return mapped_; }

  // Incremented by in-place writers (optimizer steps, fill/zero, copy/add into,
  // uploads). Lets derived copies such as the fp16 weight cache detect staleness.
  std::uint64_t version() const { return version_; }
  void bump_version() { ++version_; }

 private:
  friend class Context;
  Buffer(Context& ctx, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset,
         VkDeviceSize size, bool host_visible, void* mapped);
  Context* ctx_ = nullptr;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkDeviceSize offset_ = 0;
  VkDeviceSize size_ = 0;
  bool host_visible_ = false;
  void* mapped_ = nullptr;
  std::uint64_t version_ = 0;
  // Set when a recorded dispatch may have written this buffer; drives
  // per-buffer memory barriers instead of a blanket barrier after every op.
  bool dirty_ = false;
  // Aligned size the buffer was requested with; the pool key on release.
  VkDeviceSize request_size_ = 0;
};

class Context : public std::enable_shared_from_this<Context> {
 public:
  static std::shared_ptr<Context> create();
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  const DeviceInfo& info() const { return info_; }
  VkDevice device() const { return device_; }
  VkPhysicalDevice physical_device() const { return physical_device_; }
  VkCommandBuffer command_buffer() const { return cmd_; }

  std::shared_ptr<Buffer> create_buffer(std::size_t bytes, bool prefer_device_local = true,
                                        VkBufferUsageFlags extra_usage = 0);
  void upload(const Buffer& buffer, const void* data, std::size_t bytes,
              std::size_t offset = 0);
  // Upload recorded into the command stream (vkCmdUpdateBuffer): no wait for
  // queued GPU work. bytes <= 65536 and a multiple of 4; otherwise upload().
  void upload_inline(const Buffer& buffer, const void* data, std::size_t bytes);
  void download(const Buffer& buffer, void* data, std::size_t bytes,
                std::size_t offset = 0);

  void begin();
  bool recording() const { return recording_; }
  // Submit everything recorded so far and wait for it (and any earlier
  // submit()s) to finish.
  void flush();
  // Hand the recorded work to the GPU without waiting, then keep recording
  // into the next command buffer of a small ring, so the CPU records step N+1
  // while the GPU runs step N. Ordering across submissions comes from the
  // per-buffer barriers. Equivalent to flush() while profiling.
  void submit();
  double last_gpu_ms() const { return last_gpu_ms_; }
  // Device memory currently held in VkDeviceMemory blocks (live + pooled).
  std::size_t allocated_bytes() const;
  std::size_t pooled_bytes() const { return static_cast<std::size_t>(pool_bytes_); }
  // Destroy pooled buffers, largest first, until at most keep_bytes remain. Flush first.
  void trim_pool(VkDeviceSize keep_bytes);

  // Per-kernel GPU profiler, enabled with OWL_PROFILE=1 (or set_profiling).
  // Every dispatch is bracketed by timestamps; a dispatch's time is its end
  // minus max(its start, the previous dispatch's end), so overlapping
  // dispatches are not double counted. Totals are summed per shader name and
  // printed to stderr when the context is destroyed.
  struct ProfileEntry {
    double ms = 0.0;
    std::uint64_t calls = 0;
  };
  void set_profiling(bool enabled);
  bool profiling() const { return profile_; }
  const std::map<std::string, ProfileEntry>& profile() const { return profile_stats_; }
  void reset_profile() { profile_stats_.clear(); }
  std::string profile_report() const;

  // Record one compute dispatch and a conservative global memory barrier.
  // write_mask bit i indicates buffer i is written by the shader (default: all).
  void dispatch(const char* shader, const std::vector<const Buffer*>& buffers,
                const void* push_constants, std::uint32_t push_size,
                std::uint32_t groups_x, std::uint32_t groups_y = 1,
                std::uint32_t groups_z = 1, std::uint32_t write_mask = ~0u);

  // Convenience overload for one or more buffers.
  void dispatch(const char* shader, std::initializer_list<const Buffer*> buffers,
                const void* push_constants, std::uint32_t push_size,
                std::uint32_t groups_x, std::uint32_t groups_y = 1,
                std::uint32_t groups_z = 1, std::uint32_t write_mask = ~0u);
  std::uint32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags properties) const;

 private:
  friend class Buffer;
  struct PendingDestroy {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize offset;
    VkDeviceSize size;
    bool host_visible;
    void* mapped;
  };
  struct Allocation {
    MemoryBlock* block = nullptr;
    VkDeviceSize offset = 0;
    // Bytes reserved from the block. This can exceed the requested size when the
    // buffer's required alignment is larger than the allocation granularity, so
    // it is the value that must be handed back to free_memory().
    VkDeviceSize size = 0;
  };
  Allocation allocate_memory(VkDeviceSize size, VkDeviceSize alignment, bool prefer_device_local,
                             std::uint32_t type_bits);
  void free_memory(VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size);
  void defer_destroy(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset,
                     VkDeviceSize size, bool host_visible, void* mapped);
  void release_buffer(VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset,
                      VkDeviceSize size, bool host_visible, void* mapped,
                      VkDeviceSize request_size);
  // Destroy pooled buffers until at most keep_bytes remain pooled, then free
  // memory blocks that became empty. Must not be called while recording.
  void destroy_pending();
  void destroy_pool();
  Context() = default;
  void create_instance();
  void pick_device();
  void create_device();
  void create_command_pool();
  void create_descriptor_pool();
  void create_timestamp_pool();

  VkDescriptorSet allocate_descriptor_set(std::uint32_t binding_count,
                                          const std::vector<const Buffer*>& buffers);
  VkDescriptorSetLayout descriptor_layout(std::uint32_t binding_count);
  struct PipelineEntry {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
  };
  PipelineEntry& pipeline_entry(const char* shader, std::uint32_t binding_count);
  void dispatch_impl(const char* shader, const Buffer* const* buffers, std::size_t buffer_count,
                     const void* push_constants, std::uint32_t push_size,
                     std::uint32_t groups_x, std::uint32_t groups_y, std::uint32_t groups_z,
                     std::uint32_t write_mask);
  void immediate_submit(const std::function<void(VkCommandBuffer)>& record);

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  std::uint32_t queue_family_ = 0;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  static constexpr int kRing = 3;
  VkCommandBuffer ring_cmd_[kRing] = {};
  VkFence ring_fence_[kRing] = {};
  bool ring_busy_[kRing] = {};
  int ring_idx_ = 0;
  bool span_open_ = false;  // timestamp 0 written; closed by flush()
  void wait_ring(int i);
  void end_and_submit(VkFence fence);

  DeviceInfo info_{};
  VkPhysicalDeviceMemoryProperties memory_properties_{};
  bool recording_ = false;
  double last_gpu_ms_ = 0.0;
  bool profile_ = false;
  VkQueryPool profile_pool_ = VK_NULL_HANDLE;
  std::uint32_t profile_count_ = 0;  // dispatches timed in the current command buffer
  std::vector<std::string> profile_names_;
  std::map<std::string, ProfileEntry> profile_stats_;

  std::unordered_map<std::uint32_t, VkDescriptorSetLayout> descriptor_layouts_;
  std::unordered_map<std::string, PipelineEntry> pipelines_;
  struct FastPipelineKey {
    const char* name;
    std::uint32_t bindings;
    PipelineEntry* entry;
  };
  std::unordered_map<std::uint64_t, FastPipelineKey> fast_pipelines_;
  std::vector<PendingDestroy> pending_destroy_;
  // Released buffers keep their memory binding (a VkBuffer may only be bound
  // once) and are reused whole by size. Reuse is allowed while recording: the
  // reused Buffer starts dirty, so its first dispatch gets a barrier that
  // orders it after every earlier reader of the same memory.
  struct PooledBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;  // bytes reserved from the block
    bool host_visible = false;
    void* mapped = nullptr;
  };
  std::map<std::uint64_t, std::vector<PooledBuffer>> buffer_pool_;
  VkDeviceSize pool_bytes_ = 0;
  VkDeviceSize pool_limit_ = 1ull << 30;
  std::vector<std::unique_ptr<MemoryBlock>> memory_blocks_;
  bool push_descriptors_ = false;
  bool shader_stats_ = false;
  PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_ = nullptr;
};

}  // namespace owl
