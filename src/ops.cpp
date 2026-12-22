#include "owl/ops.hpp"

#include "ops_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace owl {

namespace {

std::string g_matmul_variant = [] {
  const char* env = std::getenv("OWL_MATMUL_VARIANT");
  return std::string(env && *env ? env : "auto");
}();

struct MatmulKernel {
  const char* shader;
  std::uint32_t tile;
};

// The 128x128 kernel needs enough workgroups to fill the RX 5700's 36 CUs;
// measured crossover vs 64x64 is ~24 output tiles (640x640 square).
bool reg128_fits(std::int64_t M, std::int64_t N) {
  return ((M + 127) / 128) * ((N + 127) / 128) >= 24;
}

// Split-K factor for an untracked X^T @ Y product whose output is too small
// to fill the GPU; 1 means no split.
int split_k_factor(std::int64_t M, std::int64_t N, std::int64_t K, bool trans_a, bool trans_b,
                   bool rg) {
  if (g_matmul_variant != "auto" || rg || !trans_a || trans_b || K < 1024) return 1;
  const std::int64_t tiles = ((M + 63) / 64) * ((N + 63) / 64);
  if (tiles >= 36) return 1;
  int splits = 1;
  while (splits < 16 && tiles * splits < 72 && K % (splits * 2) == 0 && K / (splits * 2) >= 256)
    splits *= 2;
  return splits;
}

MatmulKernel matmul_kernel(std::int64_t M, std::int64_t N) {
  if (g_matmul_variant == "auto") {
    if (reg128_fits(M, N)) return {"matmul_reg128", 128u};
    // Small matmuls are launch/occupancy bound and prefer the cheap 16x16
    // tile. Larger ones amortise the 64x64 register-blocked kernel, which is
    // roughly twice as fast once the tile is well populated.
    if (M >= 256 && N >= 256 && M * N >= 100000) return {"matmul_reg64", 64u};
    // Narrow but tall outputs (e.g. a 64-wide vocab head over 4096 tokens)
    // still fill the GPU with 64x64 tiles.
    if (((M + 63) / 64) * ((N + 63) / 64) >= 64) return {"matmul_reg64", 64u};
    return {"matmul", 16u};
  }
  if (g_matmul_variant == "reg32") return {"matmul_reg32", 32u};
  if (g_matmul_variant == "reg64") return {"matmul_reg64", 64u};
  if (g_matmul_variant == "reg128") return {"matmul_reg128", 128u};
  return {"matmul", 16u};
}

struct MatmulPush {
  int M;
  int N;
  int K;
  int trans_a;
  int trans_b;
  // Per-batch element strides for batched dispatch (z = batch); 0 for matmul.
  // Read only by the reg64/reg128 kernels.
  int stride_a = 0;
  int stride_b = 0;
  int stride_c = 0;
  int lda = 0;  // row strides of A [M,K] / B^T [N,K] (0 = K), reg64/reg128 only
  int ldb = 0;
};

struct BiasPush {
  int rows;
  int cols;
};

struct NPush {
  int n;
};

struct SumRowsPush {
  int rows;
  int cols;
  int rows_per_chunk;
  int accumulate;
};

struct CrossEntropyPush {
  int batch;
  int classes;
  float inv_norm;
};

struct SgdPush {
  int n;
  float lr;
  float weight_decay;
};

struct AdamPush {
  int n;
  int step;
  float lr;
  float beta1;
  float beta2;
  float eps;
  float weight_decay;
  float gscale;
};

struct FillPush {
  int n;
  float value;
};

struct LayernormPush {
  int rows;
  int cols;
  float eps;
};

struct SoftmaxPush {
  int rows;
  int cols;
  int seq;
  int causal;
  float scale;
};

struct BmmPush {
  int batch;
  int M;
  int N;
  int K;
  int trans_a;
  int trans_b;
};

struct MulScalarPush {
  int n;
  float scale;
};

struct Q8Push {
  int M;
  int N;
  int K;
};

struct CastPush {
  int n;
  float scale;
};

struct MatmulF16Push {
  int M;
  int N;
  int K;
  int trans_a;
  int trans_b;
  float alpha;
  int stride_a = 0;  // batched strides, read by the packed kernels only
  int stride_b = 0;
  int stride_c = 0;
  int ksplit = 0;    // matmul_f16p128 split-K chunk (0 = off)
  int lda = 0;       // row strides (0 = K), matmul_f16p32 only
  int ldb = 0;
};

// "fp32" (default), "fp16" (fp16 storage, fp32 math) or "fp16p" (fp16 storage
// and packed fp16 math). Only large matmuls take the fp16 path.
std::string g_matmul_precision = [] {
  const char* env = std::getenv("OWL_MATMUL_PRECISION");
  return std::string(env && *env ? env : "fp32");
}();

// Backward matmuls run in the precision their forward op was recorded with,
// so a precision scope around a forward call covers its gradients too.
struct PrecisionScope {
  std::string saved;
  explicit PrecisionScope(const std::string& p) : saved(g_matmul_precision) {
    g_matmul_precision = p;
  }
  ~PrecisionScope() { g_matmul_precision = saved; }
};

// Gradients are multiplied by this before the fp16 cast and divided back out
// in the kernel epilogue, so small values do not flush to zero.
float g_fp16_grad_scale = [] {
  const char* env = std::getenv("OWL_FP16_GRAD_SCALE");
  return env && *env ? static_cast<float>(std::atof(env)) : 256.0f;
}();

std::uint32_t ceildiv(std::uint32_t a, std::uint32_t b) { return (a + b - 1u) / b; }

void expect_float(const Tensor& t, const char* op) {
  if (t.dtype() != DType::Float32) fail(std::string(op) + " requires float32 tensors");
}

void expect_2d(const Tensor& t, const char* op) {
  if (t.shape().size() != 2) fail(std::string(op) + " requires a 2D tensor");
}

void expect_contiguous_shape(const Tensor& t, const std::vector<std::int64_t>& shape,
                             const char* op) {
  if (t.shape() != shape) fail(std::string(op) + " shape mismatch");
}

Tensor cast_to_f16_scaled(const Tensor& x, float scale) {
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float16, false);
  CastPush pc{static_cast<int>(x.numel()), scale};
  const std::uint32_t quads = ceildiv(static_cast<std::uint32_t>(x.numel()), 4u);
  out.context().dispatch("cast_f32_to_f16", {x.buffer().get(), out.buffer().get()}, &pc,
                         sizeof(pc), ceildiv(quads, 256u));
  return out;
}

// 128x128 packed kernel (8x8 per thread), opt-in with OWL_WIDE_GEMM=1. On the
// RX 5700 it needs 168-212 VGPRs and runs 6.0-7.5 TFLOP/s against 8.4-9.1 for
// the 128x64 kernel, so it is off by default.
bool g_wide_gemm = [] {
  const char* env = std::getenv("OWL_WIDE_GEMM");
  return env && *env == '1';
}();
bool use_wide(std::int64_t M, std::int64_t N, std::int64_t batch) {
  return g_wide_gemm && batch * ((M + 127) / 128) * ((N + 127) / 128) >= 72;
}

struct WidePush {
  int M;
  int N;
  int K;
  int trans_a;
  int trans_b;
  float alpha;
  int stride_a;
  int stride_b;
  int stride_c;
  int has_bias;
  int R;
  float lscale;
  int ls_n;
  int ls_r;
};

Tensor matmul_f16_kernel(const Tensor& a16, const Tensor& b16, std::int64_t M, std::int64_t N,
                         std::int64_t K, bool trans_a, bool trans_b, float alpha,
                         const std::string& kind, bool requires_grad = false,
                         std::int64_t batch = 1) {
  if (kind != "fp16" && use_wide(M, N, batch)) {
    std::vector<std::int64_t> shape = {M, N};
    if (batch > 1) shape.insert(shape.begin(), batch);
    Tensor out = make_tensor(a16.context_ptr(), shape, DType::Float32, requires_grad);
    WidePush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                trans_a ? 1 : 0, trans_b ? 1 : 0, alpha,
                static_cast<int>(M * K), static_cast<int>(K * N), static_cast<int>(M * N),
                0, 0, 0.0f, 0, 0};
    const Buffer* ob = out.buffer().get();
    out.context().dispatch("matmul_f16p_wide",
                           {a16.buffer().get(), b16.buffer().get(), ob, ob, ob, ob}, &pc,
                           sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 128u),
                           ceildiv(static_cast<std::uint32_t>(M), 128u),
                           static_cast<std::uint32_t>(batch));
    return out;
  }
  if (batch > 1 && kind == "fp16") fail("batched fp16 matmul needs a packed kernel");
  std::vector<std::int64_t> shape = {M, N};
  if (batch > 1) shape.insert(shape.begin(), batch);
  MatmulF16Push pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                   trans_a ? 1 : 0, trans_b ? 1 : 0, alpha,
                   static_cast<int>(M * K), static_cast<int>(K * N), static_cast<int>(M * N)};
  // fp16p128 is the 128x64 packed kernel (k-paired f16vec2 FMAs). "fp16p"
  // uses it once the output (all batches) has enough tiles to fill the GPU.
  const bool big = kind == "fp16p128" ||
                   (kind == "fp16p" && batch * ((M + 127) / 128) * ((N + 63) / 64) >= 24);
  const char* shader = big ? "matmul_f16p128" : (kind == "fp16p" ? "matmul_f16p" : "matmul_f16");
  const std::uint32_t tile = big ? 128u : 64u;
  const std::int64_t tiles128 = ((M + 127) / 128) * (N / 64);
  // For aligned large/medium GEMMs, use our 9.7-10.2 TFLOP/s gemm_ql0{t,n} kernel
  // with occupancy-driven Split-K before falling back to small_tiles / matmul_f16p128.
  if (kind != "fp16" && batch == 1 && !trans_a && N >= 64 && (N % 64) == 0 && (K % 32) == 0 &&
      (big || (M >= 64 && tiles128 >= 16))) {
    struct GemmQlPush {
      int M, N, K, lda, transB;
      float alpha;
      int ksplit, ldb, strideC, has_bias, R;
      float lscale;
      int ls_n, ls_r, ldx, lmode, seg1, seg2, has_res, store_gu;
      float oscale;
    } qpc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 0, trans_b ? 1 : 0,
          alpha, 0, 0, 0, 0, 0, 0.0f, 1, 1, 0, 0, 0, 0, 0, 0, 1.0f};
    std::int64_t splits = 1;
    if (!requires_grad && tiles128 > 0) {
      if (tiles128 < 72 && K >= 1024) {
        const std::int64_t target_wg = (K >= 8192 && tiles128 >= 48) ? 288 :
                                       ((K >= 4096 && tiles128 >= 48) ? 192 :
                                       (K >= 4096 ? 144 : 96));
        const std::int64_t max_sp = std::min<std::int64_t>(16, std::max<std::int64_t>(1, K / 256));
        splits = std::clamp<std::int64_t>((target_wg + tiles128 - 1) / tiles128, 1, max_sp);
      } else if (tiles128 >= 72 && tiles128 <= 256 && K >= 4096 && M <= 192) {
        splits = 2;
      }
    }
    if (splits > 1 && splits <= (K / 32)) {
      qpc.ksplit = static_cast<int>(splits);
      qpc.strideC = static_cast<int>(M * N);
      Tensor partial = make_tensor(a16.context_ptr(), {splits, M * N}, DType::Float32, false);
      const Buffer* ab = a16.buffer().get();
      const Buffer* bb = b16.buffer().get();
      const Buffer* pb = partial.buffer().get();
      partial.context().dispatch(trans_b ? "gemm_ql0t" : "gemm_ql0n",
                                 {ab, bb, pb, pb, pb, pb, pb, pb, pb}, &qpc, sizeof(qpc),
                                 static_cast<std::uint32_t>(N / 64),
                                 ceildiv(static_cast<std::uint32_t>(M), 128u),
                                 static_cast<std::uint32_t>(splits), 1u << 2);
      return reshape(sum_rows(partial), {M, N});
    }
    Tensor out = make_tensor(a16.context_ptr(), shape, DType::Float32, requires_grad);
    const Buffer* ab = a16.buffer().get();
    const Buffer* bb = b16.buffer().get();
    const Buffer* ob = out.buffer().get();
    out.context().dispatch(trans_b ? "gemm_ql0t" : "gemm_ql0n",
                           {ab, bb, ob, ob, ob, ob, ob, ob, ob}, &qpc, sizeof(qpc),
                           static_cast<std::uint32_t>(N / 64),
                           ceildiv(static_cast<std::uint32_t>(M), 128u), 1u, 1u << 2);
    return out;
  }
  // Small-M/small-N aligned shapes: use 32x64 packed kernel (with Split-K when tiles < 36)
  // instead of falling back to the slow 64x64 matmul_f16p or wasting 128-row tiles.
  const bool small_tiles = (kind == "fp16p") && !big && !(M >= 64 && tiles128 >= 16);
  const bool use32 = (kind != "fp16") && batch == 1 && !trans_a && (N % 64) == 0 && (K % 32) == 0 &&
                     ((big && M > 128 && (M % 128) != 0 && (M % 128) <= 48) || small_tiles);
  if (use32) {
    const char* sh32 = trans_b ? "matmul_f16p32t" : "matmul_f16p32n";
    const std::int64_t tiles32 = ((M + 31) / 32) * (N / 64);
    const bool do_sk = !requires_grad && ((tiles32 < 144 && K >= 8192) || (tiles32 < 36 && K >= 512));
    if (do_sk) {
      const std::int64_t target_wg = (K >= 8192) ? 288 : 72;
      const std::int64_t max_sp = (K >= 8192) ? 32 : 8;
      std::int64_t splits = std::min<std::int64_t>(max_sp, (target_wg + tiles32 - 1) / tiles32);
      const std::int64_t ks = ((K + splits - 1) / splits + 31) / 32 * 32;
      splits = (K + ks - 1) / ks;
      if (splits > 1) {
        Tensor partial = make_tensor(a16.context_ptr(), {splits, M * N}, DType::Float32, false);
        pc.ksplit = static_cast<int>(ks);
        partial.context().dispatch(sh32,
                                   {a16.buffer().get(), b16.buffer().get(), partial.buffer().get()},
                                   &pc, sizeof(pc), static_cast<std::uint32_t>(N / 64),
                                   ceildiv(static_cast<std::uint32_t>(M), 32u),
                                   static_cast<std::uint32_t>(splits));
        return reshape(sum_rows(partial), {M, N});
      }
    }
    Tensor out = make_tensor(a16.context_ptr(), shape, DType::Float32, requires_grad);
    out.context().dispatch(sh32, {a16.buffer().get(), b16.buffer().get(), out.buffer().get()}, &pc,
                           sizeof(pc), static_cast<std::uint32_t>(N / 64),
                           ceildiv(static_cast<std::uint32_t>(M), 32u), 1u);
    return out;
  }
  // Few output tiles over a long K (the LM head's backward, [~136, 1536] over
  // K = vocab): split K across workgroups and sum the partial products.
  const std::int64_t tiles = ((M + 127) / 128) * ((N + 63) / 64);
  if (big && batch == 1 && !requires_grad && tiles < 72 && K >= 8192) {
    std::int64_t splits = std::min<std::int64_t>(32, (216 + tiles - 1) / tiles);
    const std::int64_t ks = ((K + splits - 1) / splits + 31) / 32 * 32;
    splits = (K + ks - 1) / ks;
    Tensor partial = make_tensor(a16.context_ptr(), {splits, M * N}, DType::Float32, false);
    pc.ksplit = static_cast<int>(ks);
    partial.context().dispatch("matmul_f16p128",
                           {a16.buffer().get(), b16.buffer().get(), partial.buffer().get()}, &pc,
                           sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 64u),
                           ceildiv(static_cast<std::uint32_t>(M), 128u),
                           static_cast<std::uint32_t>(splits));
    return reshape(sum_rows(partial), {M, N});
  }
  Tensor out = make_tensor(a16.context_ptr(), shape, DType::Float32, requires_grad);
  // matmul_f16p128 tiles 128 rows x 64 columns.
  const std::uint32_t tile_n = big ? 64u : tile;
  out.context().dispatch(shader, {a16.buffer().get(), b16.buffer().get(), out.buffer().get()},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), tile_n),
                         ceildiv(static_cast<std::uint32_t>(M), tile),
                         static_cast<std::uint32_t>(batch));
  return out;
}

// Leaf operands (weights, frozen bases, inputs) keep their fp16 copy between
// calls; it is rebuilt only after an in-place write bumps the buffer version.
bool g_fp16_cache = [] {
  const char* env = std::getenv("OWL_FP16_CACHE");
  return !(env && *env == '0');
}();
std::uint64_t g_fp16_cache_hits = 0;
std::uint64_t g_fp16_cache_misses = 0;

Tensor fp16_operand(const Tensor& x, float scale) {
  if (x.dtype() == DType::Float16) {
    if (scale != 1.0f) fail("cannot loss-scale a float16 operand");
    return x;
  }
  // Any tensor (not only leaves): one activation feeding q/k/v or gate/up is
  // cast once instead of once per projection.
  if (scale != 1.0f || !g_fp16_cache) return cast_to_f16_scaled(x, scale);
  const std::uint64_t version = x.buffer()->version();
  Tensor cached = x.fp16_cache();
  if (cached.valid() && x.fp16_cache_version() == version && cached.shape() == x.shape()) {
    ++g_fp16_cache_hits;
    return cached;
  }
  ++g_fp16_cache_misses;
  Tensor copy = cast_to_f16_scaled(x, 1.0f);
  x.set_fp16_cache(copy, version);
  return copy;
}

// Rows a multiple of 2 KiB apart hit the same memory channels / cache sets and cost a GEMM up to
// 3.6x on the RX 5700. padded_ld() gives the row stride to use instead (K when it is fine).
std::int64_t padded_ld(std::int64_t K, std::int64_t elem_bytes) {
  return (K * elem_bytes) % 2048 == 0 ? K + 32 : K;
}

// x [rows, cols] copied to row stride ld; to_f16 casts (and scales) an fp32 x.
Tensor repad(const Tensor& x, std::int64_t ld, bool to_f16, float scale = 1.0f) {
  const std::int64_t rows = x.shape()[0], cols = x.shape()[1];
  const bool x16 = x.dtype() == DType::Float16;
  struct Push {
    int rows, cols, ld, mode;
    float scale;
  } pc{static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(ld),
       x16 ? 2 : (to_f16 ? 1 : 0), scale};
  Tensor out = make_tensor(x.context_ptr(), {rows, ld},
                           (x16 || to_f16) ? DType::Float16 : DType::Float32, false);
  out.context().dispatch("repad", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         ceildiv(static_cast<std::uint32_t>(cols / (x16 ? 8 : 4)), 256u),
                         static_cast<std::uint32_t>(rows), 1u, 1u << 1);
  return out;
}

// fp16 copy of x with row stride ld, cached on x like fp16_operand().
Tensor fp16_operand_ld(const Tensor& x, std::int64_t ld) {
  if (ld == x.shape()[1]) return fp16_operand(x, 1.0f);
  if (x.dtype() == DType::Float16) return repad(x, ld, true);
  const std::uint64_t version = x.buffer()->version();
  Tensor cached = x.fp16_cache();
  if (g_fp16_cache && cached.valid() && x.fp16_cache_version() == version &&
      cached.shape()[1] == ld) {
    ++g_fp16_cache_hits;
    return cached;
  }
  Tensor copy = repad(x, ld, true);
  if (g_fp16_cache) {
    ++g_fp16_cache_misses;
    x.set_fp16_cache(copy, version);
  }
  return copy;
}

// A [M, lda] @ B^T [N, ldb] for M <= 1024 rows (prefill), fp16 in, fp32 out. Picks between the
// 128-row gemm_ql0t tile and the 32-row matmul_f16p32t tile by padded row count, then splits K
// until the workgroups cover the 36 CUs. Needs N % 64 == 0 and K % 32 == 0.
Tensor gemm_rows(const Tensor& a16, const Tensor& b16, std::int64_t M, std::int64_t N,
                 std::int64_t K, std::int64_t lda, std::int64_t ldb) {
  const std::int64_t r32 = (M + 31) / 32, r128 = (M + 127) / 128, gx = N / 64;
  // Measured cost per padded row: the 32-row kernel is ~1.75x slower on wide outputs and
  // ~1.3x on narrow ones, where the 128-row tile cannot fill the GPU.
  const bool small = static_cast<double>(r32 * 32) * (N <= 1536 ? 1.3 : 1.75) <=
                     static_cast<double>(r128 * 128);
  const std::int64_t tiles = gx * (small ? r32 : r128);
  const std::int64_t target = small ? 144 : 96;
  std::int64_t splits = std::clamp<std::int64_t>((target + tiles - 1) / tiles, 1,
                                                 std::max<std::int64_t>(1, std::min<std::int64_t>(16, K / 256)));
  std::int64_t ks = 0;
  if (small && splits > 1) {
    ks = ((K + splits - 1) / splits + 31) / 32 * 32;
    splits = (K + ks - 1) / ks;
  }
  Tensor out = splits > 1
                   ? make_tensor(a16.context_ptr(), {splits, M * N}, DType::Float32, false)
                   : make_tensor(a16.context_ptr(), {M, N}, DType::Float32, false);
  const Buffer* ab = a16.buffer().get();
  const Buffer* bb = b16.buffer().get();
  const Buffer* ob = out.buffer().get();
  if (small) {
    MatmulF16Push pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 0, 1, 1.0f,
                     0, 0, static_cast<int>(M * N), splits > 1 ? static_cast<int>(ks) : 0,
                     static_cast<int>(lda), static_cast<int>(ldb)};
    out.context().dispatch("matmul_f16p32t", {ab, bb, ob}, &pc, sizeof(pc),
                           static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(r32),
                           static_cast<std::uint32_t>(splits), 1u << 2);
  } else {
    struct {
      int M, N, K, lda, transB;
      float alpha;
      int ksplit, ldb, strideC, has_bias, R;
      float lscale;
      int ls_n, ls_r, ldx, lmode, seg1, seg2, has_res, store_gu;
      float oscale;
    } pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), static_cast<int>(lda), 1,
         1.0f, splits > 1 ? static_cast<int>(splits) : 0, static_cast<int>(ldb),
         static_cast<int>(M * N), 0, 0, 0.0f, 1, 1, 0, 0, 0, 0, 0, 0, 1.0f};
    out.context().dispatch("gemm_ql0t", {ab, bb, ob, ob, ob, ob, ob, ob, ob}, &pc, sizeof(pc),
                           static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(r128),
                           static_cast<std::uint32_t>(splits), 1u << 2);
  }
  return splits > 1 ? reshape(sum_rows(out), {M, N}) : out;
}

bool use_fp16_matmul(std::int64_t M, std::int64_t N, std::int64_t K) {
  if (g_matmul_precision == "fp32") return false;
  if (M < 256 || N < 256 || K < 64 || M * N < 100000) return false;
  // Non-packed fp16 is slower than fp32 reg128 once that fills the GPU.
  if (g_matmul_precision == "fp16" && g_matmul_variant == "auto" && reg128_fits(M, N)) {
    return false;
  }
  return true;
}

struct SkinnyPush {
  int M;
  int N;
  int K;
  int trans_b;
  float alpha;
  int chunk;
};
struct SmallKPush {
  int M;
  int N;
  int K;
  int trans_b;
  float alpha;
  int accumulate;
};

// out[M,N] = alpha * a[M,K] * op(b), N <= 32 (one workgroup per row).
void skinny_into(const Tensor& out, const Tensor& a, const Tensor& b, std::int64_t M,
                 std::int64_t N, std::int64_t K, bool trans_b, float alpha) {
  if (N <= 16 && !std::getenv("OWL_OLD_SKINNY")) {
    // Shared-memory tiled kernel: 64 rows per workgroup, split K to reach
    // ~4 workgroups per CU (36 CUs).
    const std::int64_t row_groups = (M + 63) / 64;
    std::int64_t chunks = 1;
    while (chunks < 64 && row_groups * chunks < 144 && K / (chunks * 2) >= 128) chunks *= 2;
    const int chunk = static_cast<int>(((K + chunks - 1) / chunks + 31) / 32 * 32);
    chunks = (K + chunk - 1) / chunk;
    SkinnyPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                  trans_b ? 1 : 0, alpha, chunk};
    if (chunks == 1) {
      out.context().dispatch("matmul_skinny16",
                             {a.buffer().get(), b.buffer().get(), out.buffer().get()}, &pc,
                             sizeof(pc), static_cast<std::uint32_t>(row_groups), 1);
      return;
    }
    Tensor partial = make_tensor(a.context_ptr(), {chunks, M * N}, DType::Float32, false);
    out.context().dispatch("matmul_skinny16",
                           {a.buffer().get(), b.buffer().get(), partial.buffer().get()}, &pc,
                           sizeof(pc), static_cast<std::uint32_t>(row_groups),
                           static_cast<std::uint32_t>(chunks));
    SumRowsPush sp{static_cast<int>(chunks), static_cast<int>(M * N), static_cast<int>(chunks)};
    out.context().dispatch("sum_rows", {partial.buffer().get(), out.buffer().get()}, &sp,
                           sizeof(sp), ceildiv(static_cast<std::uint32_t>(M * N), 32u), 1);
    return;
  }
  // Split K so there are enough workgroups (8 rows each) to fill 36 CUs.
  const std::int64_t row_groups = (M + 7) / 8;
  std::int64_t chunks = 1;
  while (chunks < 64 && row_groups * chunks < 144 && K / (chunks * 2) >= 256) chunks *= 2;
  const int chunk = static_cast<int>((K + chunks - 1) / chunks);
  SkinnyPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), trans_b ? 1 : 0,
                alpha, chunk};
  if (chunks == 1) {
    out.context().dispatch("matmul_skinny", {a.buffer().get(), b.buffer().get(), out.buffer().get()},
                           &pc, sizeof(pc), static_cast<std::uint32_t>(row_groups), 1);
    return;
  }
  Tensor partial = make_tensor(a.context_ptr(), {chunks, M * N}, DType::Float32, false);
  out.context().dispatch("matmul_skinny",
                         {a.buffer().get(), b.buffer().get(), partial.buffer().get()}, &pc,
                         sizeof(pc), static_cast<std::uint32_t>(row_groups),
                         static_cast<std::uint32_t>(chunks));
  SumRowsPush sp{static_cast<int>(chunks), static_cast<int>(M * N), static_cast<int>(chunks)};
  out.context().dispatch("sum_rows", {partial.buffer().get(), out.buffer().get()}, &sp,
                         sizeof(sp), ceildiv(static_cast<std::uint32_t>(M * N), 32u), 1);
}

// out[M,N] = (y ? y : 0) + alpha * a[M,K] * op(b), small K.
void smallk_into(const Tensor& out, const Tensor& a, const Tensor& b, const Tensor* y,
                 std::int64_t M, std::int64_t N, std::int64_t K, bool trans_b, float alpha) {
  SmallKPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), trans_b ? 1 : 0,
                alpha, y ? 1 : 0};
  const Buffer* yb = y ? y->buffer().get() : out.buffer().get();
  out.context().dispatch("matmul_smallk",
                         {a.buffer().get(), b.buffer().get(), yb, out.buffer().get()}, &pc,
                         sizeof(pc), (static_cast<std::uint32_t>(N) + 63u) / 64u,
                         (static_cast<std::uint32_t>(M) + 63u) / 64u);
}

struct LoraGradPush {
  int M;
  int N;
  int ldy;
  int y_half;
  int R;
  int ldz;
  float alpha;
  int chunk;
  int s_n;
  int s_r;
  int pair;
  int seg1;
  int seg2;
};

struct LoraGwPush {
  int M;
  int N;
  int ldy;
  int ldz;
  int R;
  float alpha;
  int chunk;
  int s_n;
  int s_r;
  int seg1;
  int seg2;
  int cstride;
  int accumulate;
};

struct SumChunksPush {
  int rows;
  int cols;
  int accumulate;
};

// LoRA weight gradient reduced over the M token rows (see lora_grad.comp):
//   out[n * s_n + r * s_r] = alpha * sum_m Y[m, n] * Z[m, zoff(n) + r]
// Y [M, ldy] (fp32 or fp16, columns [0, N)), Z [M, ldz] fp32. pair: column
// groups by parity (interleaved gate/up); otherwise groups split at seg1 and
// seg2 (default: one group). Returns a fresh tensor of the given shape.
Tensor lora_grad(const Tensor& y, const Tensor& z, std::int64_t M, std::int64_t N,
                 std::int64_t ldy, int R, int ldz, float alpha, int s_n, int s_r,
                 const std::vector<std::int64_t>& shape, int pair = 0, std::int64_t seg1 = -1,
                 std::int64_t seg2 = -1, const Tensor* into = nullptr) {
  if (N % 2 != 0 || ldy % 2 != 0) fail("lora_grad needs an even column count");
  if (R > 48 || ldz > 48) fail("lora_grad supports at most 48 ranks");
  if (seg1 < 0) seg1 = N;
  if (seg2 < 0) seg2 = N;
  const bool half = y.dtype() == DType::Float16;
  // lora_gw (8 columns per lane, waves split the rows): the usual shapes.
  const bool gw_ok = N % 8 == 0 && ldy % (half ? 8 : 4) == 0 && R % 16 == 0 && ldz % 4 == 0 &&
                     ldz <= 48 && seg1 % 8 == 0 && seg2 % 8 == 0 && (pair == 0 || R == 16);
  if (gw_ok) {
    const std::int64_t groups = (N + 255) / 256;
    const std::int64_t rblocks = R / 16;
    // One workgroup (8 waves) per CU at this register count: split the rows
    // only as far as needed to cover the 36 CUs.
    std::int64_t chunks = std::max<std::int64_t>(1, 36 / (groups * rblocks));
    chunks = std::min<std::int64_t>(chunks, std::max<std::int64_t>(1, M / 64));
    const std::int64_t chunk = (M + chunks - 1) / chunks;
    chunks = (M + chunk - 1) / chunk;
    const char* shader = pair != 0 ? (half ? "lora_gwph" : "lora_gwpf") : (half ? "lora_gwh" : "lora_gwf");
    LoraGwPush gp{static_cast<int>(M), static_cast<int>(N), static_cast<int>(ldy), ldz, R, alpha,
                  static_cast<int>(chunk), s_n, s_r, static_cast<int>(seg1),
                  static_cast<int>(seg2), 0, 0};
    Context& ctx = y.context();
    if (chunks == 1) {
      Tensor out = into ? *into : make_tensor(y.context_ptr(), shape, DType::Float32, false);
      if (into) into->buffer()->bump_version();
      gp.accumulate = into ? 1 : 0;
      ctx.dispatch(shader, {y.buffer().get(), z.buffer().get(), out.buffer().get()}, &gp,
                   sizeof(gp), static_cast<std::uint32_t>(groups), 1,
                   static_cast<std::uint32_t>(rblocks));
      return out;
    }
    Tensor partial = make_tensor(y.context_ptr(), {chunks, N * R}, DType::Float32, false);
    gp.cstride = static_cast<int>(N * R);
    ctx.dispatch(shader, {y.buffer().get(), z.buffer().get(), partial.buffer().get()}, &gp,
                 sizeof(gp), static_cast<std::uint32_t>(groups),
                 static_cast<std::uint32_t>(chunks), static_cast<std::uint32_t>(rblocks));
    if (into) {
      into->buffer()->bump_version();
      detail::sum_rows_into(partial, *into, true);
      return *into;
    }
    Tensor out = make_tensor(y.context_ptr(), shape, DType::Float32, false);
    detail::sum_rows_into(partial, out, false);
    return out;
  }
  const std::int64_t xg = (N + 511) / 512;
  // Enough rows per workgroup that the partial sums (R per column) stay
  // small next to the Y rows read; enough workgroups to fill 36 CUs.
  std::int64_t chunks = std::max<std::int64_t>(1, 288 / xg);
  std::int64_t chunk = std::max<std::int64_t>(64, (M + chunks - 1) / chunks);
  chunk = (chunk + 3) / 4 * 4;
  chunks = (M + chunk - 1) / chunk;
  LoraGradPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(ldy), half ? 1 : 0,
                  R, ldz, alpha, static_cast<int>(chunk), s_n, s_r, pair,
                  static_cast<int>(seg1), static_cast<int>(seg2)};
  const char* shader = R <= 16 ? "lora_grad16" : "lora_grad48";
  if (into) {
    // Accumulate into an existing gradient: partials, then sum into place.
    Tensor partial = make_tensor(y.context_ptr(), {chunks, N * R}, DType::Float32, false);
    partial.context().dispatch(shader, {y.buffer().get(), z.buffer().get(), partial.buffer().get()},
                               &pc, sizeof(pc), static_cast<std::uint32_t>(xg),
                               static_cast<std::uint32_t>(chunks));
    into->buffer()->bump_version();
    detail::sum_rows_into(partial, *into, true);
    return *into;
  }
  if (chunks == 1) {
    Tensor out = make_tensor(y.context_ptr(), shape, DType::Float32, false);
    out.context().dispatch(shader, {y.buffer().get(), z.buffer().get(), out.buffer().get()}, &pc,
                           sizeof(pc), static_cast<std::uint32_t>(xg), 1);
    return out;
  }
  Tensor partial = make_tensor(y.context_ptr(), {chunks, N * R}, DType::Float32, false);
  partial.context().dispatch(shader, {y.buffer().get(), z.buffer().get(), partial.buffer().get()},
                             &pc, sizeof(pc), static_cast<std::uint32_t>(xg),
                             static_cast<std::uint32_t>(chunks));
  return reshape(sum_rows(partial), shape);
}

Tensor matmul_raw(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b, bool track,
                  int grad_arg = 0);

Tensor matmul_raw(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b, bool track,
                  int grad_arg) {
  // Float16 operands are frozen weights (no gradient); they force the packed
  // fp16 kernel whatever the precision setting.
  const bool a16_in = a.dtype() == DType::Float16;
  const bool b16_in = b.dtype() == DType::Float16;
  if (!a16_in) expect_float(a, "matmul");
  if (!b16_in) expect_float(b, "matmul");
  if ((a16_in && a.requires_grad()) || (b16_in && b.requires_grad())) {
    fail("float16 matmul operands cannot require grad");
  }
  expect_2d(a, "matmul");
  expect_2d(b, "matmul");
  const std::int64_t M = trans_a ? a.shape()[1] : a.shape()[0];
  const std::int64_t K = trans_a ? a.shape()[0] : a.shape()[1];
  const std::int64_t K2 = trans_b ? b.shape()[1] : b.shape()[0];
  const std::int64_t N = trans_b ? b.shape()[0] : b.shape()[1];
  if (K != K2) fail("matmul inner dimensions do not match");
  const bool rg = track && (a.requires_grad() || b.requires_grad());
  Tensor out;
  if (a16_in || b16_in || use_fp16_matmul(M, N, K)) {
    // Mixed precision: fp32 tensors in and out, fp16 operands in the kernel.
    // In backward calls grad_arg (1 = a, 2 = b) marks the incoming gradient;
    // it is loss-scaled before the cast and unscaled by alpha in the epilogue.
    const float sa = grad_arg == 1 ? g_fp16_grad_scale : 1.0f;
    const float sb = grad_arg == 2 ? g_fp16_grad_scale : 1.0f;
    // Short batches over a wide power-of-two weight (prefill): break up the row stride.
    const std::int64_t ld = padded_ld(K, 2);
    if (ld != K && !rg && grad_arg == 0 && !trans_a && trans_b && M >= 2 && M <= 128 &&
        N % 64 == 0 && (N > 1024 || K > 1024)) {
      return gemm_rows(fp16_operand_ld(a, ld), fp16_operand_ld(b, ld), M, N, K, ld, ld);
    }
    Tensor a16 = fp16_operand(a, sa);
    Tensor b16 = fp16_operand(b, sb);
    const std::string kind = g_matmul_precision.rfind("fp16p", 0) == 0 ? g_matmul_precision
                                                                        : std::string("fp16p");
    out = matmul_f16_kernel(a16, b16, M, N, K, trans_a, trans_b, 1.0f / (sa * sb), kind, rg);
  } else if (g_matmul_variant == "auto" && !trans_a && N <= 32 && K >= 128 && M >= 32) {
    // Narrow output, long K (LoRA x A^T, rank columns): row-per-workgroup kernel.
    out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, rg);
    skinny_into(out, a, b, M, N, K, trans_b, 1.0f);
  } else if (g_matmul_variant == "auto" && !trans_a && K <= 32 && M * N >= 4096) {
    // Tiny K (LoRA (x A^T) B^T, K = rank): memory-bound, one thread per output.
    out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, rg);
    smallk_into(out, a, b, nullptr, M, N, K, trans_b, 1.0f);
  } else if (const int splits = split_k_factor(M, N, K, trans_a, trans_b, rg); splits > 1) {
    // Weight gradients of narrow layers (op(A) = X^T, e.g. 768x64 with K =
    // 4096 tokens) have too few output tiles to fill 36 CUs. Split K across a
    // batched reg64 dispatch (both operands are [K, *] row-major, so a K chunk
    // is a plain offset), then sum the partial products.
    const std::int64_t kc = K / splits;
    Tensor partial = make_tensor(a.context_ptr(), {splits, M * N}, DType::Float32, false);
    MatmulPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(kc), 1, 0,
                  static_cast<int>(kc * M), static_cast<int>(kc * N), static_cast<int>(M * N)};
    partial.context().dispatch("matmul_reg64",
                               {a.buffer().get(), b.buffer().get(), partial.buffer().get()}, &pc,
                               sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 64u),
                               ceildiv(static_cast<std::uint32_t>(M), 64u),
                               static_cast<std::uint32_t>(splits));
    out = reshape(sum_rows(partial), {M, N});
  } else {
    out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, rg);
    MatmulPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                  trans_a ? 1 : 0, trans_b ? 1 : 0};
    const MatmulKernel kernel = matmul_kernel(M, N);
    Tensor pa = a, pb = b;
    const std::int64_t ld = padded_ld(K, 4);
    if (ld != K && (kernel.tile == 64u || kernel.tile == 128u)) {
      if (!trans_a) {
        pa = repad(a, ld, false);
        pc.lda = static_cast<int>(ld);
      }
      if (trans_b) {
        pb = repad(b, ld, false);
        pc.ldb = static_cast<int>(ld);
      }
    }
    out.context().dispatch(kernel.shader,
                           {pa.buffer().get(), pb.buffer().get(), out.buffer().get()}, &pc,
                           sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), kernel.tile),
                           ceildiv(static_cast<std::uint32_t>(M), kernel.tile));
  }
  if (rg) {
    out.add_parent(a);
    out.add_parent(b);
    Node* out_node = out.node_ptr().get();
    Tensor A = a;
    Tensor B = b;
    out.set_backward([A, B, trans_a, trans_b, out_node, prec = g_matmul_precision]() {
      PrecisionScope scope(prec);
      Tensor dc(grad_of(out_node));
      if (!dc.valid()) return;
      // C = op(A) @ op(B); d op(A) = dC @ op(B)^T, d op(B) = op(A)^T @ dC,
      // then map each result back into the stored (possibly transposed) layout.
      if (A.requires_grad()) {
        Tensor da = trans_a ? matmul_raw(B, dc, trans_b, true, false, 2)
                            : matmul_raw(dc, B, false, !trans_b, false, 1);
        accumulate_grad(A, da);
      }
      if (B.requires_grad()) {
        Tensor db = trans_b ? matmul_raw(dc, A, true, trans_a, false, 1)
                            : matmul_raw(A, dc, !trans_a, false, false, 2);
        accumulate_grad(B, db);
      }
    });
  }
  return out;
}

Tensor bias_add_raw(const Tensor& x, const Tensor& bias, bool track) {
  expect_float(x, "bias_add");
  expect_float(bias, "bias_add");
  expect_2d(x, "bias_add");
  if (bias.shape().size() != 1 || bias.shape()[0] != x.shape()[1]) {
    fail("bias_add bias shape mismatch");
  }
  const bool rg = track && (x.requires_grad() || bias.requires_grad());
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  BiasPush pc{static_cast<int>(x.shape()[0]), static_cast<int>(x.shape()[1])};
  out.context().dispatch("bias_add", {x.buffer().get(), bias.buffer().get(), out.buffer().get()},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
  if (rg) {
    out.add_parent(x);
    out.add_parent(bias);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    Tensor B = bias;
    out.set_backward([X, B, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor db = sum_rows(dy);
      accumulate_grad(X, dy);
      accumulate_grad(B, db);
    });
  }
  return out;
}

Tensor relu_raw(const Tensor& x, bool track) {
  expect_float(x, "relu");
  const bool rg = track && x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  NPush pc{static_cast<int>(x.numel())};
  out.context().dispatch("relu", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor dx = relu_backward(dy, X);
      accumulate_grad(X, dx);
    });
  }
  return out;
}

Tensor bias_relu_raw(const Tensor& x, const Tensor& bias, bool track) {
  expect_float(x, "bias_relu");
  expect_float(bias, "bias_relu");
  expect_2d(x, "bias_relu");
  if (bias.shape().size() != 1 || bias.shape()[0] != x.shape()[1]) {
    fail("bias_relu bias shape mismatch");
  }
  const bool rg = track && (x.requires_grad() || bias.requires_grad());
  Tensor pre = make_tensor(x.context_ptr(), x.shape(), DType::Float32, false);
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  BiasPush pc{static_cast<int>(x.shape()[0]), static_cast<int>(x.shape()[1])};
  out.context().dispatch("bias_relu",
                         {x.buffer().get(), bias.buffer().get(), pre.buffer().get(),
                          out.buffer().get()},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
  if (rg) {
    out.add_parent(x);
    out.add_parent(bias);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    Tensor B = bias;
    Tensor Z = pre;
    out.set_backward([X, B, Z, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor dx = relu_backward(dy, Z);
      Tensor db = sum_rows(dx);
      accumulate_grad(X, dx);
      accumulate_grad(B, db);
    });
  }
  return out;
}

Tensor gelu_backward_raw(const Tensor& dy, const Tensor& x) {
  expect_float(dy, "gelu_backward");
  expect_float(x, "gelu_backward");
  expect_contiguous_shape(dy, x.shape(), "gelu_backward");
  Tensor dx = make_tensor(dy.context_ptr(), dy.shape(), DType::Float32, false);
  NPush pc{static_cast<int>(dy.numel())};
  dx.context().dispatch("gelu_backward", {dy.buffer().get(), x.buffer().get(), dx.buffer().get()},
                        &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(dy.numel()), 256u));
  return dx;
}

Tensor softmax_backward_raw(const Tensor& dy, const Tensor& y, float scale = 1.0f) {
  expect_float(dy, "softmax_backward");
  expect_float(y, "softmax_backward");
  expect_contiguous_shape(dy, y.shape(), "softmax_backward");
  if (dy.shape().size() < 2) fail("softmax_backward requires rank >= 2");
  const std::int64_t cols = dy.shape().back();
  const std::int64_t rows = static_cast<std::int64_t>(dy.numel() / static_cast<std::size_t>(cols));
  Tensor dx = make_tensor(dy.context_ptr(), dy.shape(), DType::Float32, false);
  SoftmaxPush pc{static_cast<int>(rows), static_cast<int>(cols), 0, 0, scale};
  dx.context().dispatch("softmax_backward",
                        {dy.buffer().get(), y.buffer().get(), dx.buffer().get()}, &pc,
                        sizeof(pc), static_cast<std::uint32_t>(rows));
  return dx;
}

Tensor gelu_raw(const Tensor& x, bool track) {
  expect_float(x, "gelu");
  const bool rg = track && x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  NPush pc{static_cast<int>(x.numel())};
  out.context().dispatch("gelu", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor dx = gelu_backward_raw(dy, X);
      accumulate_grad(X, dx);
    });
  }
  return out;
}

Tensor softmax_raw(const Tensor& x, bool causal, int seq, float scale, bool track) {
  expect_float(x, "softmax");
  if (x.shape().size() < 2) fail("softmax requires rank >= 2");
  const bool rg = track && x.requires_grad();
  const int cols = static_cast<int>(x.shape().back());
  const int rows = static_cast<int>(x.numel() / static_cast<std::size_t>(cols));
  if (seq <= 0) seq = cols;
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  SoftmaxPush pc{rows, cols, seq, causal ? 1 : 0, scale};
  out.context().dispatch("softmax", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         static_cast<std::uint32_t>(rows));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    Tensor Y = out.detached();  // not `out`: that would be a reference cycle
    out.set_backward([X, Y, scale, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor dx = softmax_backward_raw(dy, Y, scale);
      accumulate_grad(X, dx);
    });
  }
  return out;
}

Tensor mul_raw(const Tensor& a, const Tensor& b, bool track) {
  expect_float(a, "mul");
  expect_float(b, "mul");
  expect_contiguous_shape(a, b.shape(), "mul");
  const bool rg = track && (a.requires_grad() || b.requires_grad());
  Tensor out = make_tensor(a.context_ptr(), a.shape(), DType::Float32, rg);
  NPush pc{static_cast<int>(a.numel())};
  out.context().dispatch("mul", {a.buffer().get(), b.buffer().get(), out.buffer().get()}, &pc,
                         sizeof(pc), ceildiv(static_cast<std::uint32_t>(a.numel()), 256u));
  if (rg) {
    out.add_parent(a);
    out.add_parent(b);
    Node* out_node = out.node_ptr().get();
    Tensor A = a;
    Tensor B = b;
    out.set_backward([A, B, out_node]() {
      Tensor dc(grad_of(out_node));
      if (!dc.valid()) return;
      if (A.requires_grad()) accumulate_grad(A, mul_raw(dc, B, false));
      if (B.requires_grad()) accumulate_grad(B, mul_raw(dc, A, false));
    });
  }
  return out;
}

Tensor scale_raw(const Tensor& x, float factor, bool track) {
  expect_float(x, "scale");
  const bool rg = track && x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  MulScalarPush pc{static_cast<int>(x.numel()), factor};
  out.context().dispatch("mul_scalar", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, factor, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      accumulate_grad(X, scale_raw(dy, factor, false));
    });
  }
  return out;
}

Tensor layernorm_backward_raw(const Tensor& dy, const Tensor& xhat, const Tensor& rstd,
                              const Tensor& gamma) {
  expect_float(dy, "layernorm_backward");
  expect_float(xhat, "layernorm_backward");
  expect_float(gamma, "layernorm_backward");
  expect_2d(dy, "layernorm_backward");
  expect_contiguous_shape(dy, xhat.shape(), "layernorm_backward");
  Tensor dx = make_tensor(dy.context_ptr(), dy.shape(), DType::Float32, false);
  LayernormPush pc{static_cast<int>(dy.shape()[0]), static_cast<int>(dy.shape()[1]), 0.0f};
  dx.context().dispatch("layernorm_backward",
                        {dy.buffer().get(), xhat.buffer().get(), rstd.buffer().get(),
                         gamma.buffer().get(), dx.buffer().get()},
                        &pc, sizeof(pc), static_cast<std::uint32_t>(dy.shape()[0]));
  return dx;
}

Tensor layernorm_raw(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps,
                     bool track) {
  expect_float(x, "layer_norm");
  expect_float(gamma, "layer_norm");
  expect_float(beta, "layer_norm");
  expect_2d(x, "layer_norm");
  if (gamma.shape().size() != 1 || gamma.shape()[0] != x.shape()[1]) {
    fail("layer_norm gamma shape mismatch");
  }
  if (beta.shape().size() != 1 || beta.shape()[0] != x.shape()[1]) {
    fail("layer_norm beta shape mismatch");
  }
  const bool rg = track && (x.requires_grad() || gamma.requires_grad() || beta.requires_grad());
  const int rows = static_cast<int>(x.shape()[0]);
  const int cols = static_cast<int>(x.shape()[1]);
  Tensor y = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  Tensor xhat = make_tensor(x.context_ptr(), x.shape(), DType::Float32, false);
  Tensor rstd = make_tensor(x.context_ptr(), {x.shape()[0]}, DType::Float32, false);
  LayernormPush pc{rows, cols, eps};
  y.context().dispatch("layernorm",
                       {x.buffer().get(), gamma.buffer().get(), beta.buffer().get(),
                        y.buffer().get(), xhat.buffer().get(), rstd.buffer().get()},
                       &pc, sizeof(pc), static_cast<std::uint32_t>(rows));
  if (rg) {
    y.add_parent(x);
    y.add_parent(gamma);
    y.add_parent(beta);
    Node* out_node = y.node_ptr().get();
    Tensor X = x;
    Tensor G = gamma;
    Tensor B = beta;
    Tensor XH = xhat;
    Tensor R = rstd;
    y.set_backward([X, G, B, XH, R, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      if (X.requires_grad()) {
        accumulate_grad(X, layernorm_backward_raw(dy, XH, R, G));
      }
      if (G.requires_grad()) {
        accumulate_grad(G, sum_rows(mul_raw(dy, XH, false)));
      }
      if (B.requires_grad()) {
        accumulate_grad(B, sum_rows(dy));
      }
    });
  }
  return y;
}

// Batched kernel choice. Tiles are counted over the whole batch, since every
// batch element is its own set of workgroups.
std::string g_bmm_kernel_override;  // tests: "bmm", "reg64", "reg128"

Tensor bmm_raw(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b, bool track,
               int grad_arg = 0) {
  expect_float(a, "bmm");
  expect_float(b, "bmm");
  if (a.shape().size() != 3 || b.shape().size() != 3) fail("bmm requires 3D tensors");
  const std::int64_t batch = a.shape()[0];
  if (b.shape()[0] != batch) fail("bmm batch dimensions do not match");
  const std::int64_t M = trans_a ? a.shape()[2] : a.shape()[1];
  const std::int64_t K = trans_a ? a.shape()[1] : a.shape()[2];
  const std::int64_t N = trans_b ? b.shape()[1] : b.shape()[2];
  const std::int64_t K2 = trans_b ? b.shape()[2] : b.shape()[1];
  if (K != K2) fail("bmm inner dimensions do not match");
  const bool rg = track && (a.requires_grad() || b.requires_grad());
  if (rg && trans_a) fail("autograd bmm with trans_a is not supported");
  const bool packed = g_matmul_precision == "fp16p" || g_matmul_precision == "fp16p128";
  Tensor out;
  // Packed fp16 only once the 128x64 packed kernel has enough workgroups;
  // below that the casts cost more than they save (measured 8x256x256x64).
  const std::int64_t tiles_f16 = batch * ((M + 127) / 128) * ((N + 63) / 64);
  if (packed && g_bmm_kernel_override.empty() && K >= 32 && tiles_f16 >= 24) {
    // Mixed precision, same loss scaling as matmul (grad_arg marks dC).
    const float sa = grad_arg == 1 ? g_fp16_grad_scale : 1.0f;
    const float sb = grad_arg == 2 ? g_fp16_grad_scale : 1.0f;
    Tensor a16 = fp16_operand(a, sa);
    Tensor b16 = fp16_operand(b, sb);
    out = matmul_f16_kernel(a16, b16, M, N, K, trans_a, trans_b, 1.0f / (sa * sb),
                            g_matmul_precision, rg, batch);
  } else {
    out = make_tensor(a.context_ptr(), {batch, M, N}, DType::Float32, rg);
    std::string kernel = g_bmm_kernel_override;
    if (kernel.empty()) {
      // reg128 only when both output dims fill its tile: attention's P*V has
      // N = head_dim = 64, where reg128 wastes half a tile and loses to reg64.
      // Small batches stay on the 16x16 kernel (more, smaller workgroups).
      const std::int64_t tiles128 = batch * ((M + 127) / 128) * ((N + 127) / 128);
      const std::int64_t tiles64 = batch * ((M + 63) / 64) * ((N + 63) / 64);
      if (M >= 128 && N >= 128 && tiles128 >= 24) kernel = "reg128";
      else if (tiles64 >= 64) kernel = "reg64";
      else kernel = "bmm";
    }
    if (kernel == "bmm") {
      BmmPush pc{static_cast<int>(batch), static_cast<int>(M), static_cast<int>(N),
                 static_cast<int>(K), trans_a ? 1 : 0, trans_b ? 1 : 0};
      out.context().dispatch("bmm", {a.buffer().get(), b.buffer().get(), out.buffer().get()},
                             &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 16u),
                             ceildiv(static_cast<std::uint32_t>(M), 16u),
                             static_cast<std::uint32_t>(batch));
    } else {
      const std::uint32_t tile = kernel == "reg128" ? 128u : 64u;
      MatmulPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    trans_a ? 1 : 0, trans_b ? 1 : 0, static_cast<int>(M * K),
                    static_cast<int>(K * N), static_cast<int>(M * N)};
      out.context().dispatch(kernel == "reg128" ? "matmul_reg128" : "matmul_reg64",
                             {a.buffer().get(), b.buffer().get(), out.buffer().get()}, &pc,
                             sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), tile),
                             ceildiv(static_cast<std::uint32_t>(M), tile),
                             static_cast<std::uint32_t>(batch));
    }
  }
  if (rg) {
    out.add_parent(a);
    out.add_parent(b);
    Node* out_node = out.node_ptr().get();
    Tensor A = a;
    Tensor B = b;
    out.set_backward([A, B, trans_b, out_node, prec = g_matmul_precision]() {
      PrecisionScope scope(prec);
      Tensor dc(grad_of(out_node));
      if (!dc.valid()) return;
      if (A.requires_grad()) {
        Tensor da = trans_b ? bmm_raw(dc, B, false, false, false, 1)
                            : bmm_raw(dc, B, false, true, false, 1);
        accumulate_grad(A, da);
      }
      if (B.requires_grad()) {
        Tensor db = trans_b ? bmm_raw(dc, A, true, false, false, 1)
                            : bmm_raw(A, dc, true, false, false, 2);
        accumulate_grad(B, db);
      }
    });
  }
  return out;
}

Tensor cross_entropy_raw(const Tensor& logits, const Tensor& labels, Tensor* dlogits_out,
                         bool track, float inv_norm = 0.0f) {
  expect_float(logits, "cross_entropy");
  if (labels.dtype() != DType::Int32) fail("cross_entropy labels must be int32");
  expect_2d(logits, "cross_entropy");
  if (labels.shape().size() != 1 || labels.shape()[0] != logits.shape()[0]) {
    fail("cross_entropy label shape mismatch");
  }
  const bool rg = track && logits.requires_grad();
  const std::int64_t batch = logits.shape()[0];
  const std::int64_t classes = logits.shape()[1];
  Tensor loss = make_tensor(logits.context_ptr(), {batch}, DType::Float32, rg);
  Tensor dlogits = make_tensor(logits.context_ptr(), logits.shape(), DType::Float32, false);
  CrossEntropyPush pc{static_cast<int>(batch), static_cast<int>(classes),
                      inv_norm > 0.0f ? inv_norm : 1.0f / static_cast<float>(batch)};
  loss.context().dispatch("softmax_ce",
                          {logits.buffer().get(), labels.buffer().get(), dlogits.buffer().get(),
                           loss.buffer().get()},
                          &pc, sizeof(pc), static_cast<std::uint32_t>(batch));
  if (dlogits_out) *dlogits_out = dlogits;
  if (rg) {
    loss.add_parent(logits);
    Node* out_node = loss.node_ptr().get();
    Tensor L = logits;
    loss.set_backward([L, dlogits, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      accumulate_grad(L, dlogits);
    });
  }
  return loss;
}

}  // namespace

Tensor matmul(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b) {
  return matmul_raw(a, b, trans_a, trans_b, true);
}

Tensor bias_add(const Tensor& x, const Tensor& bias) { return bias_add_raw(x, bias, true); }

Tensor bias_relu(const Tensor& x, const Tensor& bias) { return bias_relu_raw(x, bias, true); }

Tensor relu(const Tensor& x) { return relu_raw(x, true); }

Tensor relu_backward(const Tensor& dy, const Tensor& z) {
  expect_float(dy, "relu_backward");
  expect_float(z, "relu_backward");
  expect_contiguous_shape(dy, z.shape(), "relu_backward");
  Tensor dx = make_tensor(dy.context_ptr(), dy.shape(), DType::Float32, false);
  NPush pc{static_cast<int>(dy.numel())};
  dx.context().dispatch("relu_backward", {dy.buffer().get(), z.buffer().get(), dx.buffer().get()},
                        &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(dy.numel()), 256u));
  return dx;
}

namespace detail {
// out (+)= column sums of x [rows, cols] (out has cols elements).
void sum_rows_into(const Tensor& x, const Tensor& out, bool accumulate) {
  const int rows = static_cast<int>(x.shape()[0]);
  const int cols = static_cast<int>(x.shape()[1]);
  if (rows <= 64 && cols % 4 == 0) {
    SumChunksPush pc{rows, cols, accumulate ? 1 : 0};
    out.context().dispatch("sum_chunks", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                           ceildiv(static_cast<std::uint32_t>(cols / 4), 64u));
    return;
  }
  const std::uint32_t col_groups = ceildiv(static_cast<std::uint32_t>(cols), 32u);
  constexpr int kChunk = 256;
  const int chunks = (rows + kChunk - 1) / kChunk;
  if (chunks <= 1) {
    SumRowsPush pc{rows, cols, rows, accumulate ? 1 : 0};
    out.context().dispatch("sum_rows", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                           col_groups, 1);
    return;
  }
  Tensor partial = make_tensor(x.context_ptr(), {chunks, x.shape()[1]}, DType::Float32, false);
  SumRowsPush p1{rows, cols, kChunk, 0};
  out.context().dispatch("sum_rows", {x.buffer().get(), partial.buffer().get()}, &p1,
                         sizeof(p1), col_groups, static_cast<std::uint32_t>(chunks));
  SumRowsPush p2{chunks, cols, chunks, accumulate ? 1 : 0};
  out.context().dispatch("sum_rows", {partial.buffer().get(), out.buffer().get()}, &p2,
                         sizeof(p2), col_groups, 1);
}
}  // namespace detail

Tensor sum_rows(const Tensor& x) {
  expect_float(x, "sum_rows");
  expect_2d(x, "sum_rows");
  const int rows = static_cast<int>(x.shape()[0]);
  const int cols = static_cast<int>(x.shape()[1]);
  Tensor out = make_tensor(x.context_ptr(), {x.shape()[1]}, DType::Float32, false);
  if (rows <= 64 && cols % 4 == 0) {
    detail::sum_rows_into(x, out, false);
    return out;
  }
  const std::uint32_t col_groups = ceildiv(static_cast<std::uint32_t>(cols), 32u);
  // Split rows into chunks so there are enough workgroups to fill the GPU,
  // then reduce the per-chunk partials in a second, single-chunk pass.
  constexpr int kChunk = 256;
  const int chunks = (rows + kChunk - 1) / kChunk;
  if (chunks <= 1) {
    SumRowsPush pc{rows, cols, rows, 0};
    out.context().dispatch("sum_rows", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                           col_groups, 1);
    return out;
  }
  Tensor partial = make_tensor(x.context_ptr(), {chunks, x.shape()[1]}, DType::Float32, false);
  SumRowsPush p1{rows, cols, kChunk, 0};
  out.context().dispatch("sum_rows", {x.buffer().get(), partial.buffer().get()}, &p1,
                         sizeof(p1), col_groups, static_cast<std::uint32_t>(chunks));
  SumRowsPush p2{chunks, cols, chunks, 0};
  out.context().dispatch("sum_rows", {partial.buffer().get(), out.buffer().get()}, &p2,
                         sizeof(p2), col_groups, 1);
  return out;
}

Tensor mul(const Tensor& a, const Tensor& b) { return mul_raw(a, b, true); }

Tensor scale(const Tensor& x, float factor) { return scale_raw(x, factor, true); }

Tensor bmm(const Tensor& a, const Tensor& b, bool trans_b) {
  return bmm_raw(a, b, false, trans_b, true);
}

Tensor softmax(const Tensor& x, bool causal, int seq, float factor) {
  return softmax_raw(x, causal, seq, factor, true);
}

Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps) {
  return layernorm_raw(x, gamma, beta, eps, true);
}

Tensor gelu(const Tensor& x) { return gelu_raw(x, true); }

Tensor cast(const Tensor& x, DType dtype) {
  if (x.dtype() == dtype) return x;
  const bool supported = (x.dtype() == DType::Float32 && dtype == DType::Float16) ||
                         (x.dtype() == DType::Float16 && dtype == DType::Float32);
  if (!supported) fail("cast only supports float32 <-> float16");
  Tensor out = make_tensor(x.context_ptr(), x.shape(), dtype, false);
  CastPush pc{static_cast<int>(x.numel()), 1.0f};
  const std::uint32_t elems = dtype == DType::Float16
                                  ? ceildiv(static_cast<std::uint32_t>(x.numel()), 4u)
                                  : (static_cast<std::uint32_t>(x.numel()) + 1u) / 2u;
  const char* shader = dtype == DType::Float16 ? "cast_f32_to_f16" : "cast_f16_to_f32";
  out.context().dispatch(shader, {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         ceildiv(elems, 256u));
  return out;
}

Tensor matmul_q8(const Tensor& a, const Tensor& wq, const Tensor& scales) {
  expect_float(a, "matmul_q8");
  expect_float(scales, "matmul_q8");
  if (wq.dtype() != DType::Int8) fail("matmul_q8 weights must be int8");
  expect_2d(a, "matmul_q8");
  expect_2d(wq, "matmul_q8");
  const std::int64_t M = a.shape()[0];
  const std::int64_t K = a.shape()[1];
  const std::int64_t N = wq.shape()[0];
  if (wq.shape()[1] != K) fail("matmul_q8 weight shape mismatch");
  if (scales.shape().size() != 1 || scales.shape()[0] != N) {
    fail("matmul_q8 scale shape mismatch");
  }
  Tensor out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, false);
  Q8Push pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)};
  out.context().dispatch("matmul_q8",
                         {a.buffer().get(), wq.buffer().get(), scales.buffer().get(),
                          out.buffer().get()},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 16u),
                         ceildiv(static_cast<std::uint32_t>(M), 16u));
  return out;
}

Tensor add(const Tensor& a, const Tensor& b) {
  expect_float(a, "add");
  expect_float(b, "add");
  expect_contiguous_shape(a, b.shape(), "add");
  const bool rg = a.requires_grad() || b.requires_grad();
  Tensor out = make_tensor(a.context_ptr(), a.shape(), DType::Float32, rg);
  NPush pc{static_cast<int>(a.numel())};
  out.context().dispatch("add", {a.buffer().get(), b.buffer().get(), out.buffer().get()}, &pc,
                         sizeof(pc), ceildiv(static_cast<std::uint32_t>(a.numel()), 256u));
  if (rg) {
    out.add_parent(a);
    out.add_parent(b);
    Node* out_node = out.node_ptr().get();
    Tensor A = a;
    Tensor B = b;
    out.set_backward([A, B, out_node]() {
      Tensor dc(grad_of(out_node));
      if (!dc.valid()) return;
      accumulate_grad(A, dc);
      accumulate_grad(B, dc);
    });
  }
  return out;
}

Tensor cross_entropy(const Tensor& logits, const Tensor& labels, Tensor* dlogits) {
  return cross_entropy_raw(logits, labels, dlogits, true);
}

Tensor cross_entropy_masked(const Tensor& logits, const Tensor& labels, int valid_count,
                            Tensor* dlogits) {
  if (valid_count <= 0) fail("cross_entropy_masked needs at least one labelled row");
  return cross_entropy_raw(logits, labels, dlogits, true, 1.0f / static_cast<float>(valid_count));
}

// ---- Llama/Qwen-style building blocks -------------------------------------

namespace {

struct RmsPush {
  int rows;
  int cols;
  float eps;
};
struct RowsColsPush {
  int rows;
  int cols;
};
struct RopePush {
  int rows;
  int heads;
  int dim;
  int seq;
  float theta;
  float sign;
};
struct HeadsPush {
  int batch;
  int seq;
  int heads;
  int dim;
  int rep;
};

std::uint32_t groups_for(std::int64_t n) { return ceildiv(static_cast<std::uint32_t>(n), 256u); }

Tensor rope_raw(const Tensor& x, int heads, int dim, int seq, float theta, float sign, bool track) {
  expect_float(x, "rope");
  expect_2d(x, "rope");
  if (x.shape()[1] != static_cast<std::int64_t>(heads) * dim || dim % 2 != 0) {
    fail("rope shape mismatch");
  }
  const int rows = static_cast<int>(x.shape()[0]);
  const bool rg = track && x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  RopePush pc{rows, heads, dim, seq, theta, sign};
  out.context().dispatch("rope", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         groups_for(static_cast<std::int64_t>(rows) * heads * (dim / 2)));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, heads, dim, seq, theta, sign, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      accumulate_grad(X, rope_raw(dy, heads, dim, seq, theta, -sign, false));
    });
  }
  return out;
}

Tensor heads_split_raw(const Tensor& x, int batch, int seq, int heads, int dim, int rep,
                       bool track);

Tensor heads_merge_raw(const Tensor& x, int batch, int seq, int heads, int dim, int rep,
                       bool track) {
  expect_float(x, "heads_merge");
  if (x.numel() != static_cast<std::size_t>(batch) * seq * heads * rep * dim) {
    fail("heads_merge shape mismatch");
  }
  const bool rg = track && x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(),
                           {static_cast<std::int64_t>(batch) * seq,
                            static_cast<std::int64_t>(heads) * dim},
                           DType::Float32, rg);
  HeadsPush pc{batch, seq, heads, dim, rep};
  out.context().dispatch("heads_merge", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         groups_for(static_cast<std::int64_t>(out.numel())));
  if (rg) {
    if (rep != 1) fail("heads_merge with rep > 1 is backward-only");
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, batch, seq, heads, dim, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      accumulate_grad(X, heads_split_raw(dy, batch, seq, heads, dim, 1, false));
    });
  }
  return out;
}

Tensor heads_split_raw(const Tensor& x, int batch, int seq, int heads, int dim, int rep,
                       bool track) {
  expect_float(x, "heads_split");
  if (x.numel() != static_cast<std::size_t>(batch) * seq * heads * dim) {
    fail("heads_split shape mismatch");
  }
  const bool rg = track && x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(),
                           {static_cast<std::int64_t>(batch) * heads * rep, seq, dim},
                           DType::Float32, rg);
  HeadsPush pc{batch, seq, heads, dim, rep};
  out.context().dispatch("heads_split", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         groups_for(static_cast<std::int64_t>(out.numel())));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, batch, seq, heads, dim, rep, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      accumulate_grad(X, reshape(heads_merge_raw(dy, batch, seq, heads, dim, rep, false),
                                 X.shape()));
    });
  }
  return out;
}

}  // namespace

Tensor rms_norm(const Tensor& x, const Tensor& gamma, float eps) {
  expect_float(x, "rms_norm");
  expect_float(gamma, "rms_norm");
  expect_2d(x, "rms_norm");
  if (gamma.requires_grad()) fail("rms_norm gamma must be frozen (no gradient)");
  const int rows = static_cast<int>(x.shape()[0]);
  const int cols = static_cast<int>(x.shape()[1]);
  if (gamma.numel() != static_cast<std::size_t>(cols)) fail("rms_norm gamma shape mismatch");
  const bool rg = x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), x.shape(), DType::Float32, rg);
  Tensor rstd = make_tensor(x.context_ptr(), {rows}, DType::Float32, false);
  RmsPush pc{rows, cols, eps};
  out.context().dispatch("rmsnorm",
                         {x.buffer().get(), gamma.buffer().get(), out.buffer().get(),
                          rstd.buffer().get()},
                         &pc, sizeof(pc), static_cast<std::uint32_t>(rows));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    Tensor G = gamma;
    out.set_backward([X, G, rstd, rows, cols, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor dx = make_tensor(X.context_ptr(), X.shape(), DType::Float32, false);
      RowsColsPush bp{rows, cols};
      dx.context().dispatch("rmsnorm_backward",
                            {X.buffer().get(), G.buffer().get(), rstd.buffer().get(),
                             dy.buffer().get(), dx.buffer().get()},
                            &bp, sizeof(bp), static_cast<std::uint32_t>(rows));
      accumulate_grad(X, dx);
    });
  }
  return out;
}

Tensor lora_add(const Tensor& y, const Tensor& ax, const Tensor& b, float scale) {
  expect_float(y, "lora_add");
  expect_float(ax, "lora_add");
  expect_float(b, "lora_add");
  expect_2d(y, "lora_add");
  expect_2d(ax, "lora_add");
  expect_2d(b, "lora_add");
  const std::int64_t M = y.shape()[0];
  const std::int64_t N = y.shape()[1];
  const std::int64_t R = ax.shape()[1];
  if (ax.shape()[0] != M || b.shape()[0] != N || b.shape()[1] != R) fail("lora_add shape mismatch");
  const bool rg = y.requires_grad() || ax.requires_grad() || b.requires_grad();
  Tensor out = make_tensor(y.context_ptr(), y.shape(), DType::Float32, rg);
  smallk_into(out, ax, b, &y, M, N, R, true, scale);
  if (rg) {
    out.add_parent(y);
    out.add_parent(ax);
    out.add_parent(b);
    Node* out_node = out.node_ptr().get();
    Tensor Y = y, AX = ax, B = b;
    out.set_backward([Y, AX, B, scale, M, N, R, out_node]() {
      Tensor dout(grad_of(out_node));
      if (!dout.valid()) return;
      if (Y.requires_grad()) accumulate_grad(Y, dout);
      if (AX.requires_grad()) {
        // d(ax) = scale * dout * B   ([M,N] x [N,R])
        Tensor dax = make_tensor(AX.context_ptr(), AX.shape(), DType::Float32, false);
        if (R <= 32) skinny_into(dax, dout, B, M, R, N, false, scale);
        else dax = scale_raw(matmul_raw(dout, B, false, false, false), scale, false);
        accumulate_grad(AX, dax);
      }
      if (B.requires_grad()) {
        // dB = scale * dout^T * ax   ([N,M] x [M,R])
        accumulate_grad(B, scale_raw(matmul_raw(dout, AX, true, false, false), scale, false));
      }
    });
  }
  return out;
}

struct MatmulLoraPush {
  int M;
  int N;
  int K;
  int trans_a;
  int trans_b;
  float alpha;
  int stride_a;
  int stride_b;
  int stride_c;
  int has_bias;
  int R;
  float lscale;
  int ls_n;
  int ls_r;
};

// out = alpha * op(a16) op(b16) + bias + lscale * X L^T  (fused epilogue).
Tensor matmul_lora_kernel(const Tensor& a16, const Tensor& b16, std::int64_t M, std::int64_t N,
                          std::int64_t K, bool trans_a, bool trans_b, float alpha,
                          const Tensor* bias, const Tensor& X, const Tensor& L, int R,
                          float lscale, int ls_n, int ls_r, bool requires_grad) {
  Tensor out = make_tensor(a16.context_ptr(), {M, N}, DType::Float32, requires_grad);
  MatmulLoraPush pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    trans_a ? 1 : 0, trans_b ? 1 : 0, alpha, 0, 0, 0, bias ? 1 : 0, R, lscale,
                    ls_n, ls_r};
  const Buffer* bb = bias ? bias->buffer().get() : X.buffer().get();
  if (use_wide(M, N, 1)) {
    out.context().dispatch("matmul_f16p_wide",
                           {a16.buffer().get(), b16.buffer().get(), out.buffer().get(), bb,
                            X.buffer().get(), L.buffer().get()},
                           &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 128u),
                           ceildiv(static_cast<std::uint32_t>(M), 128u), 1);
    return out;
  }
  out.context().dispatch("matmul_f16p128_lora",
                         {a16.buffer().get(), b16.buffer().get(), out.buffer().get(), bb,
                          X.buffer().get(), L.buffer().get()},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 64u),
                         ceildiv(static_cast<std::uint32_t>(M), 128u), 1);
  return out;
}

Tensor lora_linear(const Tensor& x, const Tensor& w16, const Tensor* bias, const Tensor& a,
                   const Tensor& b, float scale, bool skip_output) {
  expect_float(x, "lora_linear");
  expect_2d(x, "lora_linear");
  if (w16.dtype() != DType::Float16 || w16.requires_grad())
    fail("lora_linear weight must be a frozen float16 tensor");
  const std::int64_t M = x.shape()[0];
  const std::int64_t K = x.shape()[1];
  const std::int64_t N = w16.shape()[0];
  const std::int64_t R = a.shape()[0];
  if (w16.shape()[1] != K || a.shape()[1] != K || b.shape()[0] != N || b.shape()[1] != R ||
      R > 32)
    fail("lora_linear shape mismatch");
  if (bias && (bias->dtype() != DType::Float32 || bias->numel() != static_cast<std::size_t>(N)))
    fail("lora_linear bias mismatch");
  const bool rg = x.requires_grad() || a.requires_grad() || b.requires_grad();
  // ax = x A^T  [M,R]
  Tensor ax = make_tensor(x.context_ptr(), {M, R}, DType::Float32, false);
  skinny_into(ax, x, a, M, R, K, true, 1.0f);
  Tensor out;
  if (skip_output) {
    out = make_tensor(x.context_ptr(), {M, N}, DType::Float32, rg);
  } else {
    Tensor x16 = fp16_operand(x, 1.0f);
    out = matmul_lora_kernel(x16, w16, M, N, K, false, true, 1.0f, bias, ax, b,
                             static_cast<int>(R), scale, static_cast<int>(R), 1, rg);
  }
  if (rg) {
    out.add_parent(x);
    out.add_parent(a);
    out.add_parent(b);
    Node* out_node = out.node_ptr().get();
    Tensor X = x, W = w16, A = a, B = b, AX = ax;
    out.set_backward([X, W, A, B, AX, scale, M, N, K, R, out_node]() {
      PrecisionScope scope("fp16p");
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      // dax = scale * dy B  [M,R]
      Tensor dax = make_tensor(X.context_ptr(), {M, R}, DType::Float32, false);
      skinny_into(dax, dy, B, M, R, N, false, scale);
      if (X.requires_grad()) {
        // dx = dy W + dax A   (W [N,K] fp16, A [R,K]: L(n=k, r) = A[r*K + k])
        const float gs = g_fp16_grad_scale;
        Tensor dy16 = cast_to_f16_scaled(dy, gs);
        accumulate_grad(X, matmul_lora_kernel(dy16, W, M, K, N, false, false, 1.0f / gs,
                                              nullptr, dax, A, static_cast<int>(R), 1.0f, 1,
                                              static_cast<int>(K), false));
      }
      // dA = dax^T X (from the fp16 copy of X the forward GEMM cached), dB =
      // scale dy^T AX: token reductions with 16-wide outputs.
      if (A.requires_grad()) {
        Tensor x16 = fp16_operand(X, 1.0f);
        accumulate_grad(A, lora_grad(x16, dax, M, K, K, static_cast<int>(R),
                                     static_cast<int>(R), 1.0f, 1, static_cast<int>(K), {R, K}));
      }
      if (B.requires_grad())
        accumulate_grad(B, lora_grad(dy, AX, M, N, N, static_cast<int>(R), static_cast<int>(R),
                                     scale, static_cast<int>(R), 1, {N, R}));
    });
  }
  return out;
}

Tensor rope(const Tensor& x, int heads, int head_dim, int seq, float theta) {
  return rope_raw(x, heads, head_dim, seq, theta, 1.0f, true);
}

Tensor silu_mul(const Tensor& g, const Tensor& u) {
  expect_float(g, "silu_mul");
  expect_float(u, "silu_mul");
  expect_contiguous_shape(g, u.shape(), "silu_mul");
  const bool rg = g.requires_grad() || u.requires_grad();
  Tensor out = make_tensor(g.context_ptr(), g.shape(), DType::Float32, rg);
  NPush pc{static_cast<int>(g.numel())};
  out.context().dispatch("silu_mul", {g.buffer().get(), u.buffer().get(), out.buffer().get()},
                         &pc, sizeof(pc), groups_for(static_cast<std::int64_t>(g.numel())));
  if (rg) {
    out.add_parent(g);
    out.add_parent(u);
    Node* out_node = out.node_ptr().get();
    Tensor G = g;
    Tensor U = u;
    out.set_backward([G, U, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor dg = make_tensor(G.context_ptr(), G.shape(), DType::Float32, false);
      Tensor du = make_tensor(G.context_ptr(), G.shape(), DType::Float32, false);
      NPush bp{static_cast<int>(G.numel())};
      dg.context().dispatch("silu_mul_backward",
                            {G.buffer().get(), U.buffer().get(), dy.buffer().get(),
                             dg.buffer().get(), du.buffer().get()},
                            &bp, sizeof(bp), groups_for(static_cast<std::int64_t>(G.numel())));
      if (G.requires_grad()) accumulate_grad(G, dg);
      if (U.requires_grad()) accumulate_grad(U, du);
    });
  }
  return out;
}

Tensor heads_split(const Tensor& x, int batch, int seq, int heads, int head_dim, int rep) {
  return heads_split_raw(x, batch, seq, heads, head_dim, rep, true);
}

struct CopyOffsetPush {
  int n;
  int src;
  int dst;
};

Tensor slice_rows(const Tensor& x, std::int64_t start, std::int64_t count) {
  expect_float(x, "slice_rows");
  expect_2d(x, "slice_rows");
  const std::int64_t rows = x.shape()[0];
  const std::int64_t cols = x.shape()[1];
  if (start < 0 || count <= 0 || start + count > rows) fail("slice_rows out of range");
  const bool rg = x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), {count, cols}, DType::Float32, rg);
  CopyOffsetPush pc{static_cast<int>(count * cols), static_cast<int>(start * cols), 0};
  out.context().dispatch("copy_offset", {x.buffer().get(), out.buffer().get()}, &pc, sizeof(pc),
                         groups_for(count * cols));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x;
    out.set_backward([X, start, count, rows, cols, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor full = make_tensor(X.context_ptr(), {rows, cols}, DType::Float32, false);
      zero_(full);
      CopyOffsetPush bp{static_cast<int>(count * cols), 0, static_cast<int>(start * cols)};
      full.context().dispatch("copy_offset", {dy.buffer().get(), full.buffer().get()}, &bp,
                              sizeof(bp), groups_for(count * cols));
      accumulate_grad(X, full);
    });
  }
  return out;
}

struct GatherPush {
  int rows;
  int cols;
  int mode;
};

Tensor gather_rows(const Tensor& x, const Tensor& idx) {
  expect_float(x, "gather_rows");
  expect_2d(x, "gather_rows");
  if (idx.dtype() != DType::Int32 || idx.shape().size() != 1) fail("gather_rows needs int32 indices");
  const std::int64_t n = idx.shape()[0];
  const std::int64_t rows = x.shape()[0];
  const std::int64_t cols = x.shape()[1];
  const bool rg = x.requires_grad();
  Tensor out = make_tensor(x.context_ptr(), {n, cols}, DType::Float32, rg);
  GatherPush pc{static_cast<int>(n), static_cast<int>(cols), 0};
  out.context().dispatch("gather_rows", {x.buffer().get(), idx.buffer().get(), out.buffer().get()},
                         &pc, sizeof(pc), groups_for(n * cols));
  if (rg) {
    out.add_parent(x);
    Node* out_node = out.node_ptr().get();
    Tensor X = x, I = idx;
    out.set_backward([X, I, n, rows, cols, out_node]() {
      Tensor dy(grad_of(out_node));
      if (!dy.valid()) return;
      Tensor full = make_tensor(X.context_ptr(), {rows, cols}, DType::Float32, false);
      zero_(full);
      GatherPush bp{static_cast<int>(n), static_cast<int>(cols), 1};
      full.context().dispatch("gather_rows", {dy.buffer().get(), I.buffer().get(), full.buffer().get()},
                              &bp, sizeof(bp), groups_for(n * cols));
      accumulate_grad(X, full);
    });
  }
  return out;
}

Tensor heads_merge(const Tensor& x, int batch, int seq, int heads, int head_dim) {
  return heads_merge_raw(x, batch, seq, heads, head_dim, 1, true);
}

Tensor embedding(const Tensor& table, const Tensor& ids) {
  if (table.dtype() != DType::Float16) fail("embedding table must be float16");
  if (ids.dtype() != DType::Int32) fail("embedding ids must be int32");
  expect_2d(table, "embedding");
  const int cols = static_cast<int>(table.shape()[1]);
  if (cols % 2 != 0) fail("embedding width must be even");
  const int rows = static_cast<int>(ids.numel());
  Tensor out = make_tensor(table.context_ptr(), {rows, cols}, DType::Float32, false);
  RowsColsPush pc{rows, cols};
  out.context().dispatch("embedding_f16",
                         {table.buffer().get(), ids.buffer().get(), out.buffer().get()}, &pc,
                         sizeof(pc), groups_for(static_cast<std::int64_t>(rows) * cols / 2));
  return out;
}

void zero_(const Tensor& x) {
  expect_float(x, "zero_");
  x.buffer()->bump_version();
  NPush pc{static_cast<int>(x.numel())};
  x.context().dispatch("zero", {x.buffer().get()}, &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
}

void fill_(const Tensor& x, float value) {
  expect_float(x, "fill_");
  x.buffer()->bump_version();
  FillPush pc{static_cast<int>(x.numel()), value};
  x.context().dispatch("fill", {x.buffer().get()}, &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(x.numel()), 256u));
}

void sgd_step(const Tensor& param, const Tensor& grad, float lr, float weight_decay) {
  expect_float(param, "sgd_step");
  expect_float(grad, "sgd_step");
  expect_contiguous_shape(param, grad.shape(), "sgd_step");
  param.buffer()->bump_version();
  SgdPush pc{static_cast<int>(param.numel()), lr, weight_decay};
  param.context().dispatch("sgd", {param.buffer().get(), grad.buffer().get()}, &pc, sizeof(pc),
                           ceildiv(static_cast<std::uint32_t>(param.numel()), 256u));
}

void adam_step(const Tensor& param, const Tensor& grad, const Tensor& m, const Tensor& v,
               int step, float lr, float beta1, float beta2, float eps, float weight_decay,
               float gscale) {
  expect_float(param, "adam_step");
  expect_float(grad, "adam_step");
  expect_float(m, "adam_step");
  expect_float(v, "adam_step");
  expect_contiguous_shape(param, grad.shape(), "adam_step");
  expect_contiguous_shape(param, m.shape(), "adam_step");
  expect_contiguous_shape(param, v.shape(), "adam_step");
  param.buffer()->bump_version();
  AdamPush pc{static_cast<int>(param.numel()), step, lr, beta1, beta2, eps, weight_decay, gscale};
  param.context().dispatch("adam",
                           {param.buffer().get(), grad.buffer().get(), m.buffer().get(),
                            v.buffer().get()},
                           &pc, sizeof(pc),
                           ceildiv(static_cast<std::uint32_t>(param.numel()), 256u));
}

void set_matmul_variant(const std::string& name) {
  if (name != "auto" && name != "tiled16" && name != "reg32" && name != "reg64" && name != "reg128") {
    fail("unknown matmul variant '" + name + "' (expected auto, tiled16, reg32, reg64 or reg128)");
  }
  g_matmul_variant = name;
}

std::string matmul_variant() { return g_matmul_variant; }

void set_matmul_precision(const std::string& name) {
  if (name != "fp32" && name != "fp16" && name != "fp16p" && name != "fp16p128") {
    fail("unknown matmul precision '" + name + "' (expected fp32, fp16, fp16p or fp16p128)");
  }
  g_matmul_precision = name;
}

std::string matmul_precision() { return g_matmul_precision; }

void set_fp16_weight_cache(bool enabled) { g_fp16_cache = enabled; }

void set_bmm_kernel(const std::string& name) {
  if (!name.empty() && name != "bmm" && name != "reg64" && name != "reg128") {
    fail("unknown bmm kernel '" + name + "' (expected bmm, reg64, reg128 or empty)");
  }
  g_bmm_kernel_override = name;
}
bool fp16_weight_cache() { return g_fp16_cache; }

Fp16CacheStats fp16_cache_stats() { return {g_fp16_cache_hits, g_fp16_cache_misses}; }

void set_fp16_grad_scale(float scale) {
  if (!(scale > 0.0f)) fail("fp16 grad scale must be positive");
  g_fp16_grad_scale = scale;
}

Tensor matmul_f16(const Tensor& a, const Tensor& b, bool trans_a, bool trans_b,
                  const std::string& kernel) {
  if (kernel != "fp16" && kernel != "fp16p" && kernel != "fp16p128") {
    fail("unknown matmul_f16 kernel '" + kernel + "'");
  }
  if (a.dtype() != DType::Float16 || b.dtype() != DType::Float16) {
    fail("matmul_f16 expects float16 operands");
  }
  expect_2d(a, "matmul_f16");
  expect_2d(b, "matmul_f16");
  const std::int64_t M = trans_a ? a.shape()[1] : a.shape()[0];
  const std::int64_t K = trans_a ? a.shape()[0] : a.shape()[1];
  const std::int64_t K2 = trans_b ? b.shape()[1] : b.shape()[0];
  const std::int64_t N = trans_b ? b.shape()[0] : b.shape()[1];
  if (K != K2) fail("matmul_f16 inner dimensions do not match");
  return matmul_f16_kernel(a, b, M, N, K, trans_a, trans_b, 1.0f, kernel);
}

namespace detail {

Tensor cast_to_f16(const Tensor& x, float scale) { return cast_to_f16_scaled(x, scale); }

Tensor lora_weight_grad(const Tensor& y, const Tensor& z, std::int64_t M, std::int64_t N,
                        std::int64_t ldy, int R, int ldz, float alpha, int s_n, int s_r,
                        const std::vector<std::int64_t>& shape, int pair, std::int64_t seg1,
                        std::int64_t seg2) {
  return lora_grad(y, z, M, N, ldy, R, ldz, alpha, s_n, s_r, shape, pair, seg1, seg2);
}

void lora_weight_grad_acc(const Tensor& param, const Tensor& y, const Tensor& z, std::int64_t M,
                          std::int64_t N, std::int64_t ldy, int R, int ldz, float alpha, int s_n,
                          int s_r, const std::vector<std::int64_t>& shape, int pair,
                          std::int64_t seg1, std::int64_t seg2) {
  if (!param.requires_grad()) return;
  const Tensor into = owned_grad(param);
  if (into.valid() && static_cast<std::int64_t>(into.numel()) == N * R) {
    lora_grad(y, z, M, N, ldy, R, ldz, alpha, s_n, s_r, shape, pair, seg1, seg2, &into);
    return;
  }
  accumulate_grad(param, lora_grad(y, z, M, N, ldy, R, ldz, alpha, s_n, s_r, shape, pair, seg1,
                                   seg2));
}

float grad_scale() { return g_fp16_grad_scale; }

}  // namespace detail

float sum_squares(const std::vector<Tensor>& ts) {
  if (ts.empty()) return 0.0f;
  struct SumSqPush {
    int n, slot;
  };
  const std::shared_ptr<Context> cp = ts[0].context_ptr();
  const std::int64_t slots = static_cast<std::int64_t>(ts.size()) * 64;
  Tensor part = make_tensor(cp, {slots}, DType::Float32, false);
  for (std::size_t i = 0; i < ts.size(); ++i) {
    expect_float(ts[i], "sum_squares");
    SumSqPush pc{static_cast<int>(ts[i].numel()), static_cast<int>(i)};
    cp->dispatch("sumsq", {ts[i].buffer().get(), part.buffer().get()}, &pc, sizeof(pc), 64);
  }
  Tensor total = make_tensor(cp, {1}, DType::Float32, false);
  SumSqPush pf{static_cast<int>(slots), -1};
  cp->dispatch("sumsq", {part.buffer().get(), total.buffer().get()}, &pf, sizeof(pf), 1);
  float v = 0.0f;
  total.download(&v, sizeof(v));
  return v;
}

Tensor matmul_gguf(const Tensor& a, const Tensor& w, std::int64_t N, std::int64_t K,
                   int ggml_type, const Tensor* bias) {
  expect_float(a, "matmul_gguf");
  expect_2d(a, "matmul_gguf");
  const std::int64_t M = a.shape()[0];
  if (a.shape()[1] != K) fail("matmul_gguf: K mismatch");
  if (ggml_type == 0) {
    Tensor y = matmul(a, w, false, true);
    return bias ? bias_add(y, *bias) : y;
  }
  struct Push {
    int M, N, K, has_bias;
  } pc{static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), bias ? 1 : 0};
  const Buffer* bbuf = bias ? bias->buffer().get() : a.buffer().get();
  if (ggml_type == 1) {
    if (M <= 4 && (K % 4) == 0) {
      Tensor out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, false);
      out.context().dispatch("matmul_f16_vec",
                             {a.buffer().get(), w.buffer().get(), out.buffer().get(), bbuf}, &pc,
                             sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), 8u),
                             static_cast<std::uint32_t>(M));
      return out;
    }
    Tensor y = matmul(a, w, false, true);
    return bias ? bias_add(y, *bias) : y;
  }
  // Fast prefill path (M > 8, N >= 64): dequantize quantized weights once into a pooled FP16
  // buffer and run our ~9-10 TFLOP/s packed-FP16 GEMM (instead of re-reading weights M times).
  if (M > 8 && N >= 64 && (ggml_type == 8 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14)) {
    const char* dq_shader = nullptr;
    std::uint32_t gx = 0;
    if (ggml_type == 8) {
      if ((K % 32) != 0) fail("matmul_gguf Q8_0 requires K % 32 == 0");
      dq_shader = "dequant_q8_0_f16";
      gx = ceildiv(static_cast<std::uint32_t>(K / 32), 16u);
    } else if (ggml_type == 12) {
      if ((K % 256) != 0) fail("matmul_gguf Q4_K requires K % 256 == 0");
      dq_shader = "dequant_q4k_f16";
      gx = static_cast<std::uint32_t>(K / 256);
    } else if (ggml_type == 13) {
      if ((K % 256) != 0) fail("matmul_gguf Q5_K requires K % 256 == 0");
      dq_shader = "dequant_q5k_f16";
      gx = static_cast<std::uint32_t>(K / 256);
    } else {
      if ((K % 256) != 0) fail("matmul_gguf Q6_K requires K % 256 == 0");
      dq_shader = "dequant_q6k_f16";
      gx = static_cast<std::uint32_t>(K / 256);
    }
    const bool rows_ok = N % 64 == 0;
    const std::int64_t ld = rows_ok ? padded_ld(K, 2) : K;
    Tensor w16 = make_tensor(a.context_ptr(), {N, ld}, DType::Float16, false);
    struct DqPush { int N, K, ld; } dqp{static_cast<int>(N), static_cast<int>(K),
                                        static_cast<int>(ld)};
    w16.context().dispatch(dq_shader, {w.buffer().get(), w16.buffer().get()}, &dqp, sizeof(dqp),
                           gx, static_cast<std::uint32_t>(N), 1u, 1u << 1);
    Tensor y = rows_ok ? gemm_rows(fp16_operand_ld(a, ld), w16, M, N, K, ld, ld)
                       : matmul_f16_kernel(fp16_operand(a, 1.0f), w16, M, N, K, false, true, 1.0f,
                                           "fp16p", false);
    return bias ? bias_add(y, *bias) : y;
  }
  if (M >= 2 && M <= 8 && (K % 256) == 0 &&
      (ggml_type == 12 || ggml_type == 13 || ggml_type == 14)) {
    const char* bsh = (ggml_type == 12) ? "matmul_q4k_batch"
                    : (ggml_type == 13) ? "matmul_q5k_batch"
                                        : "matmul_q6k_batch";
    const std::uint32_t cpw = (ggml_type == 14) ? 2u : 4u;
    Tensor out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, false);
    out.context().dispatch(bsh, {a.buffer().get(), w.buffer().get(), out.buffer().get(), bbuf},
                           &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), cpw), 1u, 1u,
                           1u << 2);
    return out;
  }
  const char* shader = nullptr;
  std::uint32_t cols_per_wg = 8u;
  if (ggml_type == 8) {
    if ((K % 32) != 0) fail("matmul_gguf Q8_0 requires K % 32 == 0");
    shader = "matmul_q8_0";
  } else if (ggml_type == 12) {
    if ((K % 256) != 0) fail("matmul_gguf Q4_K requires K % 256 == 0");
    shader = "matmul_q4k";
    cols_per_wg = 4u;
  } else if (ggml_type == 13) {
    if ((K % 256) != 0) fail("matmul_gguf Q5_K requires K % 256 == 0");
    shader = "matmul_q5k";
    cols_per_wg = 4u;
  } else if (ggml_type == 14) {
    if ((K % 256) != 0) fail("matmul_gguf Q6_K requires K % 256 == 0");
    shader = (N >= 4096) ? "matmul_q6k_wide" : "matmul_q6k";
    cols_per_wg = 4u;
  } else {
    fail("matmul_gguf: unsupported ggml_type " + std::to_string(ggml_type));
  }
  Tensor out = make_tensor(a.context_ptr(), {M, N}, DType::Float32, false);
  out.context().dispatch(shader, {a.buffer().get(), w.buffer().get(), out.buffer().get(), bbuf},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(N), cols_per_wg),
                         static_cast<std::uint32_t>(M));
  return out;
}

void rope_pos_(const Tensor& x, int heads, int head_dim, int pos0, float theta, int mode,
               int rot_dim) {
  expect_float(x, "rope_pos_");
  expect_2d(x, "rope_pos_");
  const int T = static_cast<int>(x.shape()[0]);
  const int rot = rot_dim > 0 ? rot_dim : head_dim;
  struct Push {
    int T, heads, dim, pos0;
    float theta;
    int mode, rot;
  } pc{T, heads, head_dim, pos0, theta, mode, rot};
  x.context().dispatch("rope_pos", {x.buffer().get()}, &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(T * heads * (rot / 2)), 256u));
}

void kv_cache_write_(const Tensor& k, const Tensor& v, const Tensor& k_cache,
                     const Tensor& v_cache, int pos0) {
  expect_float(k, "kv_cache_write_");
  expect_float(v, "kv_cache_write_");
  expect_2d(k, "kv_cache_write_");
  const int T = static_cast<int>(k.shape()[0]);
  const int kv_cols = static_cast<int>(k.shape()[1]);
  struct Push {
    int T, kv_cols, pos0;
  } pc{T, kv_cols, pos0};
  k.context().dispatch("kv_cache_write",
                       {k.buffer().get(), v.buffer().get(), k_cache.buffer().get(),
                        v_cache.buffer().get()},
                       &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(T * (kv_cols / 2)), 256u));
}

Tensor attn_kv(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache, int heads,
               int kv_heads, int head_dim, int pos0, float scale) {
  expect_float(q, "attn_kv");
  expect_2d(q, "attn_kv");
  const int T = static_cast<int>(q.shape()[0]);
  Tensor out = make_tensor(q.context_ptr(), {T, static_cast<std::int64_t>(heads) * head_dim},
                           DType::Float32, false);
  struct Push {
    int T, H, kv_heads, D, pos0;
    float scale;
  } pc{T, heads, kv_heads, head_dim, pos0, scale};
  if (head_dim == 128 && T >= 48) {
    out.context().dispatch("attn_kv_flash",
                           {q.buffer().get(), k_cache.buffer().get(), v_cache.buffer().get(),
                            out.buffer().get()},
                           &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(T), 64u),
                           static_cast<std::uint32_t>(heads), 1u, 1u << 3);
    return out;
  }
  out.context().dispatch("attn_kv",
                         {q.buffer().get(), k_cache.buffer().get(), v_cache.buffer().get(),
                          out.buffer().get()},
                         &pc, sizeof(pc), static_cast<std::uint32_t>(T),
                         static_cast<std::uint32_t>(heads));
  return out;
}

Tensor conv2d(const Tensor& x, const Tensor& w, const Tensor* bias, int stride, int pad,
              int groups, int act) {
  expect_float(x, "conv2d");
  if (x.shape().size() != 3 || w.shape().size() != 4) fail("conv2d expects x [C_in,H,W] and w [C_out,C_in/g,KH,KW]");
  const int C_in = static_cast<int>(x.shape()[0]);
  const int H = static_cast<int>(x.shape()[1]);
  const int W = static_cast<int>(x.shape()[2]);
  const int C_out = static_cast<int>(w.shape()[0]);
  const int C_per_g = static_cast<int>(w.shape()[1]);
  const int KH = static_cast<int>(w.shape()[2]);
  const int KW = static_cast<int>(w.shape()[3]);
  if (C_per_g * groups != C_in) fail("conv2d: channel/groups mismatch");
  const int H_out = (H + 2 * pad - KH) / stride + 1;
  const int W_out = (W + 2 * pad - KW) / stride + 1;
  const int HW_out = H_out * W_out;

  Tensor y;
  if (groups == C_in && C_out == C_in && C_per_g == 1) {
    y = make_tensor(x.context_ptr(), {C_out, H_out, W_out}, DType::Float32, false);
    struct Push {
      int C, H, W, KH, KW, stride, pad, H_out, W_out;
    } pc{C_in, H, W, KH, KW, stride, pad, H_out, W_out};
    y.context().dispatch("dwconv2d", {x.buffer().get(), w.buffer().get(), y.buffer().get()}, &pc,
                         sizeof(pc), ceildiv(static_cast<std::uint32_t>(C_out * HW_out), 256u));
  } else if (groups == 1) {
    const int K = C_in * KH * KW;
    Tensor w2d = reshape(w, {C_out, K});
    Tensor col;
    if (KH == 1 && KW == 1 && stride == 1 && pad == 0) {
      col = reshape(x, {K, HW_out});
    } else {
      col = make_tensor(x.context_ptr(), {K, HW_out}, DType::Float32, false);
      struct Push {
        int C, H, W, KH, KW, stride, pad, H_out, W_out;
      } pc{C_in, H, W, KH, KW, stride, pad, H_out, W_out};
      col.context().dispatch("im2col", {x.buffer().get(), col.buffer().get()}, &pc, sizeof(pc),
                             ceildiv(static_cast<std::uint32_t>(K * HW_out), 256u));
    }
    y = reshape(matmul(w2d, col, false, false), {C_out, H_out, W_out});
  } else {
    fail("conv2d: only groups==1 and depthwise (groups==C_in) are supported");
  }

  if (bias != nullptr || act != 0) {
    struct Push {
      int C, HW, has_bias, act;
    } pc{C_out, HW_out, bias != nullptr ? 1 : 0, act};
    const Buffer* bbuf = bias ? bias->buffer().get() : y.buffer().get();
    y.context().dispatch("bias_act_nchw", {y.buffer().get(), bbuf}, &pc, sizeof(pc),
                         ceildiv(static_cast<std::uint32_t>(C_out * HW_out), 256u));
  }
  return y;
}

Tensor maxpool2d(const Tensor& x, int k, int stride, int pad) {
  expect_float(x, "maxpool2d");
  if (x.shape().size() != 3) fail("maxpool2d expects x [C,H,W]");
  const int C = static_cast<int>(x.shape()[0]);
  const int H = static_cast<int>(x.shape()[1]);
  const int W = static_cast<int>(x.shape()[2]);
  const int H_out = (H + 2 * pad - k) / stride + 1;
  const int W_out = (W + 2 * pad - k) / stride + 1;
  Tensor y = make_tensor(x.context_ptr(), {C, H_out, W_out}, DType::Float32, false);
  struct Push {
    int C, H, W, K, stride, pad, H_out, W_out;
  } pc{C, H, W, k, stride, pad, H_out, W_out};
  y.context().dispatch("maxpool2d", {x.buffer().get(), y.buffer().get()}, &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(C * H_out * W_out), 256u));
  return y;
}

Tensor upsample2d(const Tensor& x, int scale) {
  expect_float(x, "upsample2d");
  if (x.shape().size() != 3) fail("upsample2d expects x [C,H,W]");
  const int C = static_cast<int>(x.shape()[0]);
  const int H = static_cast<int>(x.shape()[1]);
  const int W = static_cast<int>(x.shape()[2]);
  Tensor y = make_tensor(x.context_ptr(), {C, H * scale, W * scale}, DType::Float32, false);
  struct Push {
    int C, H, W, scale;
  } pc{C, H, W, scale};
  y.context().dispatch("upsample2d", {x.buffer().get(), y.buffer().get()}, &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(C * H * scale * W * scale), 256u));
  return y;
}

Tensor concat_ch(const Tensor& a, const Tensor& b) {
  expect_float(a, "concat_ch");
  expect_float(b, "concat_ch");
  if (a.shape().size() != 3 || b.shape().size() != 3 || a.shape()[1] != b.shape()[1] || a.shape()[2] != b.shape()[2])
    fail("concat_ch expects [C1,H,W] and [C2,H,W] with matching H,W");
  const int na = static_cast<int>(a.numel());
  const int nb = static_cast<int>(b.numel());
  Tensor y = make_tensor(a.context_ptr(), {a.shape()[0] + b.shape()[0], a.shape()[1], a.shape()[2]},
                         DType::Float32, false);
  struct Push {
    int na, nb;
  } pc{na, nb};
  y.context().dispatch("concat2", {a.buffer().get(), b.buffer().get(), y.buffer().get()}, &pc,
                       sizeof(pc), ceildiv(static_cast<std::uint32_t>(na + nb), 256u));
  return y;
}


// ---------------------------------------------------------------------------------------------
// Qwen3.5 hybrid ops (Gated DeltaNet linear attention + gated full attention)
// ---------------------------------------------------------------------------------------------
Tensor conv1d_silu_(const Tensor& x, const Tensor& w, const Tensor& state) {
  expect_float(x, "conv1d_silu_");
  expect_2d(x, "conv1d_silu_");
  const std::int64_t T = x.shape()[0], C = x.shape()[1];
  if (static_cast<std::int64_t>(w.numel()) != C * 4) fail("conv1d_silu_: weight must be [C, 4]");
  if (static_cast<std::int64_t>(state.numel()) != C * 3) fail("conv1d_silu_: state must be [3, C]");
  Tensor out = make_tensor(x.context_ptr(), {T, C}, DType::Float32, false);
  struct Push { int T, C; } pc{static_cast<int>(T), static_cast<int>(C)};
  out.context().dispatch("conv1d_silu",
                         {x.buffer().get(), w.buffer().get(), state.buffer().get(), out.buffer().get()},
                         &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(C), 256u), 1u, 1u,
                         (1u << 2) | (1u << 3));
  return out;
}

Tensor deltanet_(const Tensor& qkv, const Tensor& alpha, const Tensor& beta, const Tensor& a_param,
                 const Tensor& dt_bias, const Tensor& state, int nk, int nv) {
  expect_float(qkv, "deltanet_");
  const std::int64_t T = qkv.shape()[0];
  if (qkv.shape()[1] != static_cast<std::int64_t>(2 * nk + nv) * 128)
    fail("deltanet_: qkv width must be (2*nk + nv) * 128");
  if (static_cast<std::int64_t>(state.numel()) != static_cast<std::int64_t>(nv) * 128 * 128) fail("deltanet_: bad state size");
  if (nv % nk) fail("deltanet_: nv must be a multiple of nk");
  Tensor out = make_tensor(qkv.context_ptr(), {T, static_cast<std::int64_t>(nv) * 128},
                           DType::Float32, false);
  struct Push { int T, nk, nv, Hd; } pc{static_cast<int>(T), nk, nv, 0};
  const char* sh = (state.dtype() == DType::Float16) ? "deltanet_f16" : "deltanet";
  out.context().dispatch(sh,
                         {qkv.buffer().get(), alpha.buffer().get(), beta.buffer().get(),
                          a_param.buffer().get(), dt_bias.buffer().get(), state.buffer().get(),
                          out.buffer().get()},
                         &pc, sizeof(pc), static_cast<std::uint32_t>(nv), 4u, 1u,
                         (1u << 5) | (1u << 6));
  return out;
}

void gated_rmsnorm_(const Tensor& x, const Tensor& z, const Tensor& w, float eps) {
  expect_float(x, "gated_rmsnorm_");
  expect_2d(x, "gated_rmsnorm_");
  const std::int64_t T = x.shape()[0], HD = x.shape()[1];
  if (w.numel() != 128 || HD % 128) fail("gated_rmsnorm_: head dim must be 128");
  struct Push { int T, H; float eps; int write_f16; } pc{static_cast<int>(T), static_cast<int>(HD / 128), eps, 0};
  x.context().dispatch("gated_rmsnorm",
                       {x.buffer().get(), z.buffer().get(), w.buffer().get(), x.buffer().get()},
                       &pc, sizeof(pc), static_cast<std::uint32_t>(HD / 128),
                       static_cast<std::uint32_t>(T), 1u, 1u << 0);
}

std::pair<Tensor, Tensor> qgate_split(const Tensor& qg, int heads, int head_dim) {
  expect_float(qg, "qgate_split");
  expect_2d(qg, "qgate_split");
  const std::int64_t T = qg.shape()[0];
  const std::int64_t HD = static_cast<std::int64_t>(heads) * head_dim;
  if (qg.shape()[1] != 2 * HD || head_dim % 4) fail("qgate_split: expected [T, 2*heads*head_dim]");
  Tensor q = make_tensor(qg.context_ptr(), {T, HD}, DType::Float32, false);
  Tensor g = make_tensor(qg.context_ptr(), {T, HD}, DType::Float32, false);
  struct Push { int n4, d4; } pc{static_cast<int>(T * HD / 4), head_dim / 4};
  q.context().dispatch("qgate_split", {qg.buffer().get(), q.buffer().get(), g.buffer().get()},
                       &pc, sizeof(pc), ceildiv(static_cast<std::uint32_t>(pc.n4), 256u), 1u, 1u,
                       (1u << 1) | (1u << 2));
  return {q, g};
}

void sigmoid_mul_(const Tensor& x, const Tensor& g) {
  expect_float(x, "sigmoid_mul_");
  expect_contiguous_shape(x, g.shape(), "sigmoid_mul_");
  if (x.numel() % 4) fail("sigmoid_mul_: numel must be a multiple of 4");
  struct Push { int n4; } pc{static_cast<int>(x.numel() / 4)};
  x.context().dispatch("sigmoid_mul", {x.buffer().get(), g.buffer().get()}, &pc, sizeof(pc),
                       ceildiv(static_cast<std::uint32_t>(pc.n4), 256u), 1u, 1u, 1u << 0);
}

}  // namespace owl
