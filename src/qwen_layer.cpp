#include "owl/qwen_layer.hpp"

#include "owl/ops.hpp"
#include "ops_internal.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace owl {

namespace {

std::uint32_t cdiv(std::int64_t a, std::int64_t b) {
  return static_cast<std::uint32_t>((a + b - 1) / b);
}

struct GemmPush {
  int M = 0;
  int N = 0;
  int K = 0;
  int lda = 0;  // 0 = K
  int transB = 0;
  float alpha = 1.0f;
  int strideA = 0;
  int ldb = 0;  // 0 = K
  int strideC = 0;
  int has_bias = 0;
  int R = 0;
  float lscale = 1.0f;
  int ls_n = 0;
  int ls_r = 0;
  int ldx = 0;
  int lmode = 0;
  int seg1 = 0;
  int seg2 = 0;
  int has_res = 0;
  int store_gu = 0;
  float oscale = 1.0f;
};

struct SkinnyPush {
  int M, N, K, lda, a_k0, a_half, ldb, b_k0, trans_b, pair;
  float alpha;
  int chunk, ldo, o_col;
};
struct ChunkSumPush {
  int M, N, chunks, ldo, o_col;
};
struct RowsPush {
  int M, K, lda, a_k0, ldb, b_k0;
  float alpha;
  int chunk, ldo, o_col;
};
struct TransposePush {
  int rows, cols;
};

// OWL_ROWS_TARGET overrides how many workgroups lora_win aims for (0: the
// measured per-shape default).
std::int64_t rows_target() {
  static const std::int64_t t = [] {
    const char* e = std::getenv("OWL_ROWS_TARGET");
    return e ? std::max<std::int64_t>(0, std::atoll(e)) : std::int64_t{0};
  }();
  return t;
}
struct RmsPush {
  int rows, cols;
  float eps;
};
struct RowsColsPush {
  int rows, cols;
};
struct RopePush {
  int rows, heads, dim, pitch, pos_off;
  float theta, sign;
};
struct NPush {
  int n;
};
struct AttnPush {
  int M, H, rep, ld, kcol, vcol;
  float scale;
  int kend_off, ptr_off, list_off;
};
struct RopeF16Push {
  int rows, heads, all_heads, pitch, pos_off;
  float theta;
};
struct AttnD2Push {
  int M, H;
  float gs;
};
struct AttnQsPush {
  int M, H, rep, ld, kcol, vcol;
  float scale;
  int kend_off, ptr_off, list_off, kptr_off, npairs;
  float dq_scale;
  int dq_ld;
};
struct AttnKv2Push {
  int M, H, ld, ptr_off, list_off, npairs;
  float dk_scale, dv_scale;
};
struct GqaPush {
  int rows, H, rep, ld, col;
};

const Buffer* buf(const Tensor& t) { return t.buffer().get(); }

Tensor f32(const std::shared_ptr<Context>& ctx, std::int64_t r, std::int64_t c) {
  return make_tensor(ctx, {r, c}, DType::Float32, false);
}
Tensor f16(const std::shared_ptr<Context>& ctx, std::int64_t r, std::int64_t c) {
  return make_tensor(ctx, {r, c}, DType::Float16, false);
}

// gemm_ql<epi><n|t>: bindings A, B, C, bias, X, L, res, G, F/D (unused ones get
// any valid buffer; the shader does not touch them). One variant per epilogue
// and B orientation (t: B^T [N,K], n: B [K,N]).
void gemm(int epi, Context& ctx, const Tensor& a, const Tensor& b, const Tensor* c,
          const Tensor* bias, const Tensor& x, const Tensor& l, const Tensor* res,
          const Tensor* g, const Tensor* f, const GemmPush& pc) {
  static const char* names[3][2] = {
      {"gemm_ql0n", "gemm_ql0t"}, {"gemm_ql1n", "gemm_ql1t"}, {"gemm_ql2n", "gemm_ql2t"}};
  // The shader has no bounds checks on k or n, no transposed A, and reads the
  // low-rank operands 4 ranks at a time with 16-byte loads.
  if (pc.K % 32 != 0 || pc.N % 64 != 0 || pc.lda != 0 || pc.M <= 0)
    throw std::runtime_error("gemm_ql: needs K % 32 == 0, N % 64 == 0, lda == 0");
  if (pc.R % 4 != 0 || pc.ldx % 4 != 0 || (pc.ls_n != 1 && pc.ls_r != 1) ||
      (pc.R > 0 && (pc.ls_n * pc.ls_r) % 4 != 0))
    throw std::runtime_error("gemm_ql: low-rank operands must be 16-byte aligned");
  const Buffer* any = buf(x);
  const std::uint32_t gx = cdiv(pc.N, 64);
  const std::uint32_t gy = cdiv(pc.M, 128);
  // N = 1536 (gx = 24) with gy not a multiple of 3 leaves a 12- or 24-WG tail
  // wave on the 36-CU RX 5700; split-K = 3 makes gx * 3 = 72 = 2 * 36 exact.
  if (epi == 0 && c != nullptr && pc.K >= 2048 && gx == 24 && (gy % 3) != 0) {
    Tensor partial = f32(c->context_ptr(), 3, static_cast<std::int64_t>(pc.M) * pc.N);
    GemmPush p = pc;
    p.strideA = 3;
    p.strideC = pc.M * pc.N;
    ctx.dispatch(names[0][p.transB != 0 ? 1 : 0],
                 {buf(a), buf(b), buf(partial), bias ? buf(*bias) : any, buf(x), buf(l),
                  res ? buf(*res) : any, g ? buf(*g) : any, f ? buf(*f) : any},
                 &p, sizeof(p), gx, gy, 3);
    struct SumChunksPush {
      int rows, cols, accumulate;
    } sp{3, pc.M * pc.N, 0};
    ctx.dispatch("sum_chunks", {buf(partial), buf(*c)}, &sp, sizeof(sp),
                 cdiv(static_cast<std::int64_t>(pc.M) * pc.N / 4, 64));
    return;
  }
  ctx.dispatch(names[epi][pc.transB != 0 ? 1 : 0],
               {buf(a), buf(b), c ? buf(*c) : any, bias ? buf(*bias) : any, buf(x), buf(l),
                res ? buf(*res) : any, g ? buf(*g) : any, f ? buf(*f) : any},
               &pc, sizeof(pc), gx, gy, 1);
}

}  // namespace

QwenLayer::QwenLayer(int hidden, int ffn, int heads, int kv_heads, float eps, float theta,
                     float lora_scale, QwenLayerWeights w)
    : hidden_(hidden),
      ffn_(ffn),
      heads_(heads),
      kv_heads_(kv_heads),
      hd_(hidden / heads),
      rank_(0),
      eps_(eps),
      theta_(theta),
      scale_(lora_scale),
      w_(std::move(w)) {
  rank_ = static_cast<int>(w_.a_o.shape()[0]);
  const int H = hidden_, F = ffn_, R = rank_;
  const int nqkv = (heads_ + 2 * kv_heads_) * hd_;
  auto expect = [](const Tensor& t, std::vector<std::int64_t> shape, DType dt, const char* what) {
    if (!t.valid() || t.shape() != shape || t.dtype() != dt)
      fail(std::string("QwenLayer: bad ") + what);
  };
  if (hd_ != 128) fail("QwenLayer: head_dim must be 128");
  if (R > 16) fail("QwenLayer: LoRA rank must be <= 16");
  expect(w_.ln1, {H}, DType::Float32, "ln1");
  expect(w_.ln2, {H}, DType::Float32, "ln2");
  expect(w_.w_qkv, {nqkv, H}, DType::Float16, "w_qkv");
  expect(w_.b_qkv, {nqkv}, DType::Float32, "b_qkv");
  expect(w_.w_o, {H, heads_ * hd_}, DType::Float16, "w_o");
  expect(w_.w_gu, {2 * F, H}, DType::Float16, "w_gu");
  expect(w_.w_d, {H, F}, DType::Float16, "w_d");
  expect(w_.a_qkv, {3 * R, H}, DType::Float32, "a_qkv");
  expect(w_.b_qkv_lora, {nqkv, R}, DType::Float32, "b_qkv (LoRA)");
  expect(w_.a_o, {R, heads_ * hd_}, DType::Float32, "a_o");
  expect(w_.b_o, {H, R}, DType::Float32, "b_o");
  expect(w_.a_gu, {2 * R, H}, DType::Float32, "a_gu");
  expect(w_.b_gu, {2 * F, R}, DType::Float32, "b_gu");
  expect(w_.a_d, {R, F}, DType::Float32, "a_d");
  expect(w_.b_d, {H, R}, DType::Float32, "b_d");
}

// out[m, o_col + n] = alpha * sum_k A[m, a_k0 + k] * Bv(k, n), split over K.
const Tensor& QwenLayer::transposed(int slot, const Tensor& w) {
  TCache& c = tcache_[slot];
  const std::shared_ptr<Buffer>& b = w.buffer();
  if (!c.t.valid() || c.src != b || c.version != b->version()) {
    const int rows = static_cast<int>(w.shape()[0]);
    const int cols = static_cast<int>(w.shape()[1]);
    if (!c.t.valid() || c.t.numel() != w.numel()) {
      c.t = make_tensor(w.context_ptr(), {cols, rows}, DType::Float32, false);
    }
    TransposePush tp{rows, cols};
    w.context().dispatch("transpose_f32", {buf(w), buf(c.t)}, &tp, sizeof(tp), cdiv(cols, 16),
                         cdiv(rows, 16));
    c.src = b;
    c.version = b->version();
  }
  return c.t;
}

void QwenLayer::skinny(const Tensor& out, int ldo, int o_col, const Tensor& a, int lda, int a_k0,
                       const Tensor& b, int ldb, int b_k0, bool trans_b, bool pair, int M, int N,
                       int K, float alpha) {
  const bool half = a.dtype() == DType::Float16;
  Context& ctx = out.context();
  const std::int64_t row_groups = (M + 63) / 64;
  // lora_win: A in 512-byte row windows through LDS, B through scalar loads
  // (non-transposed B, 16/32/48 columns, K a multiple of the window).
  const int kw = half ? 256 : 128;
  const bool win_ok = !trans_b && K % kw == 0 && lda % 8 == 0 && a_k0 % 8 == 0 && ldb % 4 == 0 &&
                      (pair ? (N == 32 && ldb == 16 && half) : (N == 16 || N == 32 || N == 48));
  if (win_ok) {
    const char* shader = pair      ? "lora_winph"
                         : N == 16 ? (half ? "lora_win16h" : "lora_win16f")
                         : N == 32 ? (half ? "lora_win32h" : "lora_win32f")
                                   : (half ? "lora_win48h" : "lora_win48f");
    const std::int64_t tiles = (M + 31) / 32;
    // Workgroups to aim for: more for long K (measured on the RX 5700).
    const std::int64_t target = rows_target() > 0 ? rows_target() : (K >= 4096 ? 576 : 288);
    const std::int64_t want = std::max<std::int64_t>(1, (target + tiles - 1) / tiles);
    const std::int64_t chunk = ((K + want - 1) / want + kw - 1) / kw * kw;
    const std::int64_t chunks = (K + chunk - 1) / chunk;
    RowsPush rp{M, K, lda, a_k0, ldb, b_k0, alpha, static_cast<int>(chunk), ldo, o_col};
    if (chunks == 1) {
      ctx.dispatch(shader, {buf(a), buf(b), buf(out)}, &rp, sizeof(rp),
                   static_cast<std::uint32_t>(tiles), 1);
      return;
    }
    Tensor part = make_tensor(out.context_ptr(), {chunks, static_cast<std::int64_t>(M) * N},
                              DType::Float32, false);
    rp.ldo = N;
    rp.o_col = 0;
    ctx.dispatch(shader, {buf(a), buf(b), buf(part)}, &rp, sizeof(rp),
                 static_cast<std::uint32_t>(tiles), static_cast<std::uint32_t>(chunks));
    ChunkSumPush sp{M, N, static_cast<int>(chunks), ldo, o_col};
    ctx.dispatch("chunk_sum", {buf(part), buf(out)}, &sp, sizeof(sp),
                 cdiv(static_cast<std::int64_t>(M) * N / 4, 64));
    return;
  }
  std::int64_t chunks = 1;
  while (chunks < 64 && row_groups * chunks < 144 && K / (chunks * 2) >= 128) chunks *= 2;
  const int chunk = static_cast<int>(((K + chunks - 1) / chunks + 31) / 32 * 32);
  chunks = (K + chunk - 1) / chunk;
  SkinnyPush pc{M, N, K, lda, a_k0, half ? 1 : 0, ldb, b_k0, trans_b ? 1 : 0, pair ? 1 : 0,
                alpha, chunk, ldo, o_col};
  if (chunks == 1) {
    ctx.dispatch("lora_skinny", {buf(a), buf(b), buf(out)}, &pc, sizeof(pc), cdiv(M, 64), 1);
    return;
  }
  Tensor part = make_tensor(out.context_ptr(), {chunks, static_cast<std::int64_t>(M) * N},
                            DType::Float32, false);
  pc.ldo = N;
  pc.o_col = 0;
  ctx.dispatch("lora_skinny", {buf(a), buf(b), buf(part)}, &pc, sizeof(pc), cdiv(M, 64),
               static_cast<std::uint32_t>(chunks));
  if (N % 4 != 0) fail("skinny: split-K needs a column count divisible by 4");
  ChunkSumPush sp{M, N, static_cast<int>(chunks), ldo, o_col};
  ctx.dispatch("chunk_sum", {buf(part), buf(out)}, &sp, sizeof(sp),
               cdiv(static_cast<std::int64_t>(M) * N / 4, 64));
}

void QwenLayer::run(const Tensor& h, const RowLayout& lay, Acts& s, bool keep_gu, Tensor* out) {
  const std::shared_ptr<Context> cp = h.context_ptr();
  Context& ctx = *cp;
  const int M = lay.M, H = hidden_, F = ffn_, R = rank_;
  const std::uint32_t nb = cdiv(M, 64);
  const int hq = heads_ * hd_, hkv = kv_heads_ * hd_, nqkv = hq + 2 * hkv;

  if (!s.h_mid.valid()) {  // else stored (store level 3)
    // n = rmsnorm(h) as the fp16 GEMM operand.
    s.n16 = f16(cp, M, H);
    s.rstd1 = make_tensor(cp, {M}, DType::Float32, false);
    RmsPush rp{M, H, eps_};
    ctx.dispatch("rmsnorm_f16", {buf(h), buf(w_.ln1), buf(s.n16), buf(s.rstd1)}, &rp, sizeof(rp),
                 static_cast<std::uint32_t>(M));
    // q|k|v = n Wqkv^T + b + scale * (n A^T) B^T per projection.
    if (!s.ax_qkv.valid()) {
      s.ax_qkv = f32(cp, M, 3 * R);
      skinny(s.ax_qkv, 3 * R, 0, s.n16, H, 0, transposed(0, w_.a_qkv), 3 * R, 0, false, false, M,
             3 * R, H, 1.0f);
    }
    Tensor qkv32 = f32(cp, M, nqkv);
    {
      GemmPush pc;
      pc.M = M;
      pc.N = nqkv;
      pc.K = H;
      pc.transB = 1;
      pc.has_bias = 1;
      pc.R = R;
      pc.lscale = scale_;
      pc.ls_n = R;
      pc.ls_r = 1;
      pc.ldx = 3 * R;
      pc.lmode = 1;
      pc.seg1 = hq;
      pc.seg2 = hq + hkv;
      gemm(0, ctx, s.n16, w_.w_qkv, &qkv32, &w_.b_qkv, s.ax_qkv, w_.b_qkv_lora, nullptr, nullptr,
           nullptr, pc);
    }
    // RoPE on q and k; q|k|v as fp16, the attention kernels' operand.
    s.qkv = f16(cp, M, nqkv);
    const int all_heads = heads_ + 2 * kv_heads_;
    RopeF16Push rope{M, heads_ + kv_heads_, all_heads, nqkv, lay.pos_off, theta_};
    ctx.dispatch("rope_f16", {buf(qkv32), buf(lay.data), buf(s.qkv)}, &rope, sizeof(rope),
                 cdiv(static_cast<std::int64_t>(M) * all_heads * 32, 256));
    qkv32 = Tensor();
    // Attention -> fp16 output (the o_proj operand) and row log-sum-exp.
    s.att16 = f16(cp, M, hq);
    s.lse = make_tensor(cp, {static_cast<std::int64_t>(heads_) * M}, DType::Float32, false);
    AttnPush ap{M, heads_, heads_ / kv_heads_, nqkv, hq, hq + hkv,
                1.0f / std::sqrt(static_cast<float>(hd_)), lay.kend_off, lay.qptr_off, lay.qlist_off};
    ctx.dispatch("attn_fwd2", {buf(s.qkv), buf(lay.data), buf(s.att16), buf(s.lse)}, &ap,
                 sizeof(ap), nb, static_cast<std::uint32_t>(heads_));
    // h_mid = h + o_proj(att).
    if (!s.ax_o.valid()) {
      s.ax_o = f32(cp, M, R);
      skinny(s.ax_o, R, 0, s.att16, hq, 0, transposed(1, w_.a_o), R, 0, false, false, M, R, hq,
             1.0f);
    }
    s.h_mid = f32(cp, M, H);
    {
      GemmPush pc;
      pc.M = M;
      pc.N = H;
      pc.K = hq;
      pc.transB = 1;
      pc.R = R;
      pc.lscale = scale_;
      pc.ls_n = R;
      pc.ls_r = 1;
      pc.ldx = R;
      pc.has_res = 1;
      gemm(0, ctx, s.att16, w_.w_o, &s.h_mid, nullptr, s.ax_o, w_.b_o, &h, nullptr, nullptr, pc);
    }
  }
  // f = silu(gate) * up, gate/up from one interleaved GEMM.
  if (!s.n2_16.valid()) {
    s.n2_16 = f16(cp, M, H);
    s.rstd2 = make_tensor(cp, {M}, DType::Float32, false);
    RmsPush rp{M, H, eps_};
    ctx.dispatch("rmsnorm_f16", {buf(s.h_mid), buf(w_.ln2), buf(s.n2_16), buf(s.rstd2)}, &rp,
                 sizeof(rp), static_cast<std::uint32_t>(M));
  }
  if (!s.ax_gu.valid()) {
    s.ax_gu = f32(cp, M, 2 * R);
    skinny(s.ax_gu, 2 * R, 0, s.n2_16, H, 0, transposed(2, w_.a_gu), 2 * R, 0, false, false, M,
           2 * R, H, 1.0f);
  }
  s.f16 = f16(cp, M, F);
  if (s.gu16.valid()) {
    NPush np{M * F / 2};
    ctx.dispatch("silu_gu", {buf(s.gu16), buf(s.f16)}, &np, sizeof(np), cdiv(cdiv(np.n, 4), 256));
  } else {
    if (keep_gu) s.gu16 = f16(cp, M, 2 * F);
    GemmPush pc;
    pc.M = M;
    pc.N = 2 * F;
    pc.K = H;
    pc.transB = 1;
    pc.R = R;
    pc.lscale = scale_;
    pc.ls_n = R;
    pc.ls_r = 1;
    pc.ldx = 2 * R;
    pc.lmode = 2;
    pc.store_gu = keep_gu ? 1 : 0;
    gemm(1, ctx, s.n2_16, w_.w_gu, nullptr, nullptr, s.ax_gu, w_.b_gu, nullptr,
         keep_gu ? &s.gu16 : nullptr, &s.f16, pc);
  }
  if (!s.ax_d.valid()) {
    s.ax_d = f32(cp, M, R);
    skinny(s.ax_d, R, 0, s.f16, F, 0, transposed(3, w_.a_d), R, 0, false, false, M, R, F, 1.0f);
  }
  if (out) {
    *out = f32(cp, M, H);
    GemmPush pc;
    pc.M = M;
    pc.N = H;
    pc.K = F;
    pc.transB = 1;
    pc.R = R;
    pc.lscale = scale_;
    pc.ls_n = R;
    pc.ls_r = 1;
    pc.ldx = R;
    pc.has_res = 1;
    gemm(0, ctx, s.f16, w_.w_d, out, nullptr, s.ax_d, w_.b_d, &s.h_mid, nullptr, nullptr, pc);
  }
}

namespace {

void check_layout(const Tensor& h, int hidden, const RowLayout& lay, const char* what) {
  if (h.dtype() != DType::Float32 || h.shape().size() != 2 || h.shape()[1] != hidden ||
      h.shape()[0] != lay.M || lay.M <= 0)
    fail(std::string(what) + ": input must be fp32 [M, hidden] with M the layout's rows");
  if (!lay.data.valid() || lay.data.dtype() != DType::Int32)
    fail(std::string(what) + ": layout data must be an int32 tensor");
}

}  // namespace

Tensor QwenLayer::forward(const Tensor& h, const RowLayout& lay, int store) {
  check_layout(h, hidden_, lay, "QwenLayer::forward");
  Acts s;
  Tensor out;
  run(h, lay, s, store >= 2, &out);
  stored_ = Acts();
  if (store >= 1) {
    stored_.ax_qkv = s.ax_qkv;
    stored_.ax_o = s.ax_o;
    stored_.ax_gu = s.ax_gu;
    stored_.ax_d = s.ax_d;
  }
  if (store >= 2) stored_.gu16 = s.gu16;
  if (store >= 3) {
    stored_.n16 = s.n16;
    stored_.rstd1 = s.rstd1;
    stored_.qkv = s.qkv;
    stored_.att16 = s.att16;
    stored_.lse = s.lse;
    stored_.h_mid = s.h_mid;
    stored_.n2_16 = s.n2_16;
    stored_.rstd2 = s.rstd2;
  }
  return out;
}

Tensor QwenLayer::forward_kv(const Tensor& h, const Tensor& kc, const Tensor& vc, int pos0) const {
  if (h.dtype() != DType::Float32 || h.shape().size() != 2 || h.shape()[1] != hidden_ ||
      h.shape()[0] <= 0)
    fail("QwenLayer::forward_kv: input must be fp32 [T, hidden]");
  const int T = static_cast<int>(h.shape()[0]);
  const int H = hidden_, F = ffn_, R = rank_;
  const int hq = heads_ * hd_, hkv = kv_heads_ * hd_, nqkv = hq + 2 * hkv;
  const std::shared_ptr<Context> cp = h.context_ptr();
  Context& ctx = *cp;
  const bool has_lora = (scale_ != 0.0f && R > 0);

  Tensor xn = rms_norm(h, w_.ln1, eps_);
  Tensor qkv = matmul_gguf(xn, w_.w_qkv, nqkv, H, 1, &w_.b_qkv);
  Tensor q = f32(cp, T, hq);
  Tensor k = f32(cp, T, hkv);
  Tensor v = f32(cp, T, hkv);
  struct SplitPush {
    int T, hq, hkv;
  } spc{T, hq, hkv};
  ctx.dispatch("split_qkv_f32", {buf(qkv), buf(q), buf(k), buf(v)}, &spc, sizeof(spc),
               cdiv(static_cast<std::int64_t>(T) * nqkv, 256), 1u, 1u,
               (1u << 1) | (1u << 2) | (1u << 3));

  if (has_lora) {
    Tensor aqkv = w_.a_qkv.detached();
    Tensor bqkv = w_.b_qkv_lora.detached();
    Tensor ax_q = matmul(xn, slice_rows(aqkv, 0, R), false, true);
    q = lora_add(q, ax_q, slice_rows(bqkv, 0, hq), scale_);
    Tensor ax_k = matmul(xn, slice_rows(aqkv, R, R), false, true);
    k = lora_add(k, ax_k, slice_rows(bqkv, hq, hkv), scale_);
    Tensor ax_v = matmul(xn, slice_rows(aqkv, 2 * R, R), false, true);
    v = lora_add(v, ax_v, slice_rows(bqkv, hq + hkv, hkv), scale_);
  }

  rope_pos_(q, heads_, hd_, pos0, theta_, 0);
  rope_pos_(k, kv_heads_, hd_, pos0, theta_, 0);
  kv_cache_write_(k, v, kc, vc, pos0);
  Tensor att = attn_kv(q, kc, vc, heads_, kv_heads_, hd_, pos0,
                       1.0f / std::sqrt(static_cast<float>(hd_)));

  Tensor wo = matmul_gguf(att, w_.w_o, H, hq, 1, nullptr);
  if (has_lora) {
    Tensor ax_o = matmul(att, w_.a_o.detached(), false, true);
    wo = lora_add(wo, ax_o, w_.b_o.detached(), scale_);
  }
  Tensor h_mid = add(h, wo);

  Tensor xn2 = rms_norm(h_mid, w_.ln2, eps_);
  Tensor gu = matmul_gguf(xn2, w_.w_gu, 2 * F, H, 1, nullptr);
  Tensor ax_gu = has_lora ? matmul(xn2, w_.a_gu.detached(), false, true) : Tensor();
  Tensor f = f32(cp, T, F);
  struct SiluGuPush {
    int T, F_dim, R;
    float scale;
  } sgpc{T, F, has_lora ? R : 0, has_lora ? scale_ : 0.0f};
  const Buffer* ax_buf = ax_gu.valid() ? buf(ax_gu) : buf(gu);
  ctx.dispatch("silu_gu_f32", {buf(gu), ax_buf, buf(w_.b_gu), buf(f)}, &sgpc, sizeof(sgpc),
               cdiv(static_cast<std::int64_t>(T) * F, 256), 1u, 1u, 1u << 3);

  Tensor dn = matmul_gguf(f, w_.w_d, H, F, 1, nullptr);
  if (has_lora) {
    Tensor ax_d = matmul(f, w_.a_d.detached(), false, true);
    dn = lora_add(dn, ax_d, w_.b_d.detached(), scale_);
  }
  return add(h_mid, dn);
}

Tensor QwenLayer::backward(const Tensor& h, const Tensor& dh_out, const RowLayout& lay,
                           bool need_dx) {
  check_layout(h, hidden_, lay, "QwenLayer::backward");
  if (h.shape() != dh_out.shape() || dh_out.dtype() != DType::Float32)
    fail("QwenLayer::backward: gradient shape mismatch");
  const std::shared_ptr<Context> cp = h.context_ptr();
  Context& ctx = *cp;
  const int M = lay.M, H = hidden_, F = ffn_, R = rank_;
  const std::uint32_t nb = cdiv(M, 64);
  const int hq = heads_ * hd_, hkv = kv_heads_ * hd_, nqkv = hq + 2 * hkv;
  const float gs = detail::grad_scale();
  const float sc = scale_;

  Acts s = stored_;
  stored_ = Acts();
  run(h, lay, s, /*keep_gu=*/true, nullptr);

  // ---- down: dh_out -> d(gate, up) through silu, fused in the GEMM epilogue.
  Tensor dax_d = f32(cp, M, R);
  skinny(dax_d, R, 0, dh_out, H, 0, w_.b_d, R, 0, false, false, M, R, H, sc);
  Tensor dgu16 = f16(cp, M, 2 * F);
  {
    Tensor dh16 = detail::cast_to_f16(dh_out, gs);
    GemmPush pc;
    pc.M = M;
    pc.N = F;
    pc.K = H;
    pc.alpha = 1.0f / gs;
    pc.R = R;
    pc.ls_n = 1;
    pc.ls_r = F;
    pc.ldx = R;
    pc.oscale = gs;
    gemm(2, ctx, dh16, w_.w_d, nullptr, nullptr, dax_d, w_.a_d, nullptr, &s.gu16, &dgu16, pc);
  }
  detail::lora_weight_grad_acc(w_.a_d, s.f16, dax_d, M, F, F, R, R, 1.0f, 1, F, {R, F});
  detail::lora_weight_grad_acc(w_.b_d, dh_out, s.ax_d, M, H, H, R, R, sc, R, 1, {H, R});
  s.f16 = Tensor();
  s.gu16 = Tensor();

  // ---- gate/up: d(gate, up) -> dn2.
  Tensor dax_gu = f32(cp, M, 2 * R);
  skinny(dax_gu, 2 * R, 0, dgu16, 2 * F, 0, w_.b_gu, R, 0, false, true, M, 2 * R, 2 * F, sc / gs);
  Tensor dn2 = f32(cp, M, H);
  {
    GemmPush pc;
    pc.M = M;
    pc.N = H;
    pc.K = 2 * F;
    pc.alpha = 1.0f / gs;
    pc.R = 2 * R;
    pc.ls_n = 1;
    pc.ls_r = H;
    pc.ldx = 2 * R;
    gemm(0, ctx, dgu16, w_.w_gu, &dn2, nullptr, dax_gu, w_.a_gu, nullptr, nullptr, nullptr, pc);
  }
  detail::lora_weight_grad_acc(w_.a_gu, s.n2_16, dax_gu, M, H, H, 2 * R, 2 * R, 1.0f, 1, H,
                               {2 * R, H});
  detail::lora_weight_grad_acc(w_.b_gu, dgu16, s.ax_gu, M, 2 * F, 2 * F, R, 2 * R, sc / gs, R, 1,
                               {2 * F, R}, /*pair=*/1);
  dgu16 = Tensor();
  Tensor dh_mid = f32(cp, M, H);
  {
    RowsColsPush rc{M, H};
    ctx.dispatch("rmsnorm_bwd_res",
                 {buf(s.h_mid), buf(w_.ln2), buf(s.rstd2), buf(dn2), buf(dh_out), buf(dh_mid)},
                 &rc, sizeof(rc), static_cast<std::uint32_t>(M));
  }
  dn2 = Tensor();

  // ---- o_proj: dh_mid -> d(attention output).
  Tensor dax_o = f32(cp, M, R);
  skinny(dax_o, R, 0, dh_mid, H, 0, w_.b_o, R, 0, false, false, M, R, H, sc);
  Tensor datt = f32(cp, M, hq);
  {
    Tensor dhm16 = detail::cast_to_f16(dh_mid, gs);
    GemmPush pc;
    pc.M = M;
    pc.N = hq;
    pc.K = H;
    pc.alpha = 1.0f / gs;
    pc.R = R;
    pc.ls_n = 1;
    pc.ls_r = hq;
    pc.ldx = R;
    gemm(0, ctx, dhm16, w_.w_o, &datt, nullptr, dax_o, w_.a_o, nullptr, nullptr, nullptr, pc);
  }
  detail::lora_weight_grad_acc(w_.a_o, s.att16, dax_o, M, hq, hq, R, R, 1.0f, 1, hq, {R, hq});
  detail::lora_weight_grad_acc(w_.b_o, dh_mid, s.ax_o, M, H, H, R, R, sc, R, 1, {H, R});

  // ---- attention: d(att) -> d(q|k|v), then undo the rotary embedding.
  // attn_bwd_qs computes P and dS once per block pair (dQ on the way) and
  // stores them; attn_bwd_kv2 builds dK, dV from the stored blocks. dO goes
  // in as fp16 scaled by gs (the kernels divide it back out).
  Tensor dqkv = f32(cp, M, nqkv);
  {
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd_));
    Tensor dval = make_tensor(cp, {static_cast<std::int64_t>(heads_) * M}, DType::Float32, false);
    Tensor do16 = f16(cp, M, hq);
    AttnD2Push dp{M, heads_, gs};
    ctx.dispatch("attn_bwd_d2", {buf(datt), buf(s.att16), buf(dval), buf(do16)}, &dp, sizeof(dp),
                 cdiv(static_cast<std::int64_t>(M) * heads_ * 16, 256));
    const int npairs = static_cast<int>(static_cast<std::int64_t>(lay.data.numel()) - lay.klist_off);
    Tensor pds = make_tensor(cp, {static_cast<std::int64_t>(heads_) * npairs * 2 * 4096},
                             DType::Float16, false);
    AttnQsPush qp{M, heads_, heads_ / kv_heads_, nqkv, hq, hq + hkv, scale, lay.kend_off,
                  lay.qptr_off, lay.qlist_off, lay.kptr_off, npairs, scale / gs, nqkv};
    ctx.dispatch("attn_bwd_qs",
                 {buf(s.qkv), buf(do16), buf(s.lse), buf(dval), buf(lay.data), buf(dqkv), buf(pds)},
                 &qp, sizeof(qp), nb, static_cast<std::uint32_t>(heads_));
    Tensor dkh = f32(cp, M, hq);
    Tensor dvh = f32(cp, M, hq);
    AttnKv2Push kp{M, heads_, nqkv, lay.kptr_off, lay.klist_off, npairs, scale / gs, 1.0f / gs};
    ctx.dispatch("attn_bwd_kv2", {buf(s.qkv), buf(do16), buf(pds), buf(lay.data), buf(dkh), buf(dvh)},
                 &kp, sizeof(kp), nb, static_cast<std::uint32_t>(heads_));
    const int G = kv_heads_;
    GqaPush gk{M, heads_, heads_ / kv_heads_, nqkv, hq};
    ctx.dispatch("gqa_sum", {buf(dkh), buf(dqkv)}, &gk, sizeof(gk),
                 cdiv(static_cast<std::int64_t>(M) * G * 32, 256));
    GqaPush gv{M, heads_, heads_ / kv_heads_, nqkv, hq + hkv};
    ctx.dispatch("gqa_sum", {buf(dvh), buf(dqkv)}, &gv, sizeof(gv),
                 cdiv(static_cast<std::int64_t>(M) * G * 32, 256));
  }
  datt = Tensor();
  {
    RopePush rope{M, heads_ + kv_heads_, hd_, nqkv, lay.pos_off, theta_, -1.0f};
    ctx.dispatch("rope_inplace", {buf(dqkv), buf(lay.data)}, &rope, sizeof(rope),
                 cdiv(static_cast<std::int64_t>(M) * (heads_ + kv_heads_) * (hd_ / 2), 256));
  }

  // ---- q/k/v projections.
  Tensor dax_qkv = f32(cp, M, 3 * R);
  skinny(dax_qkv, 3 * R, 0, dqkv, nqkv, 0, w_.b_qkv_lora, R, 0, false, false, M, R, hq, sc);
  skinny(dax_qkv, 3 * R, R, dqkv, nqkv, hq, w_.b_qkv_lora, R, hq, false, false, M, R, hkv, sc);
  skinny(dax_qkv, 3 * R, 2 * R, dqkv, nqkv, hq + hkv, w_.b_qkv_lora, R, hq + hkv, false, false, M,
         R, hkv, sc);
  detail::lora_weight_grad_acc(w_.a_qkv, s.n16, dax_qkv, M, H, H, 3 * R, 3 * R, 1.0f, 1, H,
                               {3 * R, H});
  detail::lora_weight_grad_acc(w_.b_qkv_lora, dqkv, s.ax_qkv, M, nqkv, nqkv, R, 3 * R, sc, R, 1,
                               {nqkv, R}, 0, hq, hq + hkv);
  if (!need_dx) return Tensor();
  Tensor dn = f32(cp, M, H);
  {
    Tensor dqkv16 = detail::cast_to_f16(dqkv, gs);
    GemmPush pc;
    pc.M = M;
    pc.N = H;
    pc.K = nqkv;
    pc.alpha = 1.0f / gs;
    pc.R = 3 * R;
    pc.ls_n = 1;
    pc.ls_r = H;
    pc.ldx = 3 * R;
    gemm(0, ctx, dqkv16, w_.w_qkv, &dn, nullptr, dax_qkv, w_.a_qkv, nullptr, nullptr, nullptr, pc);
  }
  Tensor dh = f32(cp, M, H);
  RowsColsPush rc{M, H};
  ctx.dispatch("rmsnorm_bwd_res", {buf(h), buf(w_.ln1), buf(s.rstd1), buf(dn), buf(dh_mid), buf(dh)},
               &rc, sizeof(rc), static_cast<std::uint32_t>(M));
  return dh;
}

}  // namespace owl
