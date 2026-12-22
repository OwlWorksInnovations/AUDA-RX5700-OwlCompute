#pragma once

#include <stdint.h>

#if defined(_WIN32)
#if defined(OWLCOMPUTE_BUILD)
#define OWL_API __declspec(dllexport)
#else
#define OWL_API __declspec(dllimport)
#endif
#else
#define OWL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OwlContext OwlContext;
typedef struct OwlTensor OwlTensor;

enum OwlDType {
  OWL_FLOAT32 = 0,
  OWL_INT32 = 1,
  OWL_FLOAT16 = 2,
  OWL_INT8 = 3,
};

OWL_API const char* owl_version(void);
OWL_API const char* owl_last_error(void);

OWL_API OwlContext* owl_context_create(void);
OWL_API void owl_context_destroy(OwlContext* ctx);
OWL_API const char* owl_device_name(OwlContext* ctx);
OWL_API const char* owl_device_uuid(OwlContext* ctx);
OWL_API int owl_context_flush(OwlContext* ctx);
// Submit recorded work without waiting (see Context::submit).
OWL_API int owl_context_submit(OwlContext* ctx);
// Device memory held in blocks (live + pooled) and the pooled part, in bytes.
OWL_API int owl_context_memory(OwlContext* ctx, uint64_t* allocated, uint64_t* pooled);
// Finish recorded work and hand pooled buffers back to the driver until at most keep_bytes are pooled.
OWL_API int owl_context_trim(OwlContext* ctx, uint64_t keep_bytes);
// Clear the per-kernel profile (OWL_PROFILE) collected so far.
OWL_API int owl_context_reset_profile(OwlContext* ctx);
// Debug/benchmark hook: dispatch an embedded shader by name on n tensors
// (bindings 0..n-1) with raw push constants. No checks beyond buffer validity.
OWL_API int owl_debug_dispatch(OwlContext* ctx, const char* shader, OwlTensor** ts, int n,
                               const void* push, int push_size, uint32_t gx, uint32_t gy,
                               uint32_t gz);
OWL_API double owl_last_gpu_ms(OwlContext* ctx);

OWL_API OwlTensor* owl_tensor_create(OwlContext* ctx, const int64_t* shape, int ndim,
                                     int dtype, int requires_grad);
OWL_API OwlTensor* owl_tensor_from_host(OwlContext* ctx, const int64_t* shape, int ndim,
                                        int dtype, const void* data, int requires_grad);
OWL_API OwlTensor* owl_tensor_zeros(OwlContext* ctx, const int64_t* shape, int ndim, int dtype,
                                    int requires_grad);
OWL_API void owl_tensor_destroy(OwlTensor* t);
OWL_API int owl_tensor_ndim(const OwlTensor* t);
OWL_API int owl_tensor_shape(const OwlTensor* t, int64_t* out, int max_dims);
OWL_API int64_t owl_tensor_numel(const OwlTensor* t);
OWL_API int owl_tensor_dtype(const OwlTensor* t);
OWL_API int owl_tensor_requires_grad(const OwlTensor* t);
OWL_API int owl_tensor_upload(OwlTensor* t, const void* data, uint64_t bytes);
OWL_API int owl_tensor_download(const OwlTensor* t, void* data, uint64_t bytes);
OWL_API int owl_tensor_zero_grad(OwlTensor* t);
OWL_API int owl_tensor_backward(OwlTensor* t);
// Backward from t with an explicit upstream gradient (same shape as t).
OWL_API int owl_tensor_backward_seed(OwlTensor* t, OwlTensor* seed);
// New tensor sharing t's storage with no autograd history (a fresh leaf).
OWL_API OwlTensor* owl_tensor_detach(OwlTensor* t, int requires_grad);
OWL_API OwlTensor* owl_tensor_grad(OwlTensor* t);
OWL_API int owl_tensor_fill(OwlTensor* t, float value);

OWL_API OwlTensor* owl_matmul(OwlTensor* a, OwlTensor* b, int trans_a, int trans_b);
OWL_API OwlTensor* owl_bias_add(OwlTensor* x, OwlTensor* bias);
OWL_API OwlTensor* owl_bias_relu(OwlTensor* x, OwlTensor* bias);
OWL_API OwlTensor* owl_relu(OwlTensor* x);
OWL_API OwlTensor* owl_sum_rows(OwlTensor* x);
OWL_API OwlTensor* owl_add(OwlTensor* a, OwlTensor* b);
OWL_API OwlTensor* owl_mul(OwlTensor* a, OwlTensor* b);
OWL_API OwlTensor* owl_scale(OwlTensor* x, float factor);
OWL_API OwlTensor* owl_bmm(OwlTensor* a, OwlTensor* b, int trans_b);
OWL_API OwlTensor* owl_softmax(OwlTensor* x, int causal, int seq, float scale);
OWL_API OwlTensor* owl_layer_norm(OwlTensor* x, OwlTensor* gamma, OwlTensor* beta, float eps);
OWL_API OwlTensor* owl_gelu(OwlTensor* x);
OWL_API OwlTensor* owl_reshape(OwlTensor* x, const int64_t* shape, int ndim);
OWL_API OwlTensor* owl_cast(OwlTensor* x, int dtype);

/* Matmul kernel and precision selection (process-wide). Return 0 on success.
 * variant: "auto", "tiled16", "reg32", "reg64", "reg128".
 * precision: "fp32", "fp16", "fp16p", "fp16p128" (see README, mixed precision).
 * The getters return a pointer valid until the next call to the same getter. */
OWL_API int owl_set_matmul_variant(const char* name);
OWL_API const char* owl_matmul_variant(void);
OWL_API int owl_set_matmul_precision(const char* name);
OWL_API const char* owl_matmul_precision(void);
OWL_API int owl_set_fp16_grad_scale(float scale);
/* FP16 weight cache for mixed precision (default on). */
OWL_API int owl_set_fp16_weight_cache(int enabled);
OWL_API OwlTensor* owl_matmul_q8(OwlTensor* a, OwlTensor* wq, OwlTensor* scales);
OWL_API int owl_tensor_set_requires_grad(OwlTensor* t, int requires_grad);
OWL_API OwlTensor* owl_cross_entropy(OwlTensor* logits, OwlTensor* labels, OwlTensor** dlogits);
OWL_API OwlTensor* owl_cross_entropy_masked(OwlTensor* logits, OwlTensor* labels, int valid_count);
OWL_API OwlTensor* owl_rms_norm(OwlTensor* x, OwlTensor* gamma, float eps);
OWL_API OwlTensor* owl_rope(OwlTensor* x, int heads, int head_dim, int seq, float theta);
OWL_API OwlTensor* owl_silu_mul(OwlTensor* g, OwlTensor* u);
OWL_API OwlTensor* owl_heads_split(OwlTensor* x, int batch, int seq, int heads, int head_dim, int rep);
OWL_API OwlTensor* owl_heads_merge(OwlTensor* x, int batch, int seq, int heads, int head_dim);
// flags bit 0: skip the output GEMM (graph only, see owl::lora_linear).
OWL_API OwlTensor* owl_lora_linear(OwlTensor* x, OwlTensor* w16, OwlTensor* bias, OwlTensor* a,
                                   OwlTensor* b, float scale, int flags);
OWL_API OwlTensor* owl_slice_rows(OwlTensor* x, int64_t start, int64_t count);
OWL_API OwlTensor* owl_gather_rows(OwlTensor* x, OwlTensor* idx);

// Fused Qwen2 decoder layer with LoRA (owl/qwen_layer.hpp). tensors (15):
// ln1, ln2, w_qkv, b_qkv, w_o, w_gu, w_d, a_qkv, b_qkv_lora, a_o, b_o, a_gu,
// b_gu, a_d, b_d. The layer keeps references to them.
typedef struct OwlQwenLayer OwlQwenLayer;
OWL_API OwlQwenLayer* owl_qlayer_create(int hidden, int ffn, int heads, int kv_heads, float eps,
                                        float theta, float lora_scale, OwlTensor* const* tensors);
OWL_API void owl_qlayer_destroy(OwlQwenLayer* layer);
// Row layout (owl::RowLayout): an int32 tensor plus 7 ints: M, pos_off,
// kend_off, qptr_off, qlist_off, kptr_off, klist_off.
// store: activations kept for backward (owl::QwenLayer::forward levels 0-3).
OWL_API OwlTensor* owl_qlayer_forward(OwlQwenLayer* layer, OwlTensor* h, OwlTensor* layout,
                                      const int* offsets, int store);
OWL_API OwlTensor* owl_qlayer_forward_kv(OwlQwenLayer* layer, OwlTensor* h, OwlTensor* k_cache,
                                         OwlTensor* v_cache, int pos0);
// Accumulates the LoRA gradients into the parameters; *dx receives d(input)
// when need_dx (else NULL). Returns 0 on success.
OWL_API int owl_qlayer_backward(OwlQwenLayer* layer, OwlTensor* h, OwlTensor* dh_out,
                                OwlTensor* layout, const int* offsets, int need_dx,
                                OwlTensor** dx);
OWL_API int owl_qlayer_drop(OwlQwenLayer* layer);
OWL_API OwlTensor* owl_embedding(OwlTensor* table, OwlTensor* ids);
OWL_API OwlTensor* owl_lora_add(OwlTensor* y, OwlTensor* ax, OwlTensor* b, float scale);
OWL_API int owl_sgd_step(OwlTensor* param, OwlTensor* grad, float lr, float weight_decay);
OWL_API int owl_adam_step(OwlTensor* param, OwlTensor* grad, OwlTensor* m, OwlTensor* v,
                          int step, float lr, float beta1, float beta2, float eps,
                          float weight_decay, float gscale);
// Sum of squares over n float32 tensors, written to *out.
OWL_API int owl_sum_squares(OwlTensor** ts, int n, float* out);

// GGUF quantized matmul & KV-cache ops.
OWL_API OwlTensor* owl_matmul_gguf(OwlTensor* a, OwlTensor* w, int64_t N, int64_t K, int ggml_type,
                                   OwlTensor* bias);
OWL_API int owl_rope_pos(OwlTensor* x, int heads, int head_dim, int pos0, float theta, int mode,
                         int rot_dim);
OWL_API OwlTensor* owl_conv1d_silu(OwlTensor* x, OwlTensor* w, OwlTensor* state);
OWL_API OwlTensor* owl_deltanet(OwlTensor* qkv, OwlTensor* alpha, OwlTensor* beta,
                                OwlTensor* a_param, OwlTensor* dt_bias, OwlTensor* state, int nk,
                                int nv);
OWL_API OwlTensor* owl_qgate_split(OwlTensor* qg, int heads, int head_dim, OwlTensor** gate_out);
OWL_API int owl_gated_rmsnorm(OwlTensor* x, OwlTensor* z, OwlTensor* w, float eps);
OWL_API int owl_sigmoid_mul(OwlTensor* x, OwlTensor* g);
OWL_API int owl_kv_cache_write(OwlTensor* k, OwlTensor* v, OwlTensor* k_cache, OwlTensor* v_cache,
                               int pos0);
OWL_API OwlTensor* owl_attn_kv(OwlTensor* q, OwlTensor* k_cache, OwlTensor* v_cache, int heads,
                               int kv_heads, int head_dim, int pos0, float scale);

// Zero-overhead C++ GGUF single-token greedy decode runner (one command buffer, 4-byte download).
typedef struct OwlGGUFRunner OwlGGUFRunner;
OWL_API OwlGGUFRunner* owl_gguf_runner_create(OwlContext* ctx, int n_layers, int hidden, int ffn,
                                              int heads, int kv_heads, int head_dim, int vocab,
                                              float eps, float theta, int rope_mode,
                                              OwlTensor* emb_w, int emb_type,
                                              OwlTensor* final_norm, OwlTensor* lm_head_w,
                                              int lm_head_type);
OWL_API void owl_gguf_runner_destroy(OwlGGUFRunner* r);
// tensors (14): ln1, ln2, wq, bq(opt), wk, bk(opt), wv, bv(opt), wo, bo(opt),
//               wgate, wup, wdown, k_cache, v_cache (15 tensors total).
// types (7): tq, tk, tv, to, tgate, tup, tdown.
OWL_API int owl_gguf_runner_set_layer(OwlGGUFRunner* r, int idx, OwlTensor* const* tensors,
                                      const int* types);
// slot: 0=wq, 1=wk, 2=wv, 3=wo, 4=wgate, 5=wup, 6=wdown. Passing NULL detaches.
OWL_API int owl_gguf_runner_set_lora(OwlGGUFRunner* r, int layer_idx, int slot, OwlTensor* lora_a,
                                     OwlTensor* lora_b, float scale);
// Runs 1 greedy decode step for token_id at pos0; returns next token id (>=0) or -1 on error.
OWL_API int owl_gguf_decode_greedy(OwlGGUFRunner* r, int token_id, int pos0);
// Runs 1 decode step for token_id at pos0 and writes logits[vocab] to out_logits. Returns 0 on success.
OWL_API int owl_gguf_decode_logits(OwlGGUFRunner* r, int token_id, int pos0, float* out_logits);
// Runs n_tokens GPU-chained greedy decode steps (zero CPU-GPU sync between tokens!).
// Writes n_tokens generated token ids to out_ids[0..n_tokens-1]. Returns 0 on success, -1 on error.
OWL_API int owl_gguf_decode_greedy_batch(OwlGGUFRunner* r, int first_token_id, int pos0,
                                         int n_tokens, int* out_ids);
// Runs T-token GPU prefill starting at pos0 (GPU Q4_K embedding + packed-FP16 GEMMs).
// Writes last-token logits[vocab] to out_logits. Returns 0 on success, -1 on error.
OWL_API int owl_gguf_prefill(OwlGGUFRunner* r, const int* token_ids, int T, int pos0,
                             float* out_logits);
// Run K tokens at pos0 and return K greedy next-token IDs (argmax over logits[0..K-1]).
// If out_argmax_ids is NULL, skips LM head / argmax and only updates KV cache state.
OWL_API int owl_gguf_verify_batch(OwlGGUFRunner* r, const int* token_ids, int K, int pos0,
                                  int* out_argmax_ids);

// Vision / CNN ops (NCHW, batch=1, fp32).
OWL_API OwlTensor* owl_conv2d(OwlTensor* x, OwlTensor* w, OwlTensor* bias, int stride, int pad,
                              int groups, int act);
OWL_API OwlTensor* owl_maxpool2d(OwlTensor* x, int k, int stride, int pad);
OWL_API OwlTensor* owl_upsample2d(OwlTensor* x, int scale);
OWL_API OwlTensor* owl_concat_ch(OwlTensor* a, OwlTensor* b);

// Compiled NHWC FP16 Vision/YOLO graph runner (single-flush GPU execution).
typedef struct OwlVisionRunner OwlVisionRunner;
OWL_API OwlVisionRunner* owl_vision_runner_create(OwlContext* ctx, int in_c, int in_h, int in_w,
                                                  int total_out_floats);
OWL_API void owl_vision_runner_destroy(OwlVisionRunner* r);
// Allocate a device-local NHWC FP16 activation buffer [h, w, c_stride] and return its id (>= 1).
// Buffer 0 is always the converted model input [in_h, in_w, align16(in_c)].
OWL_API int owl_vision_runner_alloc_buf(OwlVisionRunner* r, int h, int w, int c_stride);
OWL_API int owl_vision_runner_add_conv2d(
    OwlVisionRunner* r, int in_buf, int in_off, int in_stride, int out_buf, int out_off,
    int out_stride, int skip_buf, int skip_off, int skip_stride, int h, int w, int c_in, int c_out,
    int kh, int kw, int stride, int pad, int groups, int act, const float* w_f32,
    const float* bias_f32);
OWL_API int owl_vision_runner_add_maxpool2d(OwlVisionRunner* r, int in_buf, int in_off,
                                            int in_stride, int out_buf, int out_off, int out_stride,
                                            int h, int w, int c, int k, int stride, int pad);
OWL_API int owl_vision_runner_add_upsample2d(OwlVisionRunner* r, int in_buf, int in_off,
                                             int in_stride, int out_buf, int out_off,
                                             int out_stride, int h, int w, int c, int scale);
OWL_API int owl_vision_runner_add_copy_slice(OwlVisionRunner* r, int in_buf, int in_off,
                                             int in_stride, int out_buf, int out_off,
                                             int out_stride, int h, int w, int c);
OWL_API int owl_vision_runner_add_add(OwlVisionRunner* r, int a_buf, int a_off, int a_stride,
                                      int b_buf, int b_off, int b_stride, int out_buf, int out_off,
                                      int out_stride, int h, int w, int c);
OWL_API int owl_vision_runner_add_output(OwlVisionRunner* r, int in_buf, int in_off, int in_stride,
                                         int h, int w, int c, int dst_offset);
// Execute the full graph in one GPU submit/flush. If in_nchw is NULL, skips input upload/cast.
// If out_flat is NULL, skips output cast/download (still flushes compute).
OWL_API int owl_vision_runner_run(OwlVisionRunner* r, const float* in_nchw, float* out_flat);

// Qwen3.5 hybrid runner. dims = {n_layers, hidden, ffn, heads, kv_heads, head_dim, rot_dim, vocab,
// nk, nv}; fparams = {eps, rope_theta}.
typedef struct OwlQwen35Runner OwlQwen35Runner;
OWL_API OwlQwen35Runner* owl_qwen35_runner_create(OwlContext* ctx, const int* dims, const float* fparams,
                                                  OwlTensor* emb_w, int emb_type, OwlTensor* final_norm,
                                                  OwlTensor* lm_head_w, int lm_head_type);
OWL_API void owl_qwen35_runner_destroy(OwlQwen35Runner* r);
OWL_API int owl_qwen35_runner_set_layer(OwlQwen35Runner* r, int idx, int is_attn,
                                        OwlTensor* const* tensors, const int* types);
// slot: 0=wq/wqkv, 1=wk/wz, 2=wv, 3=wo/wout, 4=wgate, 5=wup, 6=wdown. Passing NULL detaches.
OWL_API int owl_qwen35_runner_set_lora(OwlQwen35Runner* r, int layer_idx, int slot,
                                       OwlTensor* lora_a, OwlTensor* lora_b, float scale);
OWL_API int owl_qwen35_reset_state(OwlQwen35Runner* r);
OWL_API int owl_qwen35_decode_greedy_batch(OwlQwen35Runner* r, int first_token_id, int pos0,
                                           int n_tokens, int* out_ids);
OWL_API int owl_qwen35_decode_logits(OwlQwen35Runner* r, int token_id, int pos0, float* out_logits);
OWL_API int owl_qwen35_prefill(OwlQwen35Runner* r, const int* token_ids, int T, int pos0,
                               float* out_logits);
// Snapshot / restore DeltaNet conv+SSM recurrent state for lossless speculative verification rollback.
OWL_API int owl_qwen35_snapshot_state(OwlQwen35Runner* r);
OWL_API int owl_qwen35_restore_state(OwlQwen35Runner* r);
// Run K tokens at pos0 and return K greedy next-token IDs (or skip LM head if out_argmax_ids == NULL).
OWL_API int owl_qwen35_verify_batch(OwlQwen35Runner* r, const int* token_ids, int K, int pos0,
                                    int* out_argmax_ids);

#ifdef __cplusplus
}
#endif
