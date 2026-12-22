cmake_minimum_required(VERSION 3.25)
project(OwlCompute LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /Zc:__cplusplus)
  add_compile_options($<$<CONFIG:Release>:/O2> $<$<CONFIG:RelWithDebInfo>:/O2>)
  add_compile_options($<$<CONFIG:Debug>:/Od>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(Vulkan REQUIRED)

set(OWL_SHADER_DIR "${CMAKE_SOURCE_DIR}/shaders")
set(OWL_SPV_DIR "${CMAKE_BINARY_DIR}/shaders")
set(OWL_GEN_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${OWL_SPV_DIR}" "${OWL_GEN_DIR}")

if(DEFINED ENV{VULKAN_SDK})
  set(OWL_GLSLC "$ENV{VULKAN_SDK}/Bin/glslc.exe")
endif()
if(NOT EXISTS "${OWL_GLSLC}")
  find_program(OWL_GLSLC glslc REQUIRED)
endif()

set(OWL_SHADERS
  matmul
  matmul_skinny
  matmul_smallk
  rmsnorm
  rmsnorm_backward
  rope
  silu_mul
  silu_mul_backward
  heads_split
  heads_merge
  copy_offset
  gather_rows
  lora_skinny
  chunk_sum
  rmsnorm_f16
  rmsnorm_bwd_res
  rope_inplace
  silu_gu
  attn_fwd2
  attn_bwd_d2
  attn_bwd_qs
  attn_bwd_kv2
  rope_f16
  gqa_sum
  matmul_skinny16
  matmul_f16p128_lora
  matmul_f16p_wide
  embedding_f16
  embedding_f16_slot
  split_qkv_f32
  silu_gu_f32
  matmul_reg32
  matmul_reg64
  matmul_reg128
  matmul_f16
  matmul_f16p
  matmul_f16p128
  bias_add
  bias_relu
  relu
  relu_backward
  softmax_ce
  softmax
  softmax_backward
  sum_rows
  sumsq
  sum_chunks
  transpose_f32
  layernorm
  layernorm_backward
  gelu
  gelu_backward
  bmm
  mul
  mul_scalar
  matmul_q8
  matmul_q4k
  matmul_q4k_v4
  matmul_q4k_f16a
  matmul_q4k_f16a_v4
  matmul_q4k_qkv_f16a
  matmul_q4k_sk
  matmul_q4k_swiglu
  matmul_q4k_swiglu_f16a
  matmul_q4k_swiglu_f16a_v4
  matmul_q6k
  matmul_q6k_sk
  matmul_q6k_wide
  matmul_q6k_wide_f16a
  matmul_q8_0
  matmul_f16_vec
  dequant_q4k_f16
  dequant_q6k_f16
  dequant_q8_0_f16
  rope_pos
  matmul_q5k
  matmul_q5k_f16a_v4
  dequant_q5k_f16
  conv1d_silu
  deltanet
  attn_split256
  attn_reduce256_gate
  gated_rmsnorm
  qgate_split
  q35_attn_prep
  sigmoid_mul
  rope_kv_write
  qk_norm_inplace
  kv_cache_write
  attn_kv
  attn_kv_flash
  attn_kv_split
  attn_kv_reduce
  attn_kv_batch
  attn_kv_batch_split
  attn_kv_batch_reduce
  kv_write_batch
  bias_res_ln_f16
  bias_gelu_f16
  embed_wpe_ln_f16
  repad
  add_rmsnorm
  embedding_q4k
  embedding_q6k
  argmax
  im2col
  dwconv2d
  bias_act_nchw
  maxpool2d
  upsample2d
  concat2
  im2col1d
  im2col1d_tphase
  col2out_tphase
  transpose_bias_2d
  conv1d_group
  mha_bias
  stft_rfft
  pad_nd
  cumsum_scan
  cumsum_add
  where_nd
  reduce_nd
  act_fused
  nd_binary
  nd_copy
  nd_unary
  dwconv2d_nhwc_f16
  maxpool2d_nhwc_f16
  upsample2d_nhwc_f16
  copy_slice_nhwc_f16
  add_nhwc_f16
  nchw_f32_to_nhwc_f16
  nhwc_f16_to_nchw_f32
  lora_vec_a
  lora_vec_b_add
  matmul_q4k_batch
  matmul_q5k_batch
  matmul_q6k_batch
  cast_f32_to_f16
  cast_f16_to_f32
  sgd
  adam
  zero
  fill
  copy
  add
)

set(OWL_SPV_FILES)
foreach(shader ${OWL_SHADERS})
  set(src "${OWL_SHADER_DIR}/${shader}.comp")
  set(spv "${OWL_SPV_DIR}/${shader}.spv")
  add_custom_command(
    OUTPUT "${spv}"
    COMMAND "${OWL_GLSLC}" -O --target-env=vulkan1.2 -o "${spv}" "${src}"
    DEPENDS "${src}"
    COMMENT "glslc ${shader}.comp"
    VERBATIM)
  list(APPEND OWL_SPV_FILES "${spv}")
endforeach()

# Variants compiled from one source with preprocessor defines:
# "<spv name>|<source name>|<define>[,<define>...]".
set(OWL_SHADER_VARIANTS
  "lora_grad16|lora_grad|RB=4"
  "lora_grad48|lora_grad|RB=12"
  "lora_gwh|lora_gw|YH=1"
  "lora_gwf|lora_gw|YH=0"
  "lora_gwph|lora_gw|YH=1,PAIR=1"
  "lora_gwpf|lora_gw|YH=0,PAIR=1"
  "lora_win16h|lora_win|NC=16,AH=1"
  "lora_win32h|lora_win|NC=32,AH=1"
  "lora_win48h|lora_win|NC=48,AH=1"
  "lora_win16f|lora_win|NC=16,AH=0"
  "lora_win32f|lora_win|NC=32,AH=0"
  "lora_win48f|lora_win|NC=48,AH=0"
  "lora_winph|lora_win|NC=32,AH=1,PAIR=1"
  "gemm_ql0n|gemm_ql|EPI=0,TRANSB=0"
  "gemm_ql0t|gemm_ql|EPI=0,TRANSB=1"
  "gemm_ql1n|gemm_ql|EPI=1,TRANSB=0"
  "gemm_ql1t|gemm_ql|EPI=1,TRANSB=1"
  "gemm_ql2n|gemm_ql|EPI=2,TRANSB=0"
  "gemm_ql2t|gemm_ql|EPI=2,TRANSB=1"
  "matmul_f16p32n|matmul_f16p32|TRANSB=0"
  "matmul_f16p32t|matmul_f16p32|TRANSB=1"
  "deltanet_fab|deltanet|FUSED_AB=1"
  "deltanet_f16|deltanet|F16_STATE=1"
  "deltanet_fab_f16|deltanet|FUSED_AB=1,F16_STATE=1"
  "matmul_q5k_f16a|matmul_q5k|F16A=1"
  "conv2d_nhwc_64x64|conv2d_nhwc_f16|BM=64,BN=64,K1X1=0"
  "conv2d_nhwc_64x32|conv2d_nhwc_f16|BM=64,BN=32,K1X1=0"
  "conv2d_nhwc_32x32|conv2d_nhwc_f16|BM=32,BN=32,K1X1=0"
  "conv1x1_nhwc_64x64|conv2d_nhwc_f16|BM=64,BN=64,K1X1=1"
  "conv1x1_nhwc_64x32|conv2d_nhwc_f16|BM=64,BN=32,K1X1=1"
  "conv1x1_nhwc_32x32|conv2d_nhwc_f16|BM=32,BN=32,K1X1=1"
  "mha_bias_flash_f32|mha_bias_flash|FP16_MMA=0"
  "mha_bias_flash_f16|mha_bias_flash|FP16_MMA=1"
  "conv1d_implicit_f32|conv1d_implicit|FP16_MMA=0"
  "conv1d_implicit_f16|conv1d_implicit|FP16_MMA=1"
)
foreach(variant ${OWL_SHADER_VARIANTS})
  string(REPLACE "|" ";" parts "${variant}")
  list(GET parts 0 name)
  list(GET parts 1 source)
  list(GET parts 2 defines)
  string(REPLACE "," ";" defines "${defines}")
  set(flags)
  foreach(d ${defines})
    list(APPEND flags "-D${d}")
  endforeach()
  set(src "${OWL_SHADER_DIR}/${source}.comp")
  set(spv "${OWL_SPV_DIR}/${name}.spv")
  add_custom_command(
    OUTPUT "${spv}"
    COMMAND "${OWL_GLSLC}" -O --target-env=vulkan1.2 ${flags} -o "${spv}" "${src}"
    DEPENDS "${src}"
    COMMENT "glslc ${name} (${source}.comp)"
    VERBATIM)
  list(APPEND OWL_SPV_FILES "${spv}")
endforeach()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(OWL_EMBED_SCRIPT "${CMAKE_SOURCE_DIR}/tools/embed_spirv.py")
add_custom_command(
  OUTPUT "${OWL_GEN_DIR}/shaders.hpp"
  COMMAND "${Python3_EXECUTABLE}" "${OWL_EMBED_SCRIPT}"
          "${OWL_GEN_DIR}/shaders.hpp" ${OWL_SPV_FILES}
  DEPENDS "${OWL_EMBED_SCRIPT}" ${OWL_SPV_FILES}
  COMMENT "Embedding SPIR-V shaders"
  VERBATIM)

add_library(owl_spirv INTERFACE)
add_custom_target(owl_shaders DEPENDS "${OWL_GEN_DIR}/shaders.hpp")
add_dependencies(owl_spirv owl_shaders)
target_include_directories(owl_spirv INTERFACE "${OWL_GEN_DIR}")

add_library(owlcore STATIC
  src/vulkan.cpp
  src/tensor.cpp
  src/ops.cpp
  src/qwen_layer.cpp
  src/autograd.cpp
  src/nn.cpp
  src/reference.cpp
)
target_include_directories(owlcore PUBLIC include)
target_link_libraries(owlcore PUBLIC Vulkan::Vulkan owl_spirv)

add_library(owlcompute SHARED src/capi.cpp)
target_link_libraries(owlcompute PRIVATE owlcore)
target_compile_definitions(owlcompute PRIVATE OWLCOMPUTE_BUILD)
set_target_properties(owlcompute PROPERTIES OUTPUT_NAME owlcompute)

add_executable(owl_probe tools/probe.cpp)
target_link_libraries(owl_probe PRIVATE owlcore)

add_executable(owl_train tools/train.cpp)
target_link_libraries(owl_train PRIVATE owlcore)

add_executable(owl_bench tools/bench.cpp)
target_link_libraries(owl_bench PRIVATE owlcore)

add_executable(owl_transformer tools/transformer.cpp)
target_link_libraries(owl_transformer PRIVATE owlcore)

add_executable(owl_tests tests/tests.cpp)
target_link_libraries(owl_tests PRIVATE owlcore)

enable_testing()
add_test(NAME owl_tests COMMAND owl_tests)

if(MSVC)
  set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT owl_train)
endif()
