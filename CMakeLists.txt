cmake_minimum_required(VERSION 3.20)
project(moksha LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Threads REQUIRED)

# Both PAL translation units are guarded by their platform macro, so compiling
# the full source list is safe on Linux and Windows alike.
file(GLOB_RECURSE MOKSHA_SRC CONFIGURE_DEPENDS src/*.cpp)

add_library(moksha STATIC ${MOKSHA_SRC})
target_include_directories(moksha PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(moksha PUBLIC Threads::Threads)

# peak_rss_bytes() calls GetProcessMemoryInfo, which lives in psapi.
if(WIN32)
  target_link_libraries(moksha PUBLIC psapi)
endif()

# Internal headers are shared with the in-tree tools and tests only; external
# consumers of the library see include/ (the C ABI) alone.
add_library(moksha_internal INTERFACE)
target_include_directories(moksha_internal INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(moksha PRIVATE moksha_internal)

if(MSVC)
  target_compile_options(moksha PRIVATE /W4 /permissive- /utf-8)
  # x86_avx2.cpp is written with 256-bit intrinsics but no per-function ISA
  # attribute (MSVC has none), so the unit itself needs the ISA enabled.
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/x86_avx2.cpp
                              PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  target_compile_options(moksha PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# MinGW/clang Windows links libc++/libunwind/winpthread dynamically by default,
# which would need those DLLs beside every executable. Link them inside instead.
if(MINGW)
  add_link_options(-static)
endif()

add_executable(moksha_cli tools/moksha_cli.cpp)
target_link_libraries(moksha_cli PRIVATE moksha moksha_internal)

add_executable(moksha_bench tools/moksha_bench.cpp)
target_link_libraries(moksha_bench PRIVATE moksha moksha_internal)

# Gate D helper: dumps per-position logprobs for differential testing against
# an external oracle (tools/ref_logits.py produces the llama.cpp side).
add_executable(moksha_logits tools/moksha_logits.cpp)
target_link_libraries(moksha_logits PRIVATE moksha moksha_internal)

# Kernel-only GEMV probe: one thread, one shape, no engine, so a quantized
# kernel's bytes/s can be compared against the engine's per-expert average.
add_executable(bench_gemv tools/bench_gemv.cpp)
target_link_libraries(bench_gemv PRIVATE moksha moksha_internal)

# Caps a child process inside a Windows Job Object so the RAM claim can be
# measured under pressure instead of inferred from arithmetic.
if(WIN32)
  add_executable(memcap_run tools/memcap_run.cpp)
  target_link_libraries(memcap_run PRIVATE psapi)
endif()

enable_testing()
foreach(t test_gguf test_tokenizer test_dequant test_gateA test_gateB test_loop test_evict test_kvcompress
          test_batch test_kquant test_logits_ref test_pool_stress test_qwen4_hc
          test_arch_registry test_pool_util test_type_coverage test_gemv_nt test_q1_0 test_q4_0_gemm
          test_moe_batch_synth)
  add_executable(${t} tests/${t}.cpp)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(${t} PRIVATE moksha moksha_internal)
  add_test(NAME ${t} COMMAND ${t})
endforeach()

# test_logits_ref needs a model and a reference dump; without them it prints
# SKIP and exits 77. Marking that as a skip keeps ctest honest instead of
# either failing an unconfigured machine or reporting a vacuous pass.
set_tests_properties(test_logits_ref PROPERTIES SKIP_RETURN_CODE 77)
# Configure once (-DMOKSHA_LOGITS_MODEL=... -DMOKSHA_LOGITS_GOLDEN=...) to make the
# differential gate run under ctest; otherwise it reports SKIP and exits 77.
set(MOKSHA_LOGITS_MODEL "" CACHE FILEPATH "GGUF model for the logits differential gate")
set(MOKSHA_LOGITS_GOLDEN "" CACHE FILEPATH "llama.cpp logit dump made from that model")
if(MOKSHA_LOGITS_MODEL AND MOKSHA_LOGITS_GOLDEN)
  set_tests_properties(test_logits_ref PROPERTIES
    ENVIRONMENT "MOKSHA_LOGITS_MODEL=${MOKSHA_LOGITS_MODEL};MOKSHA_LOGITS_GOLDEN=${MOKSHA_LOGITS_GOLDEN}")
endif()
# Same gate over a 3-token prompt: three positions, so the key-count buckets are
# 1, 2 and 3 and the multi-key fault is visible in under a second.
set(MOKSHA_LOGITS_GOLDEN_SHORT "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/llama32-1b-q8_0_short.logits"
    CACHE FILEPATH "short llama.cpp logit dump for the fast differential case")
add_test(NAME test_logits_ref_short
         COMMAND test_logits_ref ${MOKSHA_LOGITS_GOLDEN_SHORT} --model "${MOKSHA_LOGITS_MODEL}")
set_tests_properties(test_logits_ref_short PROPERTIES SKIP_RETURN_CODE 77)
if(MOKSHA_LOGITS_MODEL)
  set_tests_properties(test_logits_ref_short PROPERTIES
    ENVIRONMENT "MOKSHA_LOGITS_MODEL=${MOKSHA_LOGITS_MODEL}")
endif()
# Exact-MoE reformat oracle. Qwen3-4B-MoE8-exact-f16.gguf is a dense checkpoint
# whose FFN was re-laid out as 8 routed expert slices (uniform router, all 8
# selected, down projections scaled), so the dense model's own logits are the
# ground truth for the expert path: a host task other than the engine itself.
# Both cases are checked against that dense dump, and the paged case runs through
# the bounded ring, so paging is measured against ground truth, not just against
# the resident run.
# qwen35moe parity target: MiniCPM-V-4.7-35B-A3B, the first hybrid-recurrent MoE
# gate in the tree. It passes today: worst |dlogp| 0.2481 nats against the shared
# 0.750 tolerance, 8/8 top-8 overlap at every position, and the same numbers with
# the grouped prefill off and on. It used to fail at 4.3196 nats (position 0 alone
# at 3.6372, where rotary is the identity) until 22c037b: llama.cpp's build_moe_ffn
# passes norm_w = true hard-coded for this arch, while the converters write no
# qwen35moe.expert_weights_norm key, so trusting the metadata left the top-8
# weights unnormalised at 0.247x and the routed part came out 4.4x low.
# src/gguf/arch_registry.cpp now forces norm_topk_prob for qwen35moe.
# This target only registers when the 21 GB file is configured, so pass
# -DMOKSHA_MINICPM_MODEL=... once at configure time: plain ctest never runs it.
set(MOKSHA_MINICPM_MODEL "" CACHE FILEPATH "MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf (qwen35moe)")
if(MOKSHA_MINICPM_MODEL)
  add_test(NAME test_logits_minicpm
           COMMAND test_logits_ref ${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/minicpm-v47-35b-a3b-q4km.logits
                   --model "${MOKSHA_MINICPM_MODEL}")
  set_tests_properties(test_logits_minicpm PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Engine-level check of the grouped prefill expert step: the same prompt through
# the per-token loop and through moe_batch() must give bit-identical logits. It
# loads a real Q4_K/Q6_K MoE (the kernels need those types) and only exists when
# one is configured; otherwise it reports SKIP and exits 77.
add_executable(test_moe_batch tests/test_moe_batch.cpp)
target_link_libraries(test_moe_batch PRIVATE moksha moksha_internal)
if(MOKSHA_MINICPM_MODEL)
  add_test(NAME test_moe_batch COMMAND test_moe_batch ${MOKSHA_MINICPM_MODEL})
else()
  add_test(NAME test_moe_batch COMMAND test_moe_batch)
endif()
set_tests_properties(test_moe_batch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# Parity check for the layer-major expert pass: one routed layer over a 14-token
# prompt, run through moe() per token and through moe_layer_major(), compared bit
# for bit. Same model requirement as test_moe_batch.
add_executable(test_moe_layer_major tests/test_moe_layer_major.cpp)
target_link_libraries(test_moe_layer_major PRIVATE moksha moksha_internal)
if(MOKSHA_MINICPM_MODEL)
  add_test(NAME test_moe_layer_major COMMAND test_moe_layer_major ${MOKSHA_MINICPM_MODEL})
else()
  add_test(NAME test_moe_layer_major COMMAND test_moe_layer_major)
endif()
# Prefill-level parity check for the layer-major path: the same prompt with
# MOKSHA_PREFILL_LAYER=0 and =1 must give bit-identical prefill logits. Two
# engines, one prefill each. Needs a MoE whose arch takes the path; a model that
# declines it makes the test skip (77), like a missing model does.
set(MOKSHA_PREFILL_MODEL "" CACHE FILEPATH "MoE GGUF for the layer-major prefill test")
add_executable(test_prefill_layer tests/test_prefill_layer.cpp)
target_link_libraries(test_prefill_layer PRIVATE moksha moksha_internal)
if(MOKSHA_PREFILL_MODEL)
  add_test(NAME test_prefill_layer COMMAND test_prefill_layer ${MOKSHA_PREFILL_MODEL})
elseif(MOKSHA_MINICPM_MODEL)
  add_test(NAME test_prefill_layer COMMAND test_prefill_layer ${MOKSHA_MINICPM_MODEL})
else()
  add_test(NAME test_prefill_layer COMMAND test_prefill_layer)
endif()
set_tests_properties(test_prefill_layer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

set(MOKSHA_MOE8_MODEL "" CACHE FILEPATH "Qwen3-4B-MoE8-exact-f16.gguf (exact dense-FFN reformat)")
if(MOKSHA_MOE8_MODEL)
  set(_moe8_golden "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/qwen3-4b-instruct-2507-q4km-dense.logits")
  add_test(NAME test_logits_moe8_resident
           COMMAND test_logits_ref ${_moe8_golden} --cross-model --model "${MOKSHA_MOE8_MODEL}")
  add_test(NAME test_logits_moe8_paged
           COMMAND test_logits_ref ${_moe8_golden} --cross-model --paged --ram-gb 2
                   --model "${MOKSHA_MOE8_MODEL}")
  set_tests_properties(test_logits_moe8_resident test_logits_moe8_paged
                       PROPERTIES SKIP_RETURN_CODE 77)
endif()

# test_spec_identity runs the shipped CLI twice (plain greedy decode and
# --spec) and requires the same tokens. It takes the CLI binary from this build
# so it gates the code that ships, not a copy of the verify loop, and it needs a
# model plus a drafter: without them it prints SKIP and exits 77.
add_executable(test_spec_identity tests/test_spec_identity.cpp)
target_link_libraries(test_spec_identity PRIVATE moksha moksha_internal)
# Configure once (-DMOKSHA_TEST_MODEL=... -DMOKSHA_TEST_DRAFTER=...) to make the
# gate run as part of ctest; otherwise it reports SKIP and exits 77.
set(MOKSHA_TEST_MODEL "" CACHE FILEPATH "GGUF target model for model-gated tests")
set(MOKSHA_TEST_DRAFTER "" CACHE FILEPATH "GGUF drafter for the --spec identity gate")
if(MOKSHA_TEST_MODEL AND MOKSHA_TEST_DRAFTER)
  add_test(NAME test_spec_identity
           COMMAND test_spec_identity $<TARGET_FILE:moksha_cli> ${MOKSHA_TEST_MODEL} ${MOKSHA_TEST_DRAFTER})
else()
  add_test(NAME test_spec_identity COMMAND test_spec_identity $<TARGET_FILE:moksha_cli>)
endif()
set_tests_properties(test_spec_identity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# test_cli_turns drives the shipped CLI through two interactive turns and requires
# the second turn's logits to match a fresh single-turn run of the same prompt bit
# for bit. That is what the per-turn Engine::reset() (e0bd7e0) is for: on a
# hybrid-recurrent model the conv/SSM state carries into the next turn unless it is
# cleared, and turn two then answers from a dirty state. Same shape as
# test_spec_identity: the CLI path comes from this build, and the test prints SKIP
# and exits 77 when no model is configured.
add_executable(test_cli_turns tests/test_cli_turns.cpp)
target_link_libraries(test_cli_turns PRIVATE moksha moksha_internal)
set(MOKSHA_TURNS_MODEL "${MOKSHA_TEST_MODEL}" CACHE FILEPATH "GGUF model for the two-turn reset gate")
if(MOKSHA_TURNS_MODEL)
  add_test(NAME test_cli_turns COMMAND test_cli_turns $<TARGET_FILE:moksha_cli> ${MOKSHA_TURNS_MODEL})
else()
  add_test(NAME test_cli_turns COMMAND test_cli_turns $<TARGET_FILE:moksha_cli>)
endif()
set_tests_properties(test_cli_turns PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# The pool stress is the regression gate for the dispatch deadlock: a lost
# update used to underflow the completion counter so the caller waited forever.
# Arm the pool watchdog so a recurrence exits 3 instead of hanging until ctest's
# timeout, and bound the runtime.
set_tests_properties(test_pool_stress PROPERTIES TIMEOUT 180)

# Numeric drift gate over moksha_bench's JSON (fingerprint + arena/kv + tok/s).
# Same script the Makefile drives, exposed as a CMake target for parity.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  set(MOKSHA_BENCH_BASELINE ${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/bench_baseline.json)
  add_custom_target(bench-check
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_check.py
            --baseline ${MOKSHA_BENCH_BASELINE} --bench $<TARGET_FILE:moksha_bench> --reps 2
    DEPENDS moksha_bench USES_TERMINAL
    COMMENT "Checking moksha_bench against the recorded numeric baseline")
  # The pressured profile is recorded on its own: its entries evict their own
  # working set on a token cadence, and anything else loading models first moves
  # their fault rate. Run the two targets separately, never in one sweep.
  add_custom_target(bench-baseline
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_check.py
            --baseline ${MOKSHA_BENCH_BASELINE} --bench $<TARGET_FILE:moksha_bench> --update --reps 2
    DEPENDS moksha_bench USES_TERMINAL
    COMMENT "Re-recording the moksha_bench numeric baseline (pressured profile: add --profile pressured separately)")
endif()
