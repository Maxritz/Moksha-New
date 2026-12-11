# Benchmark: MOKSHA against llama.cpp on this box

Date 2026-12-11 04:45. Hardware: AMD Ryzen 9 5900XT (Zen 3, 16C/32T, AVX2 +
FMA3 + F16C + BMI2, no AVX-512, no VNNI), dual-channel DDR4-3200, 95.9 GiB
RAM. Windows, Git Bash. Both engines built Release, CPU only, 16 threads.

Reference engine: llama.cpp **b13146** official Windows CPU build
(`llama-b13146-bin-win-cpu-x64.zip`, backend `ggml-cpu-haswell.dll`), run as
`llama-bench -p 4096 -n 128 -t 16 -r 2`.

## 1. Llama-3.2-1B-Instruct Q4_0, 4096-token prompt

| engine | pp4096 tok/s | tg tok/s at 4096 ctx |
|---|---|---|
| llama.cpp b13146 | **399.63 ± 20.80** | **49.78 ± 0.16** |
| MOKSHA | 85.00 | 17.47 |

MOKSHA is **4.7x slower on prefill** and **2.85x slower on decode at 4k
context**. At a short context the same file decodes at 47.5 tok/s, so the
decode loss is context-dependent.

## 2. Where the loss is

### Prefill

`Engine::gemm` has a batched branch for four types only: Q8_0, Q4_K, PTQ1_0,
Q1_0. Every other type (Q4_0, Q4_1, Q5_0, Q5_1, Q6_K, Q2_K, Q3_K, IQ4_XS, ...)
falls through to one GEMV per token, so the matrix is read once per token and
the arithmetic is the scalar-ish per-token path.

Experiment, measured, then reverted: a row-blocked fallback that dequantises
each weight row once and dots it against every token (1/nt of the weight
traffic, plain f32 dot). Result: **17.25 tok/s**, 5x *slower* than the
per-token GEMV (85.00). Conclusion: prefill here is bound by the arithmetic
rate of the dot product, not by weight traffic. The fix is a tiled GEMM that
keeps the AVX2 integer dot and reuses each dequantised weight block across 4
tokens, in the shape of the existing `gemm_q1_0` 4-token form.

### Decode at 4096 context

KV cache is f32: 131.2 MiB for 4096 tokens on this 16-layer model. Attention
walks the whole cache per token with no tiling, and llama.cpp uses f16 KV with
flash-attention style tiling. That is the 2.85x.

## 3. Ternary models

| model | engine | prefill | decode |
|---|---|---|---|
| Bonsai-27B Q1_0, 32-token prompt, 16t | MOKSHA | 6.07 | 5.45 |
| Ternary-Bonsai-2 27B PQ2_0, 32-token prompt, 16t | MOKSHA | 2.92 | 3.03 |
| Bonsai-27B Q1_0 | published, Ryzen 5 5600 6t | 7.91 | 6.25 |
| Ternary Bonsai-2 27B PQ2_0 | published, i7-13620H 16t | 16 | 4.2 |

The PQ2_0 file now answers coherently but its GEMV is the new, unoptimised
one: 3.03 tok/s against a published 4.2 with a vector kernel. Q1_0 at 5.45
against 6.25 on a slower CPU is the same story.

## 4. Plan, in measured order

1. Tiled Q4_0/Q4_1/Q5_0/Q5_1/Q6_K GEMM with 4-token weight reuse. Target:
   prefill 85 -> 250+ tok/s on the 1B.
2. f16 KV cache and tiled attention. Target: decode at 4k from 17.5 -> 40+.
3. PQ2_0 AVX2 GEMV with a 4-row block, like `gemv_q1_0`. Target: 3.03 -> 4.5+.
4. Q1_0 streaming: 5.45 -> 8+ tok/s.
5. Re-run this table after each step; keep the fingerprint for correctness.

## 5. Reproduce

```
# reference
/tmp/llama/bin/llama-bench.exe -m C:/GGUF/Llama-3.2-1B-Instruct-q4_0.gguf \
    -p 4096 -n 128 -t 16 -r 2
# ours
build-cmake/moksha_bench.exe --model C:/GGUF/Llama-3.2-1B-Instruct-q4_0.gguf \
    --ctx 4200 --ctx-tokens 4096 --steps 16 --threads 16
```

The llama.cpp binaries live in the system temp folder and are not part of the
repository.

## 6. Why the prefill gap is arithmetic, not memory

`gemv_q4_0` dequantises each 32-value block to f32 (`vpmovsxbd` + `vcvtdq2ps`)
and then runs `vfmadd` against f32 activations. That is 2 conversions and 4
FMA per 32 weights. llama.cpp's Q4_0 path quantises the activation to int8 and
uses `vpmaddubsw` + `vpmaddwd`, which does 32 weights in 2 instructions.

Measured rate: 4096 tokens x 1.24 B params x 2 flop = 10.2 TFLOP in 48.2 s =
**211 GFLOP/s**. llama.cpp does the same work in 10.2 s = **1.0 TFLOP/s**.
The 4.7x ratio is the instruction mix, not the bytes: both engines read the
same 663 MiB per pass.

So the fix is a 4-token int-dot GEMM for Q4_0 (and Q4_1/Q5_0/Q5_1/Q6_K after
it): quantise 4 activation rows to int8 once, then for each weight row run
`vpmaddubsw` against the 4 rows and keep 4 int32 accumulators. That is the
same shape as the existing `gemm_q1_0` 4-token form.

## 7. OpenBenchmarking reference (pts/llama-cpp)

The Phoronix suite measures the same two numbers we do (Prompt Processing
2048 and Text Generation 128) on CPU BLAS. Published CPU results for
gpt-oss-20b Q8_0, pp2048: Threadripper 9980X 64-core 351 tok/s, 7980X 64-core
141 tok/s. Scaled to 16 Zen 3 cores that is roughly 40-60 tok/s for a 20B Q8,
i.e. about 2.5-3.5 tok/s per billion parameters of Q8 weights. Our 1B Q4_0 at
85 tok/s pp4096 is 85 tok/s for 1.24 B params = 69 tok/s per billion, which is
in the same order but still 4.7x below llama.cpp on the same file and box.

The suite is a useful external yardstick because it fixes the prompt length
(2048) and the generation length (128), so results are comparable across
machines. Any future MOKSHA number should be reported at pp2048/tg128 as well
as at 4096 so it can be placed in that table.

## Q4_0 batched GEMM: tried, no gain, removed from the batch list

Three forms were built and measured on Llama-3.2-1B q4_0 at pp4096, threads 16,
context 4200:

| form | prefill tok/s | output |
|---|---|---|
| per-token GEMV (current) | 82.75-85.00 | "Paris. Paris is a city located in the country of France" |
| f32 4-token GEMM, serial branch | 81.80 | same text |
| f32 4-token GEMM, worker branch | 71.44 | same text |
| int8-dot GEMM, one quantise per call | 44.35-62.73 | same text |
| any of the above, engine wiring bug | 98.61-102.39 | "!!!!!!!!!!" |

The 102 tok/s reading was the worker branch sending Q4_0 bytes to
`matmul_q8_0_batch_rows`: it reinterprets Q4_0 blocks as Q8_0, so it is fast and
wrong. That path is now closed, and Q4_0 stays on the per-token GEMV until a
GEMM beats it.

`gemm_q4_0` (int8 dot, `vpmaddubsw` + `vpmaddwd`, four tokens per weight unpack)
and `quantize_q4_0_side` are kept and checked by `test_q4_0_gemm`: the GEMM
reproduces the GEMV to 0.45% of the output scale. It is slower than the GEMV,
so nothing calls it. The remainders it needs: a block-major side layout
(`d[b][t]`, `sx[b][t]`) so the four token scales load with the weights, and a
wider tile than four tokens to pay for the nibble unpack.
