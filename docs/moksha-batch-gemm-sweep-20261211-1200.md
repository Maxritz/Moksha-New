# Batched prefill: int8 Q4_0 GEMM, worker guard, and the family sweep (2026-12-11)

## What changed

1. `gemm_q4_0` now runs an int8 dot with a **block-major activation side**:
   `d[b][t]` and `sx[b][t]` instead of `d[t][b]`. The tile of eight tokens loads
   one run of scales and sums per weight block. The old stride form cost an L1
   miss per token per block and made the kernel slower than the GEMV.
2. `quantize_side` is vectorised. The scalar form used `std::lround` per value
   and cost 11-42 ms per `gemm()` call; the AVX2 form costs 0.15-0.23 ms. That
   quantise, not the dot, was the reason the first int8 GEMM lost.
3. The batch list is gated on `batch_has_worker()`. A type that is not in the
   table cannot enter the batch branch, and both worker switches end in
   `abort()` with `no ... worker for tensor type N` instead of falling through
   to the Q8_0 reader. Tested by forcing Q5_0 into the list: it printed
   `gemm_task: no batched worker for tensor type 6` and stopped.
4. `MOKSHA_NO_Q4_GEMM=1` keeps Q4_0 on the per-token GEMV so both paths run on
   the same binary. `MOKSHA_Q4_PROF=1` prints the per-call quantise time.

## Llama-3.2-1B q4_0, pp4096, 16 threads, context 4200

| path | prefill tok/s | decode tok/s | text |
|---|---|---|---|
| batched int8 GEMM (now) | **99.48** | 19.20 | "The capital of France is Paris. Paris is a city located in the country of France. It" |
| per-token GEMV (`MOKSHA_NO_Q4_GEMM=1`) | 94.46 | 19.23 | identical text |
| per-token baseline before this work | 82.75 | 17.28 | same text |

The batched and per-token runs produce byte-identical output at `--temp 0`.

Profile at pp4096: `batch gemm=14.7 s, attn=25.3 s`. The GEMM is no longer the
wall; attention is.

## Family sweep, 512 prompt tokens, 8 decode steps, 16 threads

llama.cpp is `llama-bench -m <same file> -p 512 -n 32 -t 16 -r 1`, build b13146.

| file | family | MOKSHA prefill | MOKSHA decode | llama.cpp prefill | llama.cpp decode | coherence |
|---|---|---|---|---|---|---|
| Llama-3.2-1B q4_0 | Q4_0 | 209.98 | 33.19 | 508.44 | 56.07 | "…Paris. Paris is a city located in…" |
| Llama-3.2-1B q4_1 | Q4_1 | 172.75 | 31.58 | 282.97 | 49.21 | "…Paris. The Eiffel Tower is" |
| Llama-3.2-1B q5_0 | Q5_0 | 77.89 | 29.25 | 220.24 | 46.20 | "…Paris." |
| Llama-3.2-1B q5_1 | Q5_1 | 76.29 | 27.64 | 227.26 | 41.91 | "…Paris. The Eiffel Tower is" |
| Tiny-Moe Q8_0 | Q8_0 | 581.75 | 176.64 | 2128.11 | 286.75 | "…is a place where the sun's r" |
| TinyLLama-4x1.1B-MoE Q2_K | Q2_K (MoE) | 41.72 | 27.66 | 313.54 | 54.52 | "…Paris, France." |
| Ternary-Bonsai-2-2B Q2_0 | PQ2_0 | 76.19 | 26.37 | not supported | — | "…Paris. The capital of Spain is Madrid" |

Decode is 8 steps here and 32 in `llama-bench`, so the decode columns are not
like for like; the prefill columns are.

## Batched worker coverage

| type | batched worker | note |
|---|---|---|
| Q8_0 | `matmul_q8_0_batch_rows` | |
| Q4_K | `matmul_q4_K_batch_rows` | |
| PTQ1_0 | `gemm_ptq1_0*` | |
| Q1_0 | `gemm_q1_0` | |
| Q4_0 | `gemm_q4_0` (int8, 8-token tile) | needs `cols % 32 == 0`, `nt >= 2` |
| all others | none, and now gated out | per-token GEMV |

## Refusals

`Huihui-granite-4.1-3b-abliterated.Q8_0` still refuses at load with the named
reason: `arch: 'granite' needs the Granite graph (scales, residual and NORM rope
are in; layer-wise logits still differ from the reference)`. It is a load-time
graph gap, not a quant or batch gap, and it is not on the batch list.

## Headroom

- Attention is 25.3 s of the 41.2 s prefill at pp4096 (21 GFLOP/s). Prefill
  cannot approach llama.cpp's 400 tok/s at 4k until that kernel is tiled.
- GEMM: 14.7 s for about 8.2 TFLOP is 560 GFLOP/s against llama.cpp's ~1 TFLOP/s.
- q5_0/q5_1 have no batched worker and run at 77 tok/s; llama.cpp gets 220.
- Decode stuck near 19-33 tok/s against llama.cpp's 42-56.
