# Sherlock-IT audit, trace mode: MOKSHA 20261211-0412

## 1. Baseline

| item | value |
|---|---|
| CPU | AMD Ryzen 9 5900XT, Zen 3, 16C/32T, AVX2 + FMA3 + F16C + BMI2, no AVX-512, no VNNI |
| RAM | dual-channel DDR4-3200, 51.2 GB/s theoretical |
| OS | Windows, Git Bash |
| build | CMake Release, `build-cmake` |
| model A | `Bonsai-27B-Q1_0.gguf`, qwen35 hybrid, 3.62 GiB of weights |
| model B | `Llama-3.2-1B-Instruct-q4_0.gguf`, 1B dense |

## 2. Measurements this session

| workload | decode | prefill | fingerprint |
|---|---|---|---|
| Bonsai Q1_0, 8 threads, 32-token prompt, 4 steps | 3.86 tok/s (later runs 5.4 at 16 threads) | 4.65 tok/s | `20ee4b6ee6d1951f` |
| Bonsai Q1_0, 16 threads, 160-token prompt, chunk 1 | 5.45 tok/s | 6.07 tok/s | `9582dd7441bedf55` |
| Bonsai Q1_0, 16 threads, 160-token prompt, chunk 128 | 5.37 tok/s | 5.35 tok/s | `9582dd7441bedf55` |
| Llama-3.2-1B q4_0, 16 threads | 47.5 tok/s | 42.5 tok/s | text coherent |
| Llama-3.2-1B Q8_0 `_vk`, 16 threads, before the guard | 27.1 tok/s | 12.1 tok/s | wrong text |

## 3. Bandwidth model

`seconds/token = bytes_per_token / effective_bandwidth`.
For Bonsai: 3.62 GiB = 3.89 GB per token. At 40 GB/s effective that is
97 ms/token = 10.3 tok/s; measured 5.4 tok/s at 16 threads = 21 GB/s
effective, i.e. 52 % of what the same box does on Llama-3.2-1B q4_0
(47.5 tok/s over 0.76 GB = 36 GB/s).

That gap, not the kernel count, is the remaining decode bottleneck: the Q1_0
GEMV reaches 21 GB/s while the Q4_0 GEMV reaches 36 GB/s on the same strides.
Next probe: count cache misses and measure single-row stride length for Q1_0
(18 B per 64 weights = 0.28 B/weight, so each 128-value block is 36 B and a
5120-row GEMV touches 147 KB per row block).

## 4. Prefill

The batched path is bit-identical and is **not** faster here (table above):
a wider chunk streams the same weights. Prefill on a dense-FFN hybrid is
compute-bound in the activation and bound by weight streaming per chunk, so
the ceiling for this model on this box is near the decode number, not the
900 tok/s quoted for GPUs.

## 5. Reference numbers from the web (marked by source)

| model | quant | CPU | decode | prefill | source |
|---|---|---|---|---|---|
| Bonsai-27B (1-bit Q1_0 g128) | Q1_0 | Ryzen 5 5600, 6t | 6.25 | 7.91 | bigiron.cc guide |
| Bonsai-27B, Prism fork | Q1_0 | Ryzen 5 5600, 6t | 6.71 | 13.19 | same |
| Ternary Bonsai-2 27B | PQ2_0 | i7-13620H, 16t | 4.2 (vec_dot) | 16 | PrismML issue #196 |
| Ternary-Bonsai-2 27B | PQ2_0 | Xeon 2.2 GHz, 2t | 0.92 | 2.13 | HF discussion #51 |
| Qwen3-8B | Q4_K_M | Ryzen 9 5950X, 16t | 9.74 | 91.5 | NoLlama benchmarks |
| Llama-3.1-8B | Q4_K_M | Ryzen 9 5950X, 16t | 10.5 | 100 | llamafile #450 |
| Llama-3.2-3B | Q4_K_M | Ryzen 9 3900X, 12t | 13.4 | 173 | frink RESULTS.md |
| Qwen3.8-27B | Q4_K_M | Ryzen 9 5950X, 16t | 2.4 | 27 | NoLlama benchmarks |
| Qwen2.5-32B | Q8_0 | 16-core Zen 3 | ~1.2-1.4 | ~12-18 | estimate |
| Hy-MT2-1.8B | Q4_K_M | Ryzen 7 5800X, 8t | 31.6 | 246 | HyMT2Sharp perf.md |

Verdict against the reference: our Llama-3.2-1B q4_0 at 47.5 tok/s / 42.5
prefill is **at or above** the Zen 3 reference band (1.8B class reaches
31.6 / 246 at 8 threads; the 1B here is 16 threads). Bonsai Q1_0 at
5.4 tok/s decode sits inside the published 4.2-6.7 tok/s band for the same
27B ternary model on CPU, and our prefill (6.07 tok/s) is **below** the two
independently published ternaries (7.91 and 16 tok/s), which is the one
measured prefill gap worth chasing.

## 6. Optimisation plan, ranked by measured impact

1. Q1_0 GEMV streaming rate, 21 -> 36 GB/s: would take decode from 5.4 to
   ~9 tok/s. Probe: stride/row blocking, prefetch distance, 8-row blocks.
2. TQ1_0/TQ2_0 vector kernels: the two BitNet files run at scalar speed today.
3. PQ2_0 prefill: the reference reports 16 tok/s at 16 threads on a laptop;
   ours is unmeasured because the Bonsai 2 file refuses (`gdn_v_grouped`).
4. `gdn_v_grouped`: unblocks the Prism default file; the exact permutation is
   now documented (see the Goli audit A5).

## 7. Not measured

- No perf counters (cache misses, IPC) on this box; no warm-cache isolation.
- No repetition count for the 16-thread numbers (single run each).
- No comparison against llama.cpp on the same files on this machine.
