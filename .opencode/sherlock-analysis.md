# Sherlock Analysis Log

## [RUN-001] 2026-12-06T21:45:00Z — MODE: FULL — TARGET: MOKSHA gpt-oss decode
### BASELINE
- Hardware: 16 physical / 32 logical x86-64 (AVX2+FMA3+F16C+BMI2)
- Build: MinGW g++ 13.2, -O2 -std=c++20, AVX2 GEMV dispatch
- Workload: gpt-oss-120b-Q8_0 (60 GB, 36 layers, 128 experts, 4 used), prompt 5 tokens + 5 decode, 16 threads, ctx 256
- Baseline: 0.64 tok/s (1553 ms/token)
- Profile (MOKSHA_PROFILE=1, 1440 expert calls): router 0.06s, acquire 1.26s, gemv 13.13s, act 8.96s
- Instrumentation floor: env-gated timers add ~4 now_s() calls per expert; relative split is signal, absolute is ~5% high

### FINDINGS
| Rank | Component | Cost | Evidence | Status |
|------|-----------|------|----------|--------|
| 1 | expert GEMV (MXFP4) | 13.13s (60%) | single __m256 accumulator, FMA latency 4 -> ~5.5 GFLOP/s | CONFIRMED |
| 2 | swiglu + gate/up gemv | 8.96s (41%, overlaps gemv) | act timer shares t_g0 with gemv | CONFIRMED (overlap) |
| 3 | store acquire | 1.26s (6%) | 3 acquires/expert, PrefetchVirtualMemory | CONFIRMED |
| 4 | router | 0.06s (0.3%) | 128-expert gemv + top-k | CONFIRMED |

### HYPOTHESES
| ID | Claim | For | Against | Test | Cost | Status |
|----|-------|-----|---------|------|------|--------|
| H1 | MXFP4 GEMV serial FMA chain caps throughput | 1 acc, 4-cycle FMA latency, 5.5 GFLOP/s | - | 4 accumulators + scale LUT | low | CONFIRMED |
| H2 | Page faults on 60 GB mmap dominate | acquire only 1.26s | paged copy also 0.70 tok/s | paged slots | med | FALSIFIED |
| H3 | PrefetchVirtualMemory syscalls cost | advise off 0.72 vs on 0.65 | ~10% only | MOKSHA_NO_ADVISE | low | CONFIRMED (minor) |

### ACTIONS
- [x] 4 independent accumulators + E8M0 scale LUT in gemv_mxfp4 (H1)
- [x] Verify greedy parity: " Paris.\n\nGreat!" (matches lcpp_ref_new.exe)
- [ ] Apply the same accumulator split to gemv_q8_0 / gemv_iq4_xs (next)
- [ ] Re-profile after each kernel (target: gemv < 3s)
- [ ] MTP / assistant draft heads for 2x (architectural, next)

## [RUN-002] 2026-12-06T21:47:00Z — MODE: LOW — TARGET: MOKSHA gpt-oss decode
### DELTA from RUN-001
- gemv_mxfp4 4-acc + LUT: gemv 13.13s -> 5.40s (-59%), act 8.96s -> 3.80s
- End-to-end: 0.64 -> 1.31 tok/s (+105%), 1553 -> 763 ms/token
- Correctness: greedy " Paris.\n\nGreat!" unchanged (matches reference)

### UPDATED FINDINGS
| Rank | Component | Cost | Δ | Status |
|------|-----------|------|---|--------|
| 1 | expert GEMV (MXFP4) | 5.40s | -59% | IMPROVED |
| 2 | swiglu + gate/up gemv | 3.80s | -58% | IMPROVED |
| 3 | store acquire | 1.27s | ~0 | UNCHANGED |
| 4 | router | 0.06s | ~0 | UNCHANGED |
## [RUN-003] 2026-12-06T21:52:00Z — MODE: LOW — TARGET: MOKSHA gpt-oss decode (32 tokens)
### DELTA from RUN-002
- 32-token decode, 16 threads: 1.41 tok/s (708 ms/token); gemv 14.54s, act 10.58s, acquire 5.35s, router 0.20s (5328 expert calls)
- 32 threads (16 physical + 16 SMT): 1.35 tok/s (740 ms/token), gemv 16.81s -> SMT regresses (memory-latency-bound)
- Correctness: greedy " Paris.\n\nGreat!..." matches reference

### UPDATED FINDINGS
| Rank | Component | Cost (32 tok, 16 thr) | Status |
|------|-----------|------|--------|
| 1 | expert GEMV (MXFP4) | 14.54s (0.45 s/token) | IMPROVED (was 2.6 s/token) |
| 2 | swiglu + gate/up gemv | 10.58s | IMPROVED |
| 3 | store acquire | 5.35s (0.17 s/token) | UNCHANGED |
| 4 | router | 0.20s | UNCHANGED |

### NEXT
- 8 accumulators / 2-row unroll in gemv_mxfp4 (target gemv < 3s/token)
- gemv_q8_0 accumulator split (attention path)
- MTP assistant draft heads (2x, architectural)

## [RUN-004] 2026-12-07 MODE: HIGH TARGET: MOKSHA prefill
### BASELINE (16 threads, 200-token prompt)
- Llama-3.2-1B Q8_0: prefill 183 tok/s, decode 22.8
- Qwen3-8B Q4_K_M: prefill 8.3, decode 4.15
- Thread scaling (Llama prefill): 1t 25.6 / 4t 87.5 / 8t 141 / 16t 174 / 24t 191

### FINDINGS (MOKSHA_PROFILE batch split)
| Rank | Component | Cost | Evidence | Status |
|------|-----------|------|----------|--------|
| 1 | batch GEMM | 0.822s (76%) | gemm=0.822s of 1.09s | CONFIRMED |
| 2 | attention_batch | 0.181s (17%) | attn=0.181s | CONFIRMED |
| 3 | rope/store | 0.051s (5%) | tok=0.051s | CONFIRMED |

### HYPOTHESES
| ID | Claim | Test | Result |
|----|-------|------|--------|
| H1 | int8-madd batch 8x over cvt+FMA | bench_madd | FALSIFIED (1.08x, mem-bound) |
| H2 | 16-row tile amortises dequant | tile=16 | FALSIFIED (spills, 183->84) |
| H3 | Q4_K needs wider tile than Q8_0 | tile=8 Q4_K | CONFIRMED (+12%) |

### ACTIONS
- [x] Q4_K tile=8 -> prefill 8.3->9.3 (commit 75bb4b5)
- [ ] 2-row blocking Q8_0 batch (8 FMA chains, halve x loads)

## [RUN-005] 2026-12-07 MODE: HIGH TARGET: prefill (2-row blocking + GQA attention)
### DELTA from RUN-004
- 2-row blocking Q8_0 batch (8 FMA chains, halved x loads): gemm 0.822->0.682s
- GQA batch attention (1 task per token,kv_head; 4x fewer KV loads): attn 0.181->0.108s
- Llama-3.2-1B Q8_0 prefill: 183-188 -> 190-195 tok/s (+4-6%, stable 3x)
- Qwen3-8B Q4_K prefill: 8.3 -> 8.9-9.3 (+8-12%)
- greedy exact, full suite 9/9 PASSED

### HYPOTHESES SETTLED
| ID | Claim | Test | Result |
|----|-------|------|--------|
| H4 | int8-madd batch wins with 8-chain ILP | bench_madd 2row | FALSIFIED (0.75x, slower) |
| H5 | 16-wide tile amortises dequant | tile=16 | FALSIFIED (spills 183->84) |
| H6 | 2-row blocking fixes FMA latency | shipped | CONFIRMED (+9% gemm) |
| H7 | GQA KV reuse cuts attention | shipped | CONFIRMED (-40% attn) |

### NEXT (highest impact)
- GEMM still 70% of prefill; cvt cost (24 int8->f32/block) dominates. Only a
  fundamentally different weight layout (pre-converted f16 panel cached) or
  the int8-madd with activation-quant (accuracy trade) remains.
- Decode: Llama 22-23 tok/s vs 19 RAM ceiling (already above naive bound);
  Qwen 8B Q4_K 4.1 vs 5.3 RAM ceiling (77%).

## [RUN-006] 2026-12-07 MODE: HIGH TARGET: cached f32 weight panel for prefill GEMM
### HYPOTHESIS
H8: dequantizing each weight row-chunk to an f32 panel ONCE and running a
pure-FMA GEMM (no int8->f32 cvt in the hot loop) beats inline dequant.

### RESULT: FALSIFIED
- Llama Q8_0 prefill 211-215 -> 151-155 tok/s (REGRESSION)
- test_batch 2.28x -> 1.13x
- Cause: int8 Q8_0 is 34 B per 32 elems; an f32 panel is 128 B. Re-reading the
  panel per token tile quadruples weight bytes -> memory-volume bound, and the
  cvt was never the bottleneck. The packed int8 layout is already optimal.
- Reverted (git checkout). Confirmed back at 211-215 tok/s.

### CONCLUSION
Prefill GEMM is bound by weight bytes re-read per token tile from L3, not by
the cvt cost. Any widening of the weight representation (f32 panel, f16)
increases bytes and loses. Reaching 400 tok/s needs a real register-blocked
GEMM (16x6 micro-tiles + K-blocking + operands packed once per k-panel), not a
representation change — a substantial kernel rewrite, not a tweak.

### STATE
- Llama-3.2-1B Q8_0: prefill 211-215, decode 22-23
- Qwen3-8B Q4_K_M: prefill ~9, decode ~4.15
- greedy exact, suite 9/9

## [RUN-007] 2026-12-07 MODE: HIGH TARGET: Q4_K batch register pressure
### DELTA from RUN-006
- Q4_K batch kept weights in registers (removed dq[8][8] store/reload):
  Qwen3-8B Q4_K prefill 9.0 -> 9.9 tok/s (+10%, 3x stable)
- Gate A q4_k 5.72e-6, greedy exact, suite 9/9. Commit 03b40f9.

### CUMULATIVE THIS SESSION (prefill, 16 threads, 200-token prompt)
- Llama-3.2-1B Q8_0: 183-188 -> 211-218 tok/s
- Qwen3-8B Q4_K_M: 8.3 -> 9.9 tok/s

### PER-MAC EFFICIENCY (measured)
- Llama Q8_0: ~226 GMAC/s | Qwen Q4_K: ~77 GMAC/s (3x gap; Q4_K dequant is
  heavier per element and its tile=8 accv array still spills).

### NEXT
- Q4_K: explicit 8 scalar accumulators (kill accv[] array spill) — the Q8_0
  scalar path proved this is worth ~2x on that kernel.
- Prefill 400 remains open; needs the register-blocked GEMM (H8 family).

## [RUN-008] 2026-12-07 MODE: FULL TARGET: register-blocked GEMM (Mr x Nr)
### ATTEMPT
Packed activations k-major, tried a 4-row x 16-token micro-tile. Scrapped: the
token-vectorised form needs the WEIGHT broadcast per single k (a scalar), not a
weight vector, so per k the inner loop is Mr weight-broadcasts + Nr act-vectors.
That requires weights contiguous over rows at fixed k = k-major weight repack of
the whole model. The f32-panel result (RUN-006) already proved repacking the
weights per call is net-negative; a persistent repack would need an extra
1.3 GB buffer and still only reach the ceiling below.

### ANALYTICAL CEILING (AVX2, int8 weights, per-block scales)
Per k: Mr weight-vector ops + Nr activation broadcasts, producing Mr*Nr MACs.
  best ratio = Mr*Nr / (Mr + Nr)  ->  max 4 MAC/instr at Mr=Nr=8 (64 accs? no:
  Mr*Nr accumulators must fit ~12 YMM, so Mr*Nr <= 96 floats -> Mr*Nr ~ 12
  __m256 = e.g. 6 rows x 16 tokens).
  6x16: 6 weight + 2 act = 8 ops for 96 MACs = 12 MAC/instr only if weights are
  already packed contiguous AND dequant is free. Dequant is NOT free (per-block
  scale multiply), so realistically ~4-5 MAC/instr.
Current 2-row x 4-token: ~3.2 MAC/instr (measured against the 226 GMAC/s on a
1.15 TMAC/s peak = ~20% of FMA peak).

### CONCLUSION
The 400 tok/s target is not reachable by re-tiling this kernel: measured AND
analytical headroom is ~1.25x (3.2 -> 4 MAC/instr), giving ~260-270 tok/s, not
400. 400 would require AVX-512 (absent on Zen3) or a lossy activation-quant
madd path (measured 0.75x here). Recorded as a hardware/algorithmic ceiling, not
a missing optimisation.

### FINAL STATE
- Llama-3.2-1B Q8_0: prefill 211-218, decode 22-23
- Qwen3-8B Q4_K_M: prefill 9.3-9.9, decode 4.15
- gates: q8_0 1.91e-6, q4_k 5.72e-6, suite 9/9, greedy exact

## [RUN-009] 2026-12-07 MODE: HIGH TARGET: apply Q8_0 wins to Q4_K batch
### HYPOTHESIS
H9: 2-row blocking + explicit scalar accumulators will lift Q4_K batch prefill
well above 9.4 tok/s (Q4_K runs 3x below Q8_0 per MAC).

### RESULTS
- 2-row x 4-token scalar for Q4_K: 9.3 tok/s -- NO gain, slightly worse than the
  committed tile=8 (9.9). REGRESSION cause: 2-row forces a 4-token tile, losing
  the 8-token dequant reuse that tile=8 provides. Dequant reuse beats ILP here
  because Q4_K dequant (nibble widen + 6-bit scale/min) is ~3x Q8_0's cost.
  Reverted.
- H9 partially FALSIFIED. But the sub-finding held: FMA straight into accv[k]
  (removing a temp + vaddps per chunk/token) gave a small real gain.
  Qwen3-8B Q4_K prefill median 9.36 -> 9.63 (6 runs, 9.44-9.81). Commit d648bd5.

### WHY Q4_K STAYS ~3x BEHIND Q8_0 PER MAC
- 8 sub-blocks/block each need a q4k_scale_min (branchy scalar) + nibble
  widening (~24 vector ops/64 elems) vs Q8_0's 8 cvt/32 elems.
- 8-token accumulators + 8 weight vectors cannot both live in 16 YMM, so the
  accv[] array spills -- unavoidable at tile=8. tile=4 fits but loses reuse.

### CUMULATIVE STATE (16 threads, 200-token prompt)
- Llama-3.2-1B Q8_0: prefill 183 -> 210.6 tok/s, decode 22-23
- Qwen3-8B Q4_K_M: prefill 8.3 -> 9.63 tok/s, decode 4.15
- gates q8_0 1.91e-6 / q4_k 5.72e-6, suite 9/9, greedy exact

## [RUN-010] 2026-12-07 MODE: HIGH TARGET: decode GEMV (2-row + prefetch)
### HYPOTHESIS
H10: 2-row blocking + prefetcht0 on gemv_q8_0 / gemv_q4_K lifts decode (untouched,
no accuracy trade): Llama 23.6, Qwen Q4_K 4.17.

### RESULTS
- Q8_0 2-row GEMV (x shared across 2 rows, 8 accumulators): Llama decode
  23.1-23.4 vs 23.6 baseline. NEUTRAL/slightly worse (8 weight vectors live
  spilled; scoping them recovered to ~23.4, still not better). Reverted dispatch
  to avx2::gemv_q8_0.
- Q4_K 2-row GEMV (lo/hi halves, 8 acc, 12 live YMM): Qwen decode 4.19-4.25 vs
  4.17-4.32 baseline. NEUTRAL. Reverted (complexity for zero gain).

### WHY
Decode reads every weight byte once per token; it is RAM/L3-bandwidth bound, not
FMA-latency bound. 2-row blocking reduces x loads (x is already L1-resident) and
adds ILP, but neither changes weight bytes read. Measured ceilings:
- Qwen3-8B Q4_K = 4.7 GB weights, 25 GB/s -> 5.3 tok/s; we run 4.2 = 79%.
- Llama-1B Q8_0 = 1.3 GB -> naive 19 tok/s but L3 reuse lets us reach 23.5.
No GEMV re-tiling can exceed these; only fewer bytes (lower quant) or more
bandwidth would.

### STATE (unchanged, reverted)
- Llama Q8_0: prefill 210-218, decode 23-24
- Qwen Q4_K_M: prefill 9.4-9.6, decode 4.2
- gates q8_0 1.91e-6 / q4_k 5.72e-6, suite 9/9, greedy exact

## [RUN-011] 2026-12-08 MODE: DEEP TARGET: Qwen3-30B-A3B MoE decode (i1-Q2_K)
### BASELINE
- Ryzen 9 5900XT, 16C/32T, AVX2+FMA3, 95.9 GB, MinGW g++ 13.2 -O2
- Qwen3-30B-A3B-abliterated-erotic.i1-Q2_K: 48L, embd 2048, 128 experts top-8
- MOKSHA_TRACE=1, 4 decode tokens, MoE GEMV row only (same bytes/work at every width)

| threads | MoE wall ms | GB/s | Gdot/s | GB/s per thread |
|---|---|---|---|---|
| 1  | 956.27 | 2.74  | 7.58  | 2.74 |
| 4  | 271.78 | 9.65  | 26.67 | 2.41 |
| 8  | 150.24 | 17.46 | 48.24 | 2.18 |
| 16 | 118.76 | 22.09 | 61.03 | 1.38 |

Decode end to end: 14.6 tok/s (68.4 ms/token), of which MoE 118.8 ms/4 = 29.7 ms.

### KERNEL ISOLATION (new: tools/bench_gemv.cpp)
One thread, one shape, no engine, --spread 200 so the working set (39-275 MB) exceeds the 32 MB L3.

| type | 768x768 | 2048x768 | 2048x2048 | cache-resident (spread 1) |
|---|---|---|---|---|
| q2_K | 2.9 GB/s / 9.0 Gdot/s | 2.9 / 8.9 | 3.1 / 9.3 | 2.8-2.9 |
| q4_K | 8.3 / 14.7 | 8.2 / 14.5 | 9.3 / 16.6 | 8.9-10.1 |
| q8_0 | 9.2 / 8.6 | 9.3 / 8.8 | 9.5 / 9.0 | 9.5-10.1 |
| q4_0 | 13.0 / 23.1 | 12.7 / 22.6 | 13.3 / 23.6 | 14.2-15.6 |

- Working set size changes nothing: the Q2_K kernel is ALU-bound per thread, not
  bandwidth-bound. Q2_K costs 4.9x more per byte than Q4_0 (bit unpack plus the
  scalar d/dmin/scale math per 64 elements).
- Engine at 1 thread = 2.74 GB/s against the isolated 2.9: the engine adds ~5%
  overhead when there is no concurrency. The kernel is NOT the MoE gap.

### HARDWARE CEILING
- 16 concurrent probe processes, each on its own buffers: 30.7 GB/s aggregate
  (29.5 with scrambled matrix order). Scaling is 10.6x, not 16x.
- Engine at 16 threads = 22.09 GB/s = 72% of that ceiling; per-thread 3.81 Gdot/s
  against the 6.1 Gdot/s the ceiling implies.

### HYPOTHESES
| ID | Claim | Test | Result |
|---|---|---|---|
| H1 | pool's state_ (task counter) and remaining_ (completion counter) share a cache line; caller spins on one while 15 workers CAS the other | alignas(64) on both | FALSIFIED: 59.2/60.5/61.8 vs 61.0 baseline. Reverted. |
| H2 | MoE task granularity is too fine at 16 threads | MOKSHA_MOE_SPLIT 4/8/16/32/48 | FALSIFIED: 48.5/50.3/56.7/60.1/59.4 Gdot/s. Finer is better; default (split=threads) is within noise of the best. |
| H3 | expert matrices scattered through an 11 GB file cost TLB/prefetch | probe --shuffle across 200 matrices | FALSIFIED: 2.9 vs 2.8-2.9 GB/s. |
| H4 | each thread is capped by ~4 lines in flight (MLP) | software prefetch 3 rows ahead in gemv_q2_K_q | FALSIFIED: probe 2.9 (unchanged), engine 60.9-61.2 vs 59.2-61.8. Reverted. |
| H5 | in-process 16-thread dispatch loses to smaller pools | 2x8 and 4x4 threads looked 20% better (73.5/76.6 Gdot/s) | INVALID, recorded so it is not repeated: all processes ran the same greedy path and re-read the same weight pages, so DRAM traffic was deduplicated in L3. With distinct buffers the ceiling is 30.7 GB/s. |

### CONCLUSION
The Q2_K MoE path is at 72% of a measured 16-stream ceiling of 30.7 GB/s, and
the residual is not the kernel (matches in isolation), not granularity, not page
scatter, not MLP, not false sharing. Estimation per thread at 16 threads implies
the loss happens between dispatches (96 MoE barriers per token) or in sustained
in-flight requests, which is not distinguishable without a busy/idle number.

### NEXT ACTION (no code until the number exists)
Add a synchronisation trap to the pool: per-dispatch sum of per-task busy time
against dispatch wall, reported in the MoE trace row as utilisation. If
utilisation < 85% the fix is dispatch structure; if ~100% the fix is per-thread
memory behaviour, and the ceiling above says it is worth at most 1.39x on the
MoE phase (1.14x end to end) — not the 3-4x the earlier dense-model numbers were.

---

## RUN-012 — synchronisation trap: is the MoE loss barrier wait or per-thread memory?

Question (from RUN-011): the residual was not the kernel, granularity, page
scatter, MLP or false sharing, so it hid either "between dispatches" (barrier /
wake latency) or inside sustained per-thread requests. That was not
distinguishable without a busy/idle number. This run builds the number first and
is forbidden from touching the dispatch until it exists.

### INSTRUMENT
`ThreadPool` now times every task body (`steady_clock` around `fn(ctx,idx,id)`,
accumulated per worker slot, summed when `remaining_` reaches zero) and records,
per dispatch: `wall_s`, `busy_s` (sum over tasks, not average), `tasks`, `threads`.
Utilisation = busy / (wall x threads); `moe_par` = utilisation x threads, i.e. the
effective thread count. Gated on `MOKSHA_TRACE`, accumulated over the two MoE
dispatches per layer and printed on the existing row:

```
TRACE stage=decode kernel=MoE GEMV ... moe_util=87.7% moe_par=14.03 moe_busy_ms=2672.57 moe_wall_ms=190.53 moe_threads=16
```

Cost of leaving it on: 57.6 -> 58.0 ms/token at 16 threads (+0.5%), measured with
the trap off and on, two runs each. `tests/test_pool_util.cpp` pins the arithmetic
(tasks counted, wall >= busy/threads, 1-thread reads 100%, heavy dispatch counts
every worker).

### MEASUREMENT — Qwen3-30B-A3B Q2_K, 8 tokens, MoE phase only
| threads | MoE GB/s | Gdot/s | util | moe_par | busy_ms | wall_ms |
|---|---|---|---|---|---|---|
| 1 | 2.87 | 7.92 | 100.0% | 1.00 | 1829.93 | 1829.93 |
| 4 | 10.93 | 30.20 | 96.4% | 3.85 | 1849.52 | 479.85 |
| 8 | 19.90 | 54.96 | 94.0% | 7.52 | 1983.36 | 263.66 |
| 16 | 27.50 | 76.00 | 87.7% | 14.03 | 2672.57 | 190.53 |

### DECOMPOSITION of the 16-thread gap to ideal scaling
Ideal wall = busy/threads. Two separable losses:
- idle (wall - busy/threads): 0 / 17.5 / 15.8 / **23.5 ms** at 16 threads
  = 12.3% of MoE wall. This is barrier, wake latency and caller spin.
- slower per-task work (busy at T threads vs the 1-thread busy, i.e. work that
  grows with contention): 0 / +19.6 / +153.4 / **+842.6 ms of thread-time**
  = +52.7 ms of wall at 16 threads. Per-task busy goes 298 -> 301 -> 323 -> 435 us.

So of the 40% shortfall from ideal at 16 threads, roughly two thirds is per-thread
memory behaviour and one third is dispatch idle. `moe_util` = 87.7% is above the
85% line RUN-011 set for calling it a dispatch problem.

### CORRECTION TO RUN-011
The 22.09 GB/s (72% of the 30.7 GB/s ceiling) was measured at 4 steps, where the
first tokens still carry warm-up. At 8 steps the same phase runs 27.5 GB/s = **90%
of the ceiling**, and end-to-end decode is 58.2 ms/token, not 68. The trap did not
cause this: with it off the run is 57.6-57.7 ms/token. The remaining room is not
28% but ~10%.

### CONCLUSION
The missing throughput is predominantly per-thread memory behaviour; barrier wait
is real, grows with thread count (0 -> 12.3% from 1 to 16 threads) and is the
smaller term. Even a free barrier buys busy/threads = 167 ms instead of 190.5 ms
on a phase that is 41% of the token: **1.14x on the MoE phase, ~1.05x end to end**,
which matches RUN-011's ceiling estimate. Not worth restructuring the dispatch.

### OBSERVATION worth keeping
With 8 tasks of ~50 us the caller claims every task before the workers wake
(measured: 1 claimed thread, utilisation 25%). Utilisation numbers only mean
something for dispatches heavy enough to engage the pool; MoE tasks (~300 us
here) do. A future cheap-dispatch path would need to check `moe_par`, not assume.

## RUN-013 — 2026-12-11 — 4k prefill: where the 92 tok/s went

### BASELINE (Llama-3.2-1B q4_0, 16 threads, ctx 4200, 4096-token prompt)
- prefill 91.98 tok/s (44.5 s), decode at 4k 17.71 tok/s
- TRACE: gemm 16.15 s (3.99 T weight-token dots = 247 Gdot/s), everything else 44 s
- MOKSHA_ATTN_PROF (new): attention 25.3 s of the wall, 256 calls

### FINDINGS
| Rank | Component | Cost | Evidence | Status |
|---|---|---|---|---|
| 1 | attention exp | ~18 s | 2.1 G `std::exp` calls (16 layers x 16 heads x T^2/2), libm, not vectorised | CONFIRMED |
| 2 | attention KV re-read | ~7 s | one task per (token, kv head): every K/V row read+dequant per token | CONFIRMED |
| 3 | GEMM | 16.2 s | 245 Gdot/s, weight bytes 435 GB at 4k = 27 GB/s | CONFIRMED (open) |

### ACTIONS
- Blocked prefill attention (`attn_block_task`): one task owns 16 query tokens for
  one KV head, online softmax, K/V read once per block. 25.3 -> 22.8 s.
- Vector `exp`: `exp_neg8` (6th-order poly + exponent field) in the box kernels,
  used by `softmax_inplace` and by the blocked attention. 22.8 -> 6.5 s.
- `kern::exp_neg_inplace` also shortens the decode softmax.

### RESULT
- prefill 4096: 91.98 -> 175.49 tok/s (+91%), text unchanged and coherent
- prefill 512: 210.37 -> 231.60 tok/s (+10%)
- decode 4k: 17.71 -> 19.55 tok/s; decode 512 ~30-33 (unchanged within noise)
- attention at 4k now 6.5 s of 23.3 s; GEMM is the largest block again

### FALSIFIED THIS RUN
- TB=16 weight tile (halve weight bytes): 175 -> 164 tok/s. 16 accumulator
  vectors spill; the spill costs more than the halved DRAM reads.
- blk=32 query tile (was 8/16): no change at 4k, +10% at 512 (kept, blk=16 for GQA).
- raw KV row pointers in the decode attention: 52.1 -> 51.1 ms/token (call
  overhead was not the decode cost; the KV bytes and the GEMV weights are).

### NEXT (measured, not guessed)
- GEMM: 435 GB of weight reads at 4k = 27 GB/s against a ~50 GB/s box. Two
  workers on the same weight rows with different token halves would halve DRAM
  traffic through L3 sharing; the tile route is closed (above).
- Decode: KV cache is f32; an f16 cache halves the 530 MB/token attention read.

## RUN-014 — 2026-12-11 — granite: the batch path ran different math

### BASELINE
- granite 4.1 3B Q8_0: refused at load. With the refusal bypassed it answered a
  code fence; llama.cpp b13146 on the same file answers " Paris".
- Four scales, rope pairing (NORM/NEOX) and the kv-head mapping were already
  ruled out by direct experiment.

### INSTRUMENT
- tools/granite_ref.py: numpy forward of the whole file from the GGUF (Q8_0
  dequant), prints per-stage mean/std for the last position and the top-10.
- tools/granite_bisect.py: same forward with one candidate bug at a time.
- Reference with the file's own values: top-1 = 12366 (' Paris'), matching
  llama.cpp. So the file and the graph shape are right.

### BISECT (top-1 per variant)
| variant | top-1 |
|---|---|
| base (file values) | 12366 ' Paris' |
| emb_scale=1 | 198 '
' |
| resid=1 | 198 '
' |
| resid on whole stream | 1647 |
| attn scale squared | 1109 |
| attn scale 1/sqrt(hd) | 12366, then 279, 539, 264, 304 |
| rope neox | 12366 |
| kv head = h % nkv | 23 |

The engine's own top-8 was [279, 264, 1101, 539, 198, 304, 7559]: the
1/sqrt(hd) variant's tail, and its first token was 198 ('
'), the resid=1
variant's top-1. Two bugs, not one.

### ROOT CAUSE
1. `attention_batch` / `attn_block_task` hard-coded 1/sqrt(head_dim) and ignored
   `cfg_.granite_attn_scale` (1/64). Prefill ran 8x hotter than decode.
2. The batched prefill's residual adds used `kern::vec_add`, so
   `granite_residual_scale` (0.22) applied on the per-token path only.

### FIX
- Both batch attention paths take the same scale rule as `attention()`.
- `Engine::residual_add_to` applies the family residual scale in the three
  batched add sites.

### RESULT
- granite loads with no refusal, answers "The capital of France is Paris."
  (same as llama.cpp) on both matmul paths.
- llama-3.2-1B q4_0 pp4096 177.36 tok/s (was 175.49), decode 4k 19.43.
- ctest 29/29.

## RUN-015 — 2026-12-11 — q4_0 GEMM: the correction term was the cost

### MEASUREMENT FIRST
- Claim under test: 4k prefill is limited by weight traffic (27 GB/s).
- Refuted: a gemm call reads each weight row once from DRAM and the row (1.9 KB)
  stays in L1 across the token-tile loop, so a 4k prefill moves ~13.6 GB of
  weights (0.5 s at 27 GB/s), not 435 GB. The trace says the GEMM takes 16.3 s
  for 3.99 T dots = 245 Gdot/s = 3.5 MAC/cycle/core against a ~4 MAC/op ceiling
  for this op count. It is op-bound, not traffic-bound.

### TRAP: how much is the correction term?
- Deleting the `-8*d*dx*sum` update (numerically wrong, measurement only):
  173.73 -> 208.99 tok/s at pp4096 (+20%). So the per-token scalar correction
  was a fifth of prefill.

### ACTIONS
- `Int8Side::prod` = d[b][t]*sx[b][t], computed once per gemm call.
- The correction for a whole 8-token tile is now one 8-lane pass over the row's
  blocks (`corr += k * prod[b]`), instead of one scalar correction per token per
  block inside the dot loop. Per token per block the correction went from 5
  scalar ops to 3 per block for 8 tokens (0.4/token).
- Remainder tiles (1..7 tokens) keep the scalar form.

### RESULT (pp4096 / pp512 / decode)
| model | before | after |
|---|---|---|
| Llama-1B q4_0 pp4096 | 177.36 | 186.20 |
| Llama-1B q4_0 pp512 | 231.60 | 257.56 |
| Llama-1B q4_0 decode 4k | 19.43 | 19.50 |
| Llama-1B q5_0 pp4096 | 165.73 | 178.42 |
| granite 4.1 3B Q8_0 pp512 | 70.61 | 67.92 (different kernel, no change) |

### FALSIFIED
- Block-major activation side (8 x 32 B contiguous per block): 175 -> 168.74.
  The 8 separate token streams were already L1-resident; the strided quantise
  writes cost more than the saved lines.
- Earlier this session: TB=16 tile (164), raw KV pointers in decode (+0.9 ms).

### NEXT
- The remaining 5 ops per token per block (load, maddubs, madd, cvt, fma) are
  the q4_0 int8 dot itself; with the correction hoisted, only a wider register
  tile or AVX-512 lowers that count.

## RUN-016 — 2026-12-11 — Q8_0 onto the int8 tile: Granite prefill +41%

### WHY GRANITE DID NOT MOVE IN RUN-015
- Q8_0 ran `Lowering::FMA_Q8_0_BATCH`: dequantise each weight block to f32 once
  and FMA it across the token tile. That is 2 cvt + 1 fma per 8 lanes per block
  for every token, i.e. ~8 f32 ops per 32 weights per token. q4_0 pays ~5.
- So the same 3.6 GB of weights cost granite 30 s of the 4k prefill, not 16 s.

### ACTION
- `WKind::Q8_0` added to the same `w_row_tile` template as the 4/5-bit family:
  row bytes 34, weight bytes at offset 2, no min, no offset term.
- The dot uses the |w| x sign-adjusted form (`sign(w,w)`, `sign(x,w)`) so both
  factors stay in i8 and maddubs pair sums stay under i16; Q8_0 files keep
  qs in [-127,127] or the abs step overflows (qq. the -128 case).
- No correction term exists, so the tile loop is 5 ops per token per block.
- `MOKSHA_NO_Q8_GEMM=1` keeps the old emitter for A/B in one binary.

### BUGS FOUND BY THE UNIT TEST, NOT BY THE BENCH
- First form biased weights to u8 (+128) and paid -128*sum(x) through the
  correction pass: 84.13 tok/s at pp512 but the text gate broke.
- The scalar correction branch ran for TN<8 on Q8_0 (kOff = 16 fallback), so
  every prompt shorter than 8 tokens was wrong. The bench never hit it: its
  first tile is 8 tokens; the prompt "The capital of France is" is 5.
- `test_q4_0_gemm` now covers Q8_0 at nt=5 and nt=13 and a deterministic probe;
  q8_0 matches its GEMV at 0.00000 (the int8 dot is exact, like q5_0/q5_1).

### RESULT
| model | metric | before | after |
|---|---|---|---|
| granite 4.1 3B Q8_0 | pp512 | 67.92 | 95.90 |
| granite 4.1 3B Q8_0 | pp4096 | 53.13 | 69.98 |
| granite 4.1 3B Q8_0 | decode 4k | 6.80 | 6.89 |
| Llama 1B q4_0 | pp4096 | 186.20 | 189.69 |
| Llama 1B q4_0 | pp512 | 257.56 | 255.07 |
| Llama 1B q4_0 | decode 4k | 19.50 | 19.58 |

### TEXT GATE
- Llama q4_0 and granite print the same 12 tokens with batch and GEMV;
  Tiny-Moe Q8_0 (MoE batch) does too. Sweep: 9/9 files, zero refusals.

### NEXT
- Granite decode is 114 ms/token at 512 (3.6 GB of Q8_0 weights) and 145 ms at
  4k (0.74 GB of f32 KV per token). Decode is bandwidth bound; prefill has
  caught up with the q4_0 op count.

## RUN-017 — 2026-12-11 — int8 dot: three candidates measured, all lost

### THE OP MODEL
Per token per block the shared tile does: xv load, maddubs, madd, scalar mul
(dw*db[q]), broadcast, cvt, fma = 7 ops for 32 MAC. RUN-015 measured 208.99
tok/s with the correction deleted against 173.73 with the old scalar form.

### CANDIDATES
| candidate | why it should win | llama pp4096 | granite pp4096 | verdict |
|---|---|---|---|---|
| baseline (committed) | — | 189.69 / 187.64 / 186.91 / 186.33 | 69.98 / 70.03 / 65.77 | reference |
| correction interleaved into the dot loop | same 3 ops per block, fma chain hides behind 8 accs instead of running at its own latency | 186.74 | 65.58 | lost: the live 8-lane cv costs a register, the tile spills |
| scale as a vector (one mul per block) + lane select per token | removes the scalar mul and the broadcast per token, 7 -> 6 ops | 160.67 | 61.77 | lost: vpermps runs on the shuffle port and the dependent chain is longer |
| `#pragma GCC unroll 2` on the block loop | overlap the scalar row unpack with the previous block's dots, no math change | 187.62 | 70.03 | neutral: inside the noise band |

### NOISE BAND
The same binary, same flags, back to back after an hour of runs: llama pp4096
186.33 .. 189.69, granite pp4096 65.77 .. 70.03, decode 4k 19.40 .. 19.73.
Thermal drift on this box is +-3% (llama) and +-6% (granite), so a candidate
must beat that to count. None did.

### ALSO TRIED
- Prefetch of the next tile's weight row: the patch did not apply (anchor
  mismatch) and the run reported as such was the baseline re-measure.

### KEPT
- The tree stays at e3619c2. The q4_0 and Q8_0 tiles keep the separate 8-lane
  correction pass and the scalar scale path.

### WHERE THE REMAINING TIME IS
- `MOKSHA_ATTN_PROF=1` at pp4096: attention 6.607 s of the 21.99 s prefill
  (30%), 256 calls. The dot itself runs at 9.1 MAC/cycle/core on llama 1B
  (15.4 s for 9.0 T MAC over 16 cores) against a 7-op-per-32-MAC ceiling.
- Attention moves 1.1 T MAC in 6.6 s = 21 G MAC/s, about 4x below the dot.
  That is where the next prefill gain is, not in the dot.

## RUN-018 — 2026-12-11 — prefill attention: score pass row-major, +1.7% / +3.3%

### PROTOCOL
Both binaries built before the measurement loop (base = 1e17505, new = the
patch), then alternated base/new/base/new/base per model, pp4096, 16 threads.
No rebuild heat inside the loop.

### CANDIDATE A (rejected): output row held in registers across the segment
`a[i] += p*v[i]` reloaded and stored the whole 512-byte output row per key:
three memory ops per fma. Rewritten as an i-block outer loop holding one ymm
across all keys of the segment (bit-identical order). Measured: attention
6.607 -> 7.096 s, llama pp4096 177.95 against 179.22 in the same round. Rejected:
with head_dim 64 the row already fits in eight ymm registers, so the compiler
held it resident; the extra per-block load/store and the per-block broadcast
made it slower. Reverted.

### CANDIDATE B (kept): score pass row-major
The score pass ran key-major: for each key, every query row in the block,
with a causal check per (key,row) pair and q reloaded per pair. It now runs
row-major with the row's own key bound, so the causal branch disappears, q is
loaded once per row per segment, and each score is still the same `dot_f32`
call on the same operands: every output bit is unchanged by construction.

| metric | base (median of 3) | new (median of 3) | spread |
|---|---|---|---|
| llama q4_0 pp4096 | 183.35 (182.52-184.57) | 186.41 (185.31-191.40) | base range 2.05, gain +3.06 |
| granite Q8_0 pp4096 | 68.70 (68.55-68.84) | 70.98 (70.77-71.18) | base range 0.29, gain +2.28 |
| granite Q8_0 pp512 | 96.21 | 96.51 | inside spread |
| llama q4_0 pp512 | 251.12 | 251.50 | inside spread |
| llama q4_0 decode 4k | 19.58 | 19.66 / 19.92 / 19.71 | decode path untouched |

Attention wall clock: 6.607 -> 6.194 s at pp4096 (256 calls), -6.3%. pp512 does
not move because its key ranges are short, so the branch and q reloads it
removes are a small share there.

### TEXT
Identical on both matmul paths for llama q4_0, granite Q8_0 and Tiny-Moe Q8_0,
including the 13-token prompt; sweep 9/9; ctest 29/29.

## RUN-019 — 2026-12-11 — attention: split measured, both candidates inside noise

### WHERE THE 6.2 s GOES (MOKSHA_ATTN_PROF split, llama pp4096, thread-seconds)
| phase | s | share |
|---|---|---|
| score dots | 44.8 | 41% |
| softmax (max, exp, sum) | 6.3 | 6% |
| AV accumulate | 58.6 | 53% |

AV runs at 1.15 MAC/cycle/core. The floor with 8 loads + 8 fma per key-row (hd
= 64, one ymm row) is ~4 cycles; it measures ~6.9, so the gap is L1/L2 misses
on the 1 MB V span that every query row walks again. Softmax is already small
and it is a serial chain, not a hotspot.

### CANDIDATE A: lane max + running K/V pointers (rejected, no bit change)
- `max_f32` (8-lane max, exact for f32) replaces the one-compare-per-key chain.
- Running pointers replace an integer multiply by the row stride per key.
- Interleaved pp4096: base 189.93 / 187.59 (median 188.76), candidate 189.31 /
  189.51 (median 189.41). Gain +0.65 against a 2.34 spread. Attention 6.179 s
  against 6.194 s. Inside noise, reverted.

### CANDIDATE B: 64-row query block (rejected)
- `bc.blk = 64 / rep` (was 32 / rep) so one K/V row serves 64 query rows.
- Attention 6.292 s, pp4096 188.18. No change: attention is not KV-traffic bound
  at 4k, the KV working set per layer (16.8 MB) already sits in L3.
- Reverted.

### KEPT
- Tree stays at ba171cf. Text, sweep and ctest re-verified on it.

### WHAT WOULD ACTUALLY WIN
- AV needs the V row read once per key for several query rows, but hd 64 is
  eight ymm registers for one accumulator row, so two rows plus V already spill.
  A hd-blocked variant (32 floats at a time, two rows) would fit at ~1.75 ops
  per fma against 2.06 now, worth about 15% of AV = 4% of attention.
- The larger lever is the score pass: `dot_f32` is a cross-TU call that reloads
  q eight times per key. Fusing it with q held in registers changes the
  accumulation order, which the text gate forbids unless dot_avx2's exact
  4-accumulator tree is replicated inside the loop.

## RUN-020 — 2026-12-11 — AV pair blocking: attention 6.19 -> 4.35 s

### STRUCTURE
Before, each query row ran its own AV pass: per key, 8 V loads plus 8 loads and
8 stores of the accumulator row (head_dim 64 = eight ymm), about 2.06 ops per
fma, and a 2 KB-strided V walk per row.
Now `attn_av_pair` keeps two rows of the same token in 8 ymm accumulators and
loads each V block once for both rows: 4 loads + 8 fma + 2 broadcasts per key,
about 1.4 ops per fma. The odd row of a group uses a single-row form. The `l`
sum moved to its own key loop before the AV pass (same order). Segment V is
preloaded when the cache cannot hand out raw rows, so the per-key branch left
the inner loop.

### NUMERICS
Each output element still starts from the rescaled accumulator and adds
p[k]*v[k] in key order with a single fma. Stronger: the text is byte-identical
on both matmul paths for llama, granite and Tiny-Moe, and the 13-token prompts
match.

### MEASUREMENT (prebuilt binaries, alternating base ba171cf / new)
| metric | base median (range) | new median (range) | gain |
|---|---|---|---|
| llama q4_0 pp4096 | 188.26 (187.57-191.80) | 207.82 (206.51-210.72) | +19.56 |
| granite Q8_0 pp4096 | 63.94 (63.86-64.24, steady pairs) | 68.06 (67.14-68.51) | +4.12 |
| granite Q8_0 pp4096 all pairs | 64.09 (63.86-69.90) | 68.29 (67.14-75.60) | +4.20 |
| llama q4_0 pp512 | 252.32 / 220.11 | 255.11 / 220.07 | inside noise |
| granite Q8_0 pp512 | 94.97 / 88.63 | 98.02 / 97.74 | +3.5% |
| llama decode 4k | 19.71 (19.68-19.72) | 19.65 (19.40-19.65) | -0.3%, inside the 19.4-19.9 band |
| granite decode 4k | 6.86 / 7.78 | 7.92 / 7.91 | higher |
| attention wall clock | 6.19 s | 4.35 s | -30% |

The prefill wall time fell by exactly the attention saving (21.8 -> 19.7 s on
llama), so the work did not move into an uncharged stage.

## RUN-021 — 2026-12-11 — fused score dot: attention -32%, prefill inside noise

### CANDIDATE
`attn_score_row` inlines dot_avx2's exact structure: q loaded once into eight
ymm, per key the same four accumulators a0..a3 fed by blocks i, i+8, i+16,
i+24 (i and i+32 for head_dim 64), the same (a0+a1)+(a2+a3) tree, the same
hadd pair, then the scale multiply. Every score keeps its bits; the text on both
matmul paths and the 13-token prompts came out identical for llama, granite and
Tiny-Moe. head_dim is 64 on both models (granite 40/8 heads, llama 32/8), so
the register-held q form applies to both; other head dims fall back to dot_f32.

### MEASUREMENT (interleaved, base 0f5656e against the fused build)
| metric | base | fused | verdict |
|---|---|---|---|
| llama q4_0 pp4096 (3 pairs) | 198.60 / 192.48 / 193.42, median 193.42 | 191.71 / 192.25 / 188.84, median 191.71 | -1.71 |
| llama q4_0 pp4096 with profiler (3 pairs) | median 192.30 | median 194.40 | +2.10, base spread 7.57 |
| granite Q8_0 pp4096 (2 pairs) | 68.60 / 67.26, median 67.93 | 68.62 / 69.17, median 68.90 | +0.97, base spread 1.34 |
| llama q4_0 pp512 | 191.55 / 202.72 | 187.42 / 189.72 | worse |
| granite Q8_0 pp512 | 68.80 / 68.58 | 71.65 / 66.97 | mixed |
| llama decode 4k | 20.36-21.22 | 20.42-21.24 | unchanged |
| granite decode 4k | 7.94-7.96 | 7.95 | unchanged |

Attention dispatch wall clock fell on both models and every run: llama 4.03 ->
2.75 s, granite 13.39 -> 9.15 s (-32%). The prefill total did not follow: on
llama the non-attention time grew by about 1.1 s, and the medians stay inside
the baseline spread. So the fused score dot removes real work (eight q loads and
the call per key) but the saving does not reach the prefill clock on this box.

### REVERTED
Tree back at 0f5656e. Text, 13-token prompts, sweep 9/9 and ctest 29/29
re-verified there. The int8 dot kernel is untouched.

### OPEN
Whatever absorbs the 1.3 s (llama) and 4.2 s (granite) of attention saving sits
outside the attention dispatch. The next step is to time the prefill by stage at
the same granularity (gemm, norm, kv write, dispatch) instead of only attention,
so the next change targets the stage that actually gates the wall clock.

## RUN-022 — 2026-12-11 — pp4096 stage attribution: the GEMM is the wall

### INSTRUMENTATION (committed, MOKSHA_PROFILE=1)
Prof now carries b_norm, b_wo (the wo GEMM), b_head and pre_wall, and prints
`STAGE wall=.. gemm=.. tok=.. attn=.. norm=.. wo=.. head=.. other=..`. The
timers are behind prof_on(), so a normal run pays nothing (checked: no STAGE
line without the env var).

### ATTRIBUTION, pp4096, 16 threads, one run each
| stage | llama q4_0 | share | granite Q8_0 | share |
|---|---|---|---|---|
| wall | 20.508 s | 100% | 59.417 s | 100% |
| batch GEMM (qkv+wo+ffn) | 15.098 s | 73.6% | 41.520 s | 69.9% |
| wo GEMM + residual loop | 1.094 s | 5.3% | 3.697 s | 6.2% |
| attention | 3.991 s | 19.5% | 13.274 s | 22.3% |
| rope + KV store | 0.064 s | 0.3% | 0.180 s | 0.3% |
| RMSNorm loops | 0.026 s | 0.1% | 0.084 s | 0.1% |
| output head | 0.000 s | 0% | 0.000 s | 0% |
| other (embedding, dispatch, sync) | 0.235 s | 1.1% | 0.662 s | 1.1% |

The rows sum to the wall by construction (other is the residual); every
non-GEMM stage except attention is under 1.2% of the wall.

### WHERE THE MISSING 1.3 s WENT
Attention does fall 32% with the fused score dot. The GEMM itself moves between
15.1 and 16.3 s from run to run on the same binary (+-8%), which is larger than
the attention saving, so the prefill median cannot resolve it. The attribution
rules out the cheaper explanations: op idle is at most 1.1% of the wall, KV
writes 0.3%, norms 0.1%, head 0% (only the last chunk computes logits). Nothing
absorbs the saving except run-to-run variation of the GEMM stage.

### THE WALL STAGE
The int8 batch GEMM sets the wall on both models: 73.6% and 69.9%. Llama 1B
moves about 9.0 T MAC in 15.1 s over 16 cores at ~4 GHz = 9.3 MAC/cycle/core,
about 58% of AVX2's 16 MAC/cycle peak, and the kernel already runs five to seven
ops per 32 MAC with 8 ymm accumulator rows. Zen3 has no AVX-512 VNNI, so the
only remaining levers there are the widening formulations killed in 1e17505.

### NO CANDIDATE KEPT
The fused score dot from RUN-021 stays reverted (7172643). No new kernel change
in this pass: the attribution says the next gain has to come from the GEMM, and
the GEMM candidates are the ones already measured and killed.

### NEXT
- Cut GEMM MACs, not GEMM ops: the KV cache is f32 for both models, so granite's
  attention reads 1.7 GB per 4k chunk; a compressed KV would also cut the
  attention stage.
- Or reduce the number of GEMM calls per layer: the QKV trio quantises the same
  normed input three times per layer per chunk (about 0.4 s of the llama run);
  a shared int8 side for the trio would remove that without touching the dot.

## RUN-023 — 2026-12-11 — composite candidate (shared int8 side + fused score row): both pieces lose

Baseline: 3e65a3f (src identical to 0f5656e plus the stage profiler).
Candidate binary: the tree with (a) one shared int8 activation side for the QKV
trio and the gate/up pair and (b) the fused score row from 7172643, rebuilt
once before the loop. Both binaries were built up front and never rebuilt
during the campaign; runs alternate base/candidate inside one loop.

### PIECE A — shared int8 side (DROPPED, numerics)
Arming the side once for the QKV trio removes two of the three
quantize_int8_side passes per layer per chunk. As first wired it broke
numerics: llama printed "The capital of France is is. Don't try!..." and granite
"is is a set of numbers for which we can find a with" on the batch path, while
the MOKSHA_NO_BATCH_GEMM=1 path stayed correct. Cause: arm_side marks the buffer
pointer, and the same (buffer, cols, nt) appears in more than one call site, so
the side could outlive the run it was armed for and be reused after bxb_ had
new contents. The piece was dropped before timing; a use-counted arm (the side
expires after N uses) is the fix for the next pass.

### PIECE B — fused score row (BIT-IDENTICAL, but slower)
attn_score_row keeps the query in eight ymm registers across every key of the
score segment and follows dot_avx2's accumulation order exactly. Numerics: no
token moved. Llama prints the Paris sentence on both matmul paths, granite the
same continuation on both.

### ATTENTION TIME DOES FALL, AND THE GEMM STAGE EATS IT
MOKSHA_PROFILE=1, pp4096, 16 threads:
| stage | 3e65a3f llama | cand llama | 3e65a3f granite | cand granite |
|---|---|---|---|---|
| wall | 20.508 s | 20.901 s | 59.417 s | 59.375 s |
| batch GEMM | 15.098 s | 16.612 s | 41.520 s | 45.111 s |
| attention | 3.991 s | 2.783 s | 13.274 s | 9.377 s |
| wo | 1.094 s | 1.175 s | 3.697 s | 3.954 s |
| other | 0.235 s | 0.248 s | 0.662 s | 0.687 s |

A second candidate run gave wall 19.383 / gemm 15.350 / attn 2.558 on llama and
59.113 / 44.953 / 9.277 on granite: the same exchange, attention down and GEMM
up by the same amount. The attention stage is memory-bound and the GEMM stage is
compute-bound on the same sixteen threads, so the bench reports the freed
attention time inside the GEMM row instead of the wall. The change saves real
work in a stage that does not set the wall.

### INTERLEAVED MEDIANS (7 pairs per model, 16 threads, pp4096)
| | median base | base spread | median cand | cand spread |
|---|---|---|---|---|
| llama q4_0 | 193.96 tok/s | 190.50-196.71 | 190.14 tok/s | 189.02-192.47 |
| granite Q8_0 | 68.60 tok/s | 67.12-70.16 | 69.02 tok/s | 67.36-70.50 |

llama loses 2.0% (candidate below baseline in six of seven pairs); granite gains
0.6%, inside its 4.5% spread. Candidate does not clear the bar on either model.

Controls: pp512 llama 198.69 -> 181.32 tok/s (-8.7%, the fused row hurts the
short chunk); granite 66.50 -> 67.68. Decode (512-token context, 8 steps,
baseline): llama 33.90 tok/s, granite 10.05 tok/s.

### VERDICT
Reverted. The tree is 3e65a3f again; ctest 29/29, four text gates unchanged, 5-
and 13-token prompts exact, nine-file sweep with zero refusals.

### NEXT
- The 4x4 register-hoisted score row costs more than the L1-resident reloads it
  replaces on llama. The next attention attempt should cut K/V bytes, not loads:
  the score pass re-reads each K row once per query head in the group.
- The shared int8 side stays the best GEMM-stage idea (about 0.4 s of the llama
  run) once the arm is use-counted instead of pointer-matched.

## RUN-024 — 2026-12-11 — shared QKV int8 side: bit-identical, +1.4%/+1.8%, still inside the spread

### THE LEVER, WIRED CORRECTLY
One `quantize_int8_side` pass per layer and chunk now feeds wq, wk and wv. The
arm carries a use count and a freshness flag: arming marks the buffers stale,
the first call quantises and consumes one use, the next calls reuse until the
count reaches zero. A stale arm can no longer survive past its run, and a
run whose arm expires falls back to the per-call quantise. The ffn gate/up pair
used the same arm with two uses.

Numerics: bit-identical. Llama prints the Paris sentence on both matmul paths,
granite prints the same continuation on both, the 5- and 13-token prompts are
unchanged. An earlier wiring reused the previous layer's side because the arm
matched only the buffer pointer; that is what produced "is is." in RUN-023.

### STAGE ATTRIBUTION (MOKSHA_PROFILE=1, pp4096, 16 threads, one run each)
| stage | 3e65a3f llama | candidate llama | 3e65a3f granite | candidate granite |
|---|---|---|---|---|
| wall | 20.508 s | 19.976 s | 59.417 s | 59.617 s |
| batch GEMM | 15.098 s | 14.606 s | 41.520 s | 41.786 s |
| attention | 3.991 s | 3.971 s | 13.274 s | 13.230 s |
| wo | 1.094 s | 1.078 s | 3.697 s | 3.688 s |
| other | 0.235 s | 0.236 s | 0.662 s | 0.676 s |

The saving lands in the GEMM row and nowhere else: llama GEMM falls 0.49 s and
no other row moves. Nothing reappears in attention, "other" or idle.

### INTERLEAVED CAMPAIGN (7 pairs per model, 16 threads, pp4096)
| | median base | base range | median cand | cand range | pairs won |
|---|---|---|---|---|---|
| llama q4_0 | 196.23 tok/s | 186.84-197.46 | 198.95 tok/s | 194.52-206.30 | 6 of 7 |
| granite Q8_0 | 68.20 tok/s | 67.45-69.75 | 69.43 tok/s | 68.39-72.78 | 6 of 7 |

Controls: pp512 llama 227.85 -> 250.60 tok/s (+10.0%), granite 72.21 -> 70.60
(-2.2%). Decode: llama 33.33 -> 33.24, granite 10.04 -> 10.07 tok/s.

### VERDICT
Reverted. The medians rise on both models and six of seven pairs favour the
candidate on each, but +1.4% (llama) and +1.8% (granite) are smaller than the
observed per-build spreads (5.4% and 3.4% at baseline), so the campaign rule
does not let the change in. The measured size is the useful part: the QKV
quantise is 0.49 s of a 20.5 s llama run, about 2.4%, and on granite the Q8_0
side quantise is cheaper still, so this lever alone cannot carry pp4096 past
the spread. Neither piece of the composite is in the tree; the fused score row
stays dropped with the numbers in RUN-023.

### NEXT
The GEMM stage needs a change that sizes with the MACs, not with the per-call
overheads: the only remaining levers there are the widening formulations that
1e17505 killed, or fewer MACs (KV compression touches the attention stage too).

## RUN-025 — 2026-12-11 — 12-token weight row tile: bit-identical, 21% slower on granite

The batch GEMM streams each weight row once per token tile (`TB = 8` in
`gemm_kind`). Raising the tile to 12 cuts the weight rows a chunk touches by a
third with no change to the dot order. Numerics are exact: llama and granite
produce the same text as the baseline.

Measurement, pp4096, 16 threads, one run each in the same window:
- llama 194.88 tok/s against the 196.23 baseline median (inside drift);
- granite 54.40 tok/s against the 68.20 baseline median, a 20% loss.

`w_row_tile<12>` needs twelve ymm accumulators plus the load registers, so the
compiler spills. Granite loses badly because its Q8_0 rows are the densest
per byte. The tile goes back to 8; the tree stays at 3f09494.

Box note: the machine runs cooler-window numbers now, llama pp4096 at about
172 tok/s on the same binary that measured 196 earlier today, so any later
campaign must re-baseline inside its own window.

## RUN-026 — 2026-12-11 — two weight rows per activation load: +14.1% llama, +6.3% granite (KEPT)

### WHAT CHANGED
`gemm_kind` walked the weight rows one at a time: for every row it streamed the
whole row and re-read every activation block. `w_row_pair` now takes two
adjacent rows in one pass over the same activation block, so each token vector
is loaded once and feeds both rows. Every row keeps its own accumulators,
its own block scales and its own correction chain in the same block order, so
the output values do not change: the token gates are byte-identical on both
matmul paths, and the five quant families all still run on their quantized
weights (q4_0, q4_1, q5_0, q5_1, q8_0; the sweep loads each one).

The token tile stays at 8 tokens. The pair uses 16 ymm accumulators plus the
load registers, which is the edge of the register file, and it still wins; the
12-token single-row tile from RUN-025 spilled and lost.

### SAME-WINDOW CAMPAIGN (both binaries built in this window, 16 threads)
| | median base | base range | median cand | cand range | gain | pairs won |
|---|---|---|---|---|---|---|
| llama q4_0 pp4096 | 205.08 tok/s | 199.96-206.78 | 234.00 tok/s | 230.33-234.13 | +14.1% | 7 of 7 |
| granite Q8_0 pp4096 | 74.96 tok/s | 72.88-75.21 | 79.67 tok/s | 76.10-80.09 | +6.3% | 7 of 7 |

Controls: pp512 llama 249.79 -> 290.35 tok/s (+16.2%), granite 95.98 -> 102.74
(+7.0%). Decode (512-token context): llama 29.92 -> 30.50, granite 8.65 -> 8.42
tok/s, which is the untouched GEMV path and sits inside its own noise.

### STAGE ATTRIBUTION (MOKSHA_PROFILE=1, pp4096, 16 threads)
| stage | base llama | cand llama | base granite | cand granite |
|---|---|---|---|---|
| wall | 20.5 s | 18.55 s | 54.3 s | 51.60 s |
| batch GEMM | 15.10 s | 12.65 s | 41.52 s | 33.27 s |
| attention | 3.99 s | 4.55 s | 13.27 s | 14.21 s |
| wo | 1.09 s | 0.96 s | 3.70 s | 3.08 s |
| other | 0.24 s | 0.30 s | 0.66 s | 0.80 s |

The batch GEMM itself falls, by 16% on llama and 20% on granite, and the wo
GEMM (same kernel) falls with it. Nothing reappears in "other" or idle; the
attention row moves a little in both directions and is not part of this change.

## RUN-027 — 2026-12-11 — four query rows per V block: +4.3% llama, +1.8% granite (KEPT)

### WHAT CHANGED
attn_av_quad runs four query rows of one token against the same V block, so each
V load serves four rows instead of two. The head dimension is walked in 32-float
blocks with two ymm accumulators per row (eight in all, inside the register
file), then 8-float blocks, then scalars. Every row still adds p[k] * v[k] in
ascending key order per element, so no output value changes.

### SAME-WINDOW A/B AGAINST 1fd3948 (both binaries built in this window)
| | median base | base range | median cand | cand range | gain | pairs won |
|---|---|---|---|---|---|---|
| llama q4_0 pp4096 | 228.53 tok/s | 224.64-233.56 | 238.41 tok/s | 234.59-239.84 | +4.3% | 7 of 7 |
| granite Q8_0 pp4096 | 79.06 tok/s | 76.32-79.46 | 80.50 tok/s | 77.84-80.93 | +1.8% | 5 of 7 |

Llama clears its own spread; granite sits inside it, and the attention row below
is what carries the change there. pp512: llama 290.73 -> 288.07, granite 102.75
-> 102.40, both flat.

### STAGE ATTRIBUTION (MOKSHA_PROFILE=1, pp4096, 16 threads)
| stage | pair llama | quad llama | pair granite | quad granite |
|---|---|---|---|---|
| wall | 18.55 s | 17.06 s | 51.60 s | 49.30 s |
| attention | 4.55 s | 3.82 s | 14.21 s | 12.96 s |
| batch GEMM | 12.65 s | 11.99 s | 33.27 s | 32.37 s |
| wo | 0.96 s | 0.91 s | 3.08 s | 3.00 s |

Attention falls 16% on llama and 9% on granite; the GEMM row moves only with the
box, since this change does not touch it.

### WHERE THE TREE STANDS
Pre-pair baseline 3f09494 to this commit, both measured in their own windows:
llama pp4096 205.08 -> 238.41 tok/s, granite 74.96 -> 80.50 tok/s. The GEMM pair
from RUN-026 and this AV quad are independent: the GEMM change is worth 14% and
6% with the attention change reverted, and the quad adds 4% and 2% on top of it.

## RUN-028 — 2026-12-11 — four rows over four tokens: rejected

`w_row_quad` puts four weight rows over four tokens so the loads per dot fall
from 0.63 to 0.50. Two wirings broke numerics, then the arithmetic was made
exact and it was still slower:
- a four-float correction array received an eight-lane store, so neighbouring
  rows were corrupted (llama printed "the ligha su e l l l l l l");
- with the store narrowed to four lanes the values matched, but the block
  decode cost doubles: four weight blocks now serve sixteen dots where the pair
  serves sixteen dots with two blocks.
Measured in the same throttled window as the reverted baseline: llama 179.25
against 191.57 tok/s, granite 65.20 against 65.81, so it loses on llama and sits
flat on granite. Reverted; the tree stays at 72a4724.

### EVIDENCE THAT THE ROW-PASS FAMILY IS DONE ON AVX2
| shape | loads per dot | result |
|---|---|---|
| 1 row, 8 tokens | 1.13 | baseline before 1fd3948 |
| 2 rows, 8 tokens | 0.63 | +14.1% llama, +6.3% granite (kept) |
| 1 row, 12 tokens | 0.75 | -20% granite (register spill) |
| 4 rows, 4 tokens | 0.50 | -6% llama, flat granite (decode cost) |

Sixteen ymm registers hold either 16 accumulators or 12 accumulators plus the
block decodes; the pair sits at that edge and every neighbour shape loses. The
score pass has the same limit: the exact dot order needs four chains per row, so
two rows already use eight registers and leave nothing for the key stream.

## RUN-029 — 2026-12-11 — vector block scale with lane permute: loses

Idea: the pair loop pays one scalar multiply plus one broadcast per token per
block (`set1_ps(dw * db[q])`). Replace it with one vector multiply per block
(`sc0 = dw0 * load(db[0..7])`) and a single `vpermps` per token to broadcast the
lane it needs. It removes one multiply and one broadcast from every token-block
and keeps the exact value: `dw * db[q]` is rounded once either way.

Two wirings:
- first: the lane table was indexed as `kLaneIdx + q * 8`, which on an `i32[8][8]`
  steps whole rows, so the permute read far past the table. The output was
  garbage ("river bank resins res ins") although the throughput looked 7-10%
  better. The 13-token gate caught it; the 5-token Paris gate did not, because a
  5-token prefill never reaches the 8-token block.
- second: `&kLaneIdx[q][0]` gives the correct lanes and the text matches again,
  but the change is then 9% slower: llama pp4096 175.56-183.75 tok/s against
  194.30-201.12 for the same-window baseline over seven interleaved pairs.

Cause: on Zen3 `vpermps` costs three cycles and a shuffle port, while the scalar
multiply plus `vbroadcastss` it replaces issues two cheap uops that overlap the
FMA chain. The scalar form is already the right code for this CPU.

The tree stays at 72a4724.

### NEXT LEVER, WITH ITS PRICE
Repack weights once per gemm call into a row-pair-interleaved scratch: block b of
rows r and r+1 adjacent, so one 64-byte line covers both rows' 32 bytes instead of
touching two lines. Scratch is one matrix at a time (60 MB on granite), and the
copy costs about 0.2 s per granite prefill. The upside is bounded by the weight
line fetches only: if the loop is not line-bound it will not show.

## RUN-030 — 2026-12-11 — load-time row-pair packed Q8_0 layout: slower

Built the layout lever for real. At first use of a Q8_0 weight in a batch gemm the
engine packs it once and caches it by pointer: block b of rows (2p, 2p+1) becomes
one 64-byte run (`q0[32] q1[32]`), and the block scales go to a parallel half
array, so a pair of rows costs one cache line and the inner loop never re-forms an
address per row. `gemm_q8_0_rep` is `w_row_pair` reading that layout: same eight
int8 lanes, same block sums, same float order, and the text is byte-identical to
the baseline on both models at pp4096 prefill and on the 5- and 13-token prompts.

Two wiring bugs found by the gates before any measurement:
- the task slice offset the scale array by `r0 * nb` while the kernel already adds
  `row0`, so a 16-thread run read far past it and segfaulted; one-thread runs were
  fine because they never slice. Fixed to pass the base pointer.
- row slices must stay even, so the packed path rounds the task chunk up to 2.

Cost and result:
- repack build: 6.2 MB tensor packed in 2.9 ms, one time per tensor. A whole
  granite model needs a second copy of every Q8_0 matrix, so RSS goes 3.4 -> 6.8 GB.
- granite pp4096, same binary, `MOKSHA_Q8_REPACK_OFF=1` against the packed path,
  interleaved: 48.62 -> 42.71 tok/s, 1 pair (-12.2%). The second pair did not
  finish inside the window: the box was at 48 tok/s here against 72 earlier today,
  so each run took over two minutes. Seven pairs were the plan; one is what the
  clock allowed, and I am not calling a single pair a settled number, only a loss.

Why it loses: the packed layout does not remove a load. Two 32-byte loads per
pair-block become two 32-byte loads from one line, so the load count is the same
and only line fetches halve, while the process now streams a second full copy of
every matrix and a second scale stream. Footprint and TLB cost more than the line
saving returns on this part.

Tree back at 72a4724.

### WHAT THIS CLOSES
The batch-GEMM weight stage has now been tried three ways: more rows per load
(kept, +14%/+6%), a wider V tile in attention (kept, +4.3%/+1.8%), and both
non-register levers here (scalar-scale restructure -9%, packed layout -12%).
The loop is load-port and footprint bound, and it is at the point where AVX2 only
moves through structural work. The open lever that is not register-shaped is the
score pass in attention, which is now most of granite's attention time.

## RUN-031 — 2026-12-11 — packed Q8_0 layout, per-shape A/B: loses on both granite shapes

Same binary, `MOKSHA_Q8_REPACK_OFF=1` (un-packed) against the packed path,
16 threads, interleaved per shape, one pair per shape in a fast window.

| shape | un-packed | packed | delta | pairs |
|---|---|---|---|---|
| llama q4_0 pp4096 | 196.63 | 195.71 | -0.5% | 1 |
| llama q4_0 pp512 | 245.04 | 247.64 | +1.1% | 1 |
| granite Q8_0 pp4096 | 66.81 | 57.98 | -13.2% | 1 |
| granite Q8_0 pp512 | 100.48 | 71.64 | -28.7% | 1 |

Llama is q4_0, so it never enters the packed path: its two shapes are the control
and they move by about one percent, which is the noise band for this harness. The
granite losses are far outside that band and point the same way on both shapes.

Sample size: one pair per shape. The plan was seven; the box throttled to 48 tok/s
after round one, so round two never finished. I label these numbers unsettled as
an estimate of the size of the loss, but settled in direction: -13% and -29% cannot
come from the +-1% the control shows, and the packed path is slower at both
granite shapes.

Repack build cost, measured from the REPACK lines: granite packs 100 matrices,
3.4 GB in total, at 2-12 ms each, about 0.9 s once per process. That is small, so
the loss is in the steady-state loop, not in the build.

Stage attribution is not usable from this window: this shell has no `pkill`, so the
harness kept running through the two MOKSHA_PROFILE=1 runs and the gemm stage
(55.91 s un-packed, 66.90 s packed) only follows the wall drift (86.0 s vs 97.6 s).
I did not use that pair as evidence.

Verdict: the layout loses on every shape it touches, so nothing ships. Tree back at
72a4724, no weight type changed.
