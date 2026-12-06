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
