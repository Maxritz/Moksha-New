# Paper survey: what fits a CPU-only AVX2 engine, and what does not

Date 2026-12-11. Scope: the 50-paper list supplied by the maintainer, checked
against this box (Ryzen 9 5900XT, Zen 3, AVX2 + FMA3 + F16C + BMI2, no
AVX-512, no VNNI, no AMX, no GPU, 96 GB RAM) and against our measured
bottlenecks: prefill 85 tok/s against llama.cpp 400 (compute-bound at
211 GFLOP/s), decode at 4k context 17.5 against 49.8 (f32 KV, no tiling).

## Usable on this box

| paper | what to take | effort | expected gain | note |
|---|---|---|---|---|
| T-MAC 2407.00088 | 1-bit-plane table lookup with `PSHUFB` instead of multiply-accumulate, AVX2 path | 1-2 weeks | Q1_0 decode 1.3-2x, PQ2_0 1.1-1.3x, Q4_0 1.0-1.2x | needs a one-time repack to a LUT-centric layout; row-major GGUF nibbles kill the gain |
| Vec-LUT 2512.06443 | one LUT shared by N parallel tokens | 1-2 weeks | ternary prefill 2-3x, up to 4.2x | tested on Ryzen 7 5800H (Zen 3, AVX2), already in llama.cpp; batch-1 decode sees nothing |
| BITCOS 2609.16338 | bitmap plus compacted signs, `2-z` bits per weight for ternary | 3-7 days | PQ2_0 decode 1.05-1.18x | cheapest experiment; its AVX2 kernel uses AVX-VNNI-INT8, so a `vpmaddubsw` fallback is needed here |
| CACPU 2610.38809 | two-level cache blocking for causal prefill attention | medium | +1-3% at 4k, +2-5% at 8k | attention is a small share at 211 GFLOP/s; AVX2 port needed |
| HiNa-MoE 2610.05123 | NUMA-aware expert task split; decode MV recast as MM | 1-2 weeks for the split | +10-30% on multi-socket only | AMX micro-kernels are unavailable on Zen 3; single socket means no gain |
| SpecMD 2602.03921 | Least-Stale eviction for an expert cache | 3-5 days | 0 while 70 GB fits in 96 GB | only matters if we cap the cache or see reclaim |
| Replay-semantics audit 2608.07911 | measure cache policies with event-atomic replay | 2-3 days | 0, prevents false wins | adopt as the benchmark protocol |
| Cascade 2506.20675 | utility gate that turns speculation off when it loses | low, once drafting exists | avoids 1.5x slowdowns | principle only; GPU evidence |
| AMTP 2610.28619 | online control of the draft horizon | medium, needs MTP heads | 0-10% decode | its experiments disable KV, so the 4k cost model does not transfer |
| Post-training MTP heads 2610.00888 | train MTP heads after pretraining | high, needs training | 5-15% decode estimate | we cannot train here; relevant only if a model ships heads |
| Unified-memory expert tiering 2612.15161 | one DRAM copy per expert plus MTP drafts | n/a | 30.0 with drafts, 17.6 without on DGX Spark | confirms drafting pays: +70% decode |

## Not usable here (blocked by hardware or by training)

ExaGEMM (new ISA), TeLLMe v2 (FPGA), IsoMoE (AVX-512 BF16 + GPU), StrataFlux
(GPU + SSD streaming), DynaExq (CUDA), PolyQ (re-quantisation pipeline, no
speed claim), Fiddler / HybriMoE / TriMoE / Myla / Ostinato / ATSInfer /
MoE-Infinity / SSD-LLaMA / Tideway / FreeToken / CECAR / Bevy / FusionML /
BigMoMo / Specter / SP-MoE (all GPU-hybrid), HeteroMosaic and
Transition-Aware Dispatch (iGPU/NPU), NUMA-Torch (single socket here: its own
control result is 0.59x), Streamed CPU prefill (AVX-512 FP8 + GPU), TierKV /
mzCache / py-kvcache / LM-CXD (mobile, CXL, or disk tiers we do not need),
EdgeLLM-Nano (negative result), SEED / BitNest / AdaptiveSD (retraining or a
negative CPU result), RLX (runtime rewrite, no CPU win).

## What this means

1. Our prefill gap is the linear GEMM, and T-MAC/Vec-LUT are the only papers
   in the list that attack it on AVX2. Vec-LUT is first because it was
   measured on Zen 3 and is in llama.cpp already.
2. Our Q1_0 and PQ2_0 decode are unpack-bound, which is exactly T-MAC's case.
3. Nothing in the list fixes decode at 4k context: the lever there is our own
   f16 KV plus tiled attention, then CACPU-style blocking on top.
4. Drafting pays (unified-memory tiering: 17.6 -> 30.0 tok/s with MTP), so the
   MTP head is worth wiring once the CPU numbers are level.

## Order

1. int8-dot Q4_0 GEMM (our own kernel, target prefill 85 -> 250+).
2. f16 KV + tiled attention (target decode at 4k 17.5 -> 40+).
3. Vec-LUT for ternary prefill; T-MAC for Q1_0/PQ2_0 decode.
4. BITCOS prototype for PQ2_0 decode.
5. MTP head execution, then the Cascade utility gate.
6. ROCm backend, after the CPU backend is level.
