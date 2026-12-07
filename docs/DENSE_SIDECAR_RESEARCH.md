# Dense-model sidecar: research review and implementation recommendation

**Research date:** 2026-12-06

**Scope:** How Moksha can make its optional sidecar useful for *dense* GGUF models, particularly CPU batch-1 decode. This is a research/design note, not a claim that a dense sidecar is implemented or already makes models faster.

## Executive finding

The current `.krakenexperts.json` sidecar is an MoE expert-popularity hint. It cannot accelerate a dense model: dense layers have no routed expert IDs, and the dense path does not use `PhysicalStore`'s expert slots or prefetch API. A metadata-only file cannot change this.

The most promising dense sidecar is a **SpQt-inspired, activation-sparsity-aware weight layout plus per-projection thresholds**. The companion artifact must contain a transformed weight payload (or replace the original for the covered matrices), not just a list of hot channels. At decode time, the runtime thresholds low-magnitude activation coordinates and loads only their corresponding weight columns. The transformed layout makes those skipped weights contiguous and skippable at the actual quantization-block granularity.

This is a research lead—not a drop-in feature. Published SpQt results are primarily GPU results, and do not establish a speedup on Moksha's AVX2 CPU kernels. The first step should be an offline quality-and-byte-traffic probe on a real dense model and target CPU. Only if that passes should we build a CPU sidecar format and sparse GEMV kernel.

**Recommendation:** keep the expert-popularity sidecar for MoE; define a separate, versioned dense-sparsity sidecar. Start with decode-only, Q4_K, a small number of dense projections, and conservative sparsity. Keep ordinary GGUF dense execution as the default and fallback. Do not promise 20x: activation sparsity papers report roughly 1.3–1.8x end-to-end on tested GPU configurations, and the new layout is not yet measured on this CPU runtime.

## What Moksha has today

- `Engine::load()` looks for `<model>.krakenexperts.json`, parses per-layer expert IDs, and uses them to hint/prefetch the next MoE layer.
- Dense models (`cfg_.n_expert == 0`) have no expert index/store activity. The parsed popularity list is not useful for them.
- `MOKSHA_ARD=1` currently reports exact-zero counts for the dense FFN down-input and gate. It is a diagnostic only, not a thresholding or weight-skipping path.
- Dense QKV/FFN prefill has a batch path. The dense decode path uses matrix-vector kernels. This research proposal is decode-first; prefill has different compute characteristics and batch-wide masks tend to become less sparse.
- GGUF K-quants are row-oriented: a Q4_K block covers 256 consecutive input columns in one output row. Masking individual activation coordinates while retaining this layout usually still reads the containing weight blocks.

Relevant local files: `src/vm/engine.cpp`, `src/vm/engine.h`, `src/moe/physical_store.*`, `src/kernels/zen3_box.cpp`, `docs/ARD_V0_2_SPEC.md`, and `docs/batched_prefill_plan.md`.

## Research findings

### 1. Magnitude activation sparsity is real, but sparsity alone is not speed

**TEAL** applies a calibrated magnitude threshold to hidden states across the attention and FFN projections. The important systems insight is that a small activation can be treated as zero only if its matching weight column is omitted from memory traffic. TEAL reports 40–50% model-wide sparsity with small reported quality changes in its tested Llama-2/Llama-3/Mistral models, and up to 1.53x/1.8x decode speed on A6000 at 40%/50% sparsity. These are GPU results, not CPU or Moksha results. Its original implementation uses a custom sparse GEMV and column-major weight access; the TEAL repository notes that quantized sparse kernels were not part of its implementation.

TEAL allocates sparsity by block/projection using an error-aware calibration procedure instead of applying one aggressive threshold everywhere. It also reports worse quality at higher sparsity, sensitivity to prefill/attention-sink behavior, and weaker sparsity at larger batch sizes. Therefore Moksha must profile per-projection error and decode separately from prefill rather than copying a global threshold.

### 2. Quantized row-major weights block naive skipping

**SpQt** directly addresses this mismatch. In Q4_K, a superblock packs 256 weights for one output row. If half of an activation vector is masked, those zeros are spread across many superblocks; skipping individual values would still load each block and adds branches. SpQt changes the packing so that quantized blocks are column-aligned: the weights associated with an activation coordinate are contiguous within row bands. Its runtime creates an active-column list and its sparse GEMV traverses only those columns, with load balancing. SpQt keeps the quantized block encoding, but the weights are quantized in a different grouping, so the packed artifact is not simply a lossless index over the original GGUF weights.

The initial SpQt report evaluated Apple GPUs. The later version reports implementation on Apple and NVIDIA GPUs and 1.45–2.15x generation speed at 50% sparsity across its tested devices. These results are encouraging, but are not evidence of an AVX2/Zen3 CPU win. Its key transferable lesson is **co-design the quantized layout and sparse kernel**, not “add a branch around the existing row-major dot loop.”

### 3. Approximation and predictor complexity need explicit gates

**CATS** thresholds the post-SiLU gate output. It reports roughly 15% end-to-end token-latency improvement with a custom GPU kernel, despite 50% activation sparsity in its MLP path. CATS avoids a predictor but must compute the gate projection before it knows which up/down work to omit; this limits the amount of FFN work it can save.

**Deja Vu** uses small learned predictors to estimate important MLP neurons and attention heads, with asynchronous lookahead. Its results show that input-dependent relevance can be predicted, but its overhead and specialized GPU kernels/layout are central to its reported system. Later predictor studies warn that a small predictor FLOP count does not imply small wall-clock cost; per-layer dispatch and memory traffic can erase gains. For Moksha's clean-room CPU runtime, a predictor sidecar is a much larger second step than thresholding measured activations.

**PowerInfer** demonstrates hot/cold neuron placement and prediction for ReLU/ReGLU-style sparsity in a CPU+GPU system. It depends on suitable activation sparsity and a specialized neuron-aware runtime. It is not a drop-in recipe for current dense SwiGLU GGUF models on CPU-only systems.

### 4. Model-free speculation is a separate, exact-output sidecar option

A different meaning of “dense sidecar” is a draft source for speculative decoding. Prompt lookup / n-gram retrieval can draft candidate continuations from the prompt or a corpus and let the target verify them; exact greedy output can be preserved if verification and rollback are implemented correctly. Dense retrieval methods such as DReSD report better acceptance than exact-string retrieval in their experiments. A small neural draft model can also help, but draft cost, model/tokenizer alignment, and extra resident memory matter; a recent small-model study finds drafting overhead can dominate for 1–2B targets.

This approach is orthogonal to sparse weights and safer for output correctness, but it requires a target batch-verification path, speculative KV handling/rollback, and an acceptance/throughput study. It is not the first sidecar change to make in Moksha. Retrieval-based speculation is a good follow-up if target decode remains bandwidth-bound and the workload has prompt/output repetition.

## Recommended dense sidecar design

Separate the two products; do not overload the expert sidecar schema.

### A. `*.moksha.dense` manifest

Versioned manifest with:

- source GGUF content hash and tensor metadata identity (name, shape, type, quantization/block geometry), architecture ID, converter version, and a checksum for every payload extent;
- for each supported projection: threshold/calibration policy, target and achieved sparsity, calibration sample/token count, and the quality metric used;
- weight-layout ID and per-tensor payload offset/size. Unknown version, mismatch, corrupt extent, or unsupported quant type must produce a clean fallback to regular GGUF dense kernels;
- explicit mode bits such as `metadata-only` (diagnostics/thresholds) versus `sparse-payload` (new layout + sparse kernel).

The manifest alone does not accelerate anything. Only the transformed payload plus a kernel that skips its omitted blocks can reduce weight bytes.

### B. SpQt-inspired sidecar payload

For an initial prototype, cover a single well-understood format (Q4_K) and a subset of dense decode projections. Repack by input-column panel/band so that a skipped activation group maps to contiguous payload blocks. Keep outputs partitioned into row bands so worker threads own disjoint output ranges and need no atomics. Store enough scale/min metadata to decode quantized blocks correctly. The converter should be offline and deterministic; compare quantization error against the source GGUF because changing grouping changes quantization error.

Do not yet duplicate every tensor into an alternate layout. Either store only the selected sparse-capable tensors and fall back for the rest, or make a fully converted model a separately named artifact. Quantifying storage overhead and conversion time is part of the go/no-go.

### C. Runtime path

1. After the normalizer/activation is available, build a compact active-column or active-panel list from per-projection thresholds. Fuse this into existing norm/activation work where practical; avoid a separate full-vector pass/dispatch if it costs as much as the saved bytes.
2. Use the list to traverse the new payload. Keep a dense path for low sparsity, small matrices, unsupported types, prefill batches, and all fallback conditions.
3. Preserve output-row partition ownership across threads. On CPU, avoid GPU-style global atomics: each worker computes its row band over the active input panels and writes its own outputs.
4. Measure actual *bytes read*, cache misses, cycles/token and end-to-end tok/s. A predicted zero rate or FLOP reduction is not an acceptance metric.
5. Keep this approximate mode opt-in. It does not promise bitwise logits. Report perplexity and task/generation quality against the same quantized baseline.

## Staged experiment plan and gates

### Gate 0 — Baseline and instrumentation (no new runtime behavior)

On one representative dense GGUF on the intended machine, record decode and prefill separately. For every GEMV/FFN projection, gather activation histograms, TEAL-style threshold sparsity, top-p retained L1 energy, exact-zero fraction, and output relative error from masking. Include multiple prompts/domains, long-context decode, instruction-following, math/code, and the first generated tokens. Compute layerwise and sequence-level output divergence. Benchmark 1/2/4/8/16 workers. Existing `MOKSHA_ARD` zero-count output is insufficient by itself.

**Stop** if model quality collapses at conservative sparsity or if candidate active panels are too numerous to save quantized blocks.

### Gate 1 — Weight-byte feasibility

Using the current row-major layout, estimate how many *complete* Q4_K/Q5_K blocks a real activation mask can skip. This establishes whether the original format is viable. Since random elementwise masks rarely clear entire 256-wide Q4_K blocks, expect little benefit without a changed layout. Compare vector masks, aligned contiguous panels, and blockwise/top-p activation decisions. Do not ship “skip zero lanes” branches that still fetch the same blocks.

### Gate 2 — Offline converter prototype

Build a converter for one format and one projection family. Validate tensor reconstruction, block ordering, bounds, checksums, source-GGUF binding, quantization error, and file-size delta. Compare dense execution from the repacked layout at 0% sparsity to the current dense kernel. If the new layout is already much slower at zero sparsity, sparse-mode gains must overcome that penalty.

### Gate 3 — CPU sparse GEMV

Implement a scalar-reference sparse GEMV and then AVX2 version over the new panels. Test exact arithmetic against the same repacked weights with sparsity disabled; test masked outputs against a scalar masked reference. Benchmark with realistic masks and memory-resident weights. Compare against the current optimized dense kernels, not scalar fallback.

**Go criteria:** reproducible wall-clock win end-to-end, measured reduction in DRAM bytes/token, no regression on dense/fallback models, and quality within a predeclared tolerance across token-level and task-level tests. If the measured hardware is bandwidth-bound and the active-byte fraction is `r`, the speedup of an affected GEMV cannot exceed approximately `1/r` before index/layout overhead; model-level speedup is lower by Amdahl's law.

### Gate 4 — Engine and product integration

Add opt-in `--dense-sidecar path` / model-adjacent discovery only after the artifact and kernel gates pass. Validate manifest hashes before mapping, safely fall back on any mismatch, keep existing behavior unchanged by default, and expose statistics: sidecar hit, active bytes, skipped bytes, sparse-path time, dense fallback time, and quality mode. Keep prefill dense initially; evaluate it independently later.

### Gate 5 — Quality and deployment

Compare dense Q4_K baseline, sidecar at several sparsity budgets, Q3_K/Q4_K size-quality baselines, and the no-sidecar optimized engine. Report perplexity plus task accuracy and deterministic generation outcomes, not only cosine/logit error. Verify diverse prompts, long context, repeated runs, and architecture/tensor mismatch fallback. Approximate sparsity must never be described as exact output preservation.

## Priority decision

1. **First:** add a no-behavior-change profiling tool for dense projection sparsity, per-projection output error, and potential whole-panel byte skipping. Use real GGUF and the Zen3 target; do not tune based solely on the two-core sandbox.
2. **If data says yes:** prototype a SpQt-like, Q4_K, decode-only layout sidecar and CPU row-band sparse GEMV.
3. **Separately:** explore model-free prompt/n-gram draft sidecars for exact target outputs, but only after batch verification and KV rollback are available.
4. **Defer:** per-layer neural predictors, ReLU conversion, and dynamic layer skipping; they add training/compatibility/quality risk and are not needed to establish whether dense activation sparsity can pay.

## Primary sources

- Wang, Shu & Lin, **Practical activation sparsity for quantized LLMs on personal devices / Enabling Dynamic Sparsity in Quantized LLM Inference**, arXiv:2511.04477 (v1/v2, 2025–2026). https://arxiv.org/abs/2511.04477
- Liu et al., **Training-Free Activation Sparsity in Large Language Models (TEAL)**, arXiv:2408.14690, ICLR 2025. https://arxiv.org/abs/2408.14690 and code: https://github.com/FasterDecoding/TEAL
- Szatkowski et al., **Universal Properties of Activation Sparsity in Modern Large Language Models**, arXiv:2509.00454, ICLR 2026. https://arxiv.org/abs/2509.00454
- Lee et al., **CATS: Contextually-Aware Thresholding for Sparsity in Large Language Models**, arXiv:2404.08763, COLM 2024. https://arxiv.org/abs/2404.08763
- Liu et al., **Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time**, arXiv:2310.17157. https://arxiv.org/abs/2310.17157
- Song et al., **PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU**, arXiv:2312.12456. https://arxiv.org/abs/2312.12456
- Elhoushi et al., **LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding**, arXiv:2404.16710. https://arxiv.org/abs/2404.16710
- Gritta et al., **DReSD: Dense Retrieval for Speculative Decoding**, arXiv:2502.15572. https://arxiv.org/abs/2502.15572
- Mainardi et al., **An Empirical Study of Speculative Decoding for Small Language Models**, EACL 2026. https://aclanthology.org/2026.eacl-long.255/
