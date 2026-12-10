# MOKSHA

**A clean-room, demoscene-grade Mixture-of-Experts (MoE) GGUF inference engine engineered from scratch for `<16 GB` RAM laptops and `<12 GB` RAM phones across Linux, Windows, and Android.**

Zero Python. Zero `ggml` / `llama.cpp` / PyTorch / ONNX Runtime code. Zero AVX-512 or server AMX dependencies. Model state and every decode-path buffer are sized once at load; text encoding uses a transient scratch vector.

---

## Target Hardware & Platform Envelope

| Target Tier | Baseline Silicon & Instruction Set | Usable RAM Budget | Storage & GPU Path |
|---|---|---|---|
| **<16 GB Laptops** *(Windows 11 / Linux)* | **Intel Core Ultra 5 135H** (Meteor Lake) & **235U** (Arrow Lake): Hybrid P + E + LPE cores, **AVX2 + FMA3 + F16C + BMI2** *(strictly NO AVX-512, NO AMX; AVX-VNNI is detected but never required)*. Also runs on **AMD Zen3** (AVX2+FMA3+F16C+BMI2, no VNNI) via the integer-dot kernels in `src/kernels/zen3_box.cpp` | ~11.5–12.0 GB *(on 16 GB system)* | PCIe Gen4 NVMe (`io_uring` / Win32 `IoRing`) + UMA Zero-Copy **Intel Arc Xe-LPG / Xe-LPG+** (Vulkan 1.3) |
| **<12 GB Phones** *(Android / Linux ARM64)* | **ARMv8.2-A** NEON + `dotprod` (`sdot`/`udot`) + `fp16` + `vtbl` LUT baseline; runtime dispatch to **ARMv8.6/v9 `i8mm`** (`smmla`/`ummla`) | ~6.5–7.0 GB *(12 GB phone)* / ~3.0–3.5 GB *(8 GB phone)* | UFS 3.1 / 4.0 (`preadv` / `io_uring` + `POSIX_FADV_DONTNEED`) + UMA **Adreno / Immortalis / Mali** (Vulkan 1.3) |

Measured under a hard cap rather than inferred from arithmetic: see
[docs/MEMORY_PRESSURE.md](docs/MEMORY_PRESSURE.md). At 32K context the q4_0 KV
ring needs **1.34 GB of commit and 8.4 GB resident** (fp32: 8.4 GB / 15.4 GB, so
it cannot fit this tier); held under page pressure it keeps bit-identical logits
at 1.42 tok/s, which is the cost of a model that cannot stay resident.

---

## Core Architectural Breakthroughs (Synthesized from `arxiv-ML-Techs`)

1. **Dual-Regime Zero-Double-Buffering Expert Streaming (`Strata` + `SSD-LLaMA` + `Kraken-x` lessons):**
   - **Regime A (Zero-Copy Mapped + `STRATA_IO_PREFETCH` Lookahead-2):** When the expert pool fits within ~1.35× free RAM, executes quantized AVX2 integer-dot kernels directly in-place over mapped GGUF pages warmed by 8 async `MADV_WILLNEED` threads — **zero `WARM` copy buffer, zero `memcpy`, 100% of free RAM holds unique experts**.
   - **Regime B (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING` + `QD=24–48` Batched `io_uring`/`IoRing` DMA):** When models far exceed RAM, bypasses OS page cache (`0 B` duplicate cache) and coalesces scattered `(gate, up, down)` extents at high queue depth (`2.5–4.5 GB/s` vs `~590 MiB/s` at `QD=1`), backed by a 12 KiB L1-resident `uint16_t` slot table, next-use slot eviction (LFU fallback), and frozen prefill voting.
2. **Bit-Identical Deterministic Routing & Paging (`PSR` `2610.34721`, `2607.28097`):**
   Splits the MoE cache into a pure mathematical **Logical Cache `L`** (driven by `Fate` adjacent-gate lookahead and `Pre-Attention` predictors) and a timing-only **Physical Store `P`**, paired with canonical ascending-`expert_id` FP32 reductions. Paged runs at 25% RAM produce **0-byte logit difference** vs. 100% RAM-resident runs (**Gate B**).
3. **Phase-Bifurcated Execution + `MTP` / Suffix-Lookup Amortization (`PDScope`, `MoE-CORE`, `Strata`):**
   - **Prefill (`N > 1`):** **Layer-Major Expert Sweep** buckets all prompt tokens by expert per layer — loading each active expert from flash **at most once for the entire prompt** (one expert pass per layer, not per chunk, since the whole-prompt pass; dense projections run as batched GEMMs, the routed step as the exact per-token GEMV chain).
   - **Decode (`N = 1..4`):** Flattens all `top_k` expert row blocks into one lock-free `(expert, 64-row)` work queue across all physical P+E cores, streams cold misses via `PREFETCHNTA`, and verifies 3–5 draft tokens per pass (**MTP head + context suffix lookup**) for a **1.6×–2.2× tok/s boost**. The neural half of this now exists (see [Speculative decoding](#speculative-decoding-dspark-drafter)) and measured **0.9×** here, because verification still costs one target forward per token; the multiplier above is the design target, not a measurement.
4. **Demoscene In-Register SIMD Microkernels (`Vec-LUT`, `T-MAC`, `PolyQ`, `BITCOS`):**
   Quantizes input activations once per sub-layer (`Q8_0` + pre-summed zero-point offsets) and evaluates compressed GGUF weights directly in registers via **AVX2 integer dot** (`vpmaddubsw` + `vpmaddwd`, no VNNI required) on x86 and **`sdot`/`smmla` + `vqtbl1q` LUTs** on ARM64, with single-pass fused `Gate + Up + SwiGLU`. The activation is quantized **once per GEMV** and shared across all thread tasks and all `k` experts (`box::quantize_q8_0_sums` + `box::gemv_q`), so parallel decode never re-quantizes the same vector.
5. **SIMD-Vectorized `TurboQuant` (`turbo3`) + `Roto4` (`roto4` / `roto3`) KV Compression (Evolved from `Kraken-x`):**
   Seeded sign-flip + in-register Fast Walsh-Hadamard rotation (`<q, k> = <Rq, Rk>`, zero key/value unrotation during attention!) paired with **Gaussian $N(0,1)$ Lloyd-Max codebooks and block-RMS $\sigma$ scaling** (`3.56×` at `roto4`, `4.57×` at `roto3`, `5.12×` at `turbo3`), decoded in **1 `vpshufb` + 1 `vpdpbusd` cycle per 32 dims** — freeing **2.5–5.0 GB of RAM** directly into resident MoE expert slots!

---

## Planning & Specification Documents

- **[`docs/ARCHITECTURE_PLAN.md`](docs/ARCHITECTURE_PLAN.md)** — Complete clean-sheet architecture, `arxiv-ML-Techs` paper-by-paper synthesis (adoptions, adaptations, and explicit rejections), 135H/235U & ARM64 microarchitecture design, subsystem specs, and Gates `F0 / 0 / M0 / A / B / C / S`.
- **[`docs/MERITS_APPROACH_AND_LIMITATIONS.md`](docs/MERITS_APPROACH_AND_LIMITATIONS.md)** — Orthodox C++20 vs. Rust rationale, exact memory/roofline throughput math across 8 GB phone, 12 GB phone, and 16 GB 135H/235U laptop tiers, and 12 candid physical/algorithmic limitations.
- **[`docs/ARD_V0_2_SPEC.md`](docs/ARD_V0_2_SPEC.md)** — Merged **Activation Relevance Directory (ARD v0.2)** research specification: staged `Track A (Exact-Zero) -> Track B (Stateless Screens & Certificates) -> Track C (Persistent Directory)` ladder, coupled $B=256$ panel proposal, explicit mathematical/sampling caveats, and byte-matched / wall-clock-matched falsification gates (`ARD-0..ARD-6`).
- **[`docs/BUILD_ROADMAP.md`](docs/BUILD_ROADMAP.md)** — Clean-room source tree layout, cross-platform zero-dependency build structure, and Phase 1–5 implementation sequence.
- **[`docs/SPEC_DECODE_PLAN.md`](docs/SPEC_DECODE_PLAN.md)** — Why `--spec` is 0.82x greedy and what would have to change: the break-even arithmetic for a batched verification pass, the four designs it rules out, and four gates with numbers. A design note with no code behind it.

---

## Status

- [x] **Stage 1: Research Digestion & Master Architecture Plan**
- [x] **Stage 2: Core Arena, x86-64 PAL (Linux + Windows), & GGUF Parser** — *Phase 1 shipped; async rings not yet*
- [x] **Stage 3: Deterministic `L` + `P` MoE Engine & Gate B Bit-Exact Proof** — *Gate B passes at 25% / 50% residency*
- [~] **Stage 4: AVX2/FMA Kernels + Gate A** — *every format the loader admits has an AVX2 kernel except `IQ3_XXS`/`IQ3_S`/`IQ1_M`/`TQ1_0`/`TQ2_0`/`ROCMFP6`/`ROCMFP2`, which stay scalar; ARM out of scope*
- [~] **Stage 5: CLI, engine, KV cache** — *FP32 or Q4_0-compressed (`--kvq4`) KV; the bytecode VM, turbo3/roto4 rotation and Vulkan are not implemented*

---

## Where this stands, and what is left

This section is a full read of the tree at `810352a` against every claim in this
file, plus one build and one `ctest` run (**27 / 27 pass**). The engine
half of the plan is real and gated; the platform half is not written. Each row
names the code that answers it, so a row can be checked instead of believed.

| Subsystem | State today | Where |
| --- | --- | --- |
| Decoder forward | llama-style blocks, Gemma 4, `qwen35`/`qwen35moe` (Gated DeltaNet + full attention), `gpt-oss` (YaRN, attention sinks), `deepseek2` (MLA), `inkling2_loop`, `nemotron_h`, `bitnet` | `src/vm/engine.cpp`, `src/gguf/arch_registry.cpp` |
| Expert store | slot ring, LFU and next-use victims, pinning, `--bake 4/8`, chunked copy on an overlapped handle | `src/moe/physical_store.cpp` |
| Quantised GEMV | AVX2 integer-dot for the K-quant set and IQ2/IQ1 part, PTQ1_0 with an AVX-512F row-2 form | `src/kernels/dispatch.cpp` |
| KV cache | FP32, or Q4_0 blocks at 7.1x less (`--kvq4`), per-slot geometry and window rings | `src/kv/kv_cache.cpp`, `tests/test_kvcompress.cpp` |
| Prefill | batched dense projections, one routed expert pass per layer over the whole prompt (default; `MOKSHA_PREFILL_LAYER=0` keeps per-chunk) | the batched-prefill table below |
| Speculative decode | DSpark drafter, token-identical output, 0.82x wall | `src/vm/dflash.cpp` |
| I/O | `pread` batches, plus one `FILE_FLAG_OVERLAPPED` handle for expert chunks | `src/pal/pal_windows.cpp` |
| Gates | 27 ctest cases, several of them model-gated; Gate B on two real checkpoints and a looped run | `CMakeLists.txt`, `tests/` |

### What the trace says is left

The 2048-token prefill at `--ram-gb 6` on the 21.2 GB MiniCPM is the hardest
case measured here, and its own trace ranks the work that remains (16 threads,
after the chunked copy, 85.1 s of prefill):

| component | share of prefill wall | time |
| --- | --- | --- |
| `ffn-gate-up` — routed expert gate/up GEMV | 42.1% | 35.8 s |
| `linear-projections` — dense q/k/v and SSM matrices | 20.4% | 17.3 s |
| `full-attn-body` | 15.0% | 12.7 s |
| `linear-output` + `full-attn-projections` | 14.6% | 12.4 s |
| `linear-conv` + `linear-state` — the recurrent tail | 7.0% | 6.0 s |
| expert acquire — the chunked copy | 3.3% | 2.8 s |

In the order that limits the goal:

1. **Bytes of expert weight per token.** `ffn-gate-up` streams 27.2 GB of expert
   payload across the prompt. A larger ring, a smaller slot or more reuse across
   neighbouring positions are the only things that remove bytes; the copy that
   moves them is already 190 µs per 2 MB expert and 3.3% of the run.
2. **The dense weights, read once per token.** They are 27.8% of prefill here,
   and baking them is measured: 1.16x, but it changes the greedy text, and the
   precision-preserving subset is worth 0% inside run-to-run noise.
3. **Attention at long context.** 15.0% at 2048 positions and growing with the
   context; the full-attention layers are O(n) and FP32, with no retrieval or
   sparse index, and only the model's own sliding window is implemented.
4. **KV compression past Q4_0.** The ring is 7.1x smaller than FP32 and is what
   lets 32K context fit 1.34 GB of commit instead of 8.4 GB; turbo3/roto4 would
   be the next step and has no code.

Still absent, and each one either refuses at load or has no code at all:
`io_uring`/`IoRing` with `O_DIRECT` and queue depth 24–48 (`src/pal/` has
`pread`, `mmap` and advice only), ARM NEON/`i8mm` (no second kernel family),
Vulkan (no GPU path), turbo3/roto4 KV rotation and its codebooks, split (2D)
expert tensors, chat templates, SentencePiece unigram encoding, and a
speculative decoder that is faster than plain greedy.

---

# Implementation (v0.1.0)

This branch turns the plan into a working x86-64 engine: it loads real GGUF
files, routes a top-k MoE per token, streams expert slabs from disk, and
produces bit-identical logits whether the experts are resident or paged.

## What is implemented

| Subsystem | Location | State |
|---|---|---|
| Static arena (zero malloc in the model path) | `src/core/arena.*` | done |
| Hybrid CPU/ISA detection (P/E, AVX2/FMA/F16C/VNNI/BMI2) | `src/core/topology.*` | done |
| Spin-then-futex worker pool, row-parallel GEMV | `src/core/threadpool.*` | done |
| JSONL telemetry | `src/core/telemetry.*` | done |
| Linux PAL (mmap, pread, fadvise, meminfo) | `src/pal/pal_linux.cpp` | done |
| Windows PAL (VirtualAlloc, ReadFile+OVERLAPPED, section map) | `src/pal/pal_windows.cpp` | done — cross-compiled for x86-64 Windows and run under Wine |
| Zero-copy GGUF v2/v3 parser + arch mapper | `src/gguf/*` | done |
| GPT-2 byte-level BPE tokenizer (GGUF merges) | `src/tokenizer/tokenizer.*` | done |
| Deterministic sampler (greedy/top-k/top-p/min-p/seed) | `src/tokenizer/sampler.*` | done |
| Scalar oracle for every format below + AVX2 GEMV (F32/F16/BF16/Q8_0/Q4_0) | `src/kernels/*` | done |
| Expert extent index, packed 3D layout | `src/moe/expert_index.*` | done |
| Logical Cache `L` + Fate co-selection predictor | `src/moe/logical_cache.*` | done |
| Physical Store `P`: zero-copy + slot arena + next-use/LFU eviction | `src/moe/physical_store.*` | done |
| Decoder forward pass (GQA, RoPE, QK-norm, shared expert) | `src/vm/engine.*` | done |
| Public C ABI | `include/moksha.h`, `src/moksha_api.cpp` | done |
| CLI, bench probe | `tools/*` | done |
| Gate 0 / A / B tests, synthetic MoE GGUF generator | `tests/*` | done |

## Build

Zero dependencies beyond a C++20 compiler and pthreads.

```bash
make -j            # g++ / clang++; builds CLI, bench and the test binaries
make test          # Gate 0 (parser, tokenizer), Gate A (kernel parity), Gate B (determinism)

# or, with CMake:
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

Two gates need a model and report themselves as skipped (exit 77) without one:
`test_logits_ref` compares per-position distributions against a llama.cpp dump
(`MOKSHA_LOGITS_MODEL`, `MOKSHA_LOGITS_GOLDEN`), and `test_spec_identity` runs the
CLI twice at temperature 0 and requires `--spec` to commit exactly the token ids
plain greedy decode commits — taken from the `[ids]` line the CLI prints when
`MOKSHA_DUMP_IDS` is set, not from the decoded text, because two different ids can
decode to the same bytes. Set `MOKSHA_TEST_MODEL`/`MOKSHA_TEST_DRAFTER` in the
environment, pass `--model`/`--drafter`/`--cli` when running it by hand, or pass
`-DMOKSHA_TEST_MODEL=… -DMOKSHA_TEST_DRAFTER=…` once at configure time to get it
into `ctest`, and `test_logits_ref` takes the same pair as
`-DMOKSHA_LOGITS_MODEL=… -DMOKSHA_LOGITS_GOLDEN=…`. Neither gate can pass
vacuously. Both are configured here and both pass: the logits gate on
Llama-3.2-1B Q8_0 measures a worst |dlogp| of **0.09 nats** against a tolerance of
0.75 (it measured 6.58 before the RoPE pairing was fixed — see below). The dump
came from this box's own `llama-server`; §12 of `docs/AUDIT_AND_ROADMAP.md`
records how the divergence was found.

`test_cli_turns` drives the same CLI through two interactive turns (the prompts
go in on stdin) and requires the second turn's logits to match a fresh
single-turn run of the same prompt bit for bit. The number it compares is the
`[logits]` line the CLI prints when `MOKSHA_DUMP_LOGITS` is set: an FNV-1a over
the whole vocabulary at prefill and after every decoded step, so one turn is one
hash and equal ids are not enough to pass. This is the gate for the per-turn
`reset()`: on a hybrid-recurrent model the short-convolution and delta-rule state
carries into the next turn unless it is cleared, and turn two then answers from
state turn one left. It takes `-DMOKSHA_TURNS_MODEL=…` (default:
`MOKSHA_TEST_MODEL`) and skips, with exit 77, when no model is configured.

A second, fast case runs the same gate over a 3-token prompt
(`tests/golden/llama32-1b-q8_0_short.logits`, `test_logits_ref_short`, about a
second): three positions, so the key counts are 1, 2 and 3 — 0.033 nats at one
key, 0.069 at two, 0.092 at three. Both runs print
the worst error **per key count** below the per-position table, so a fix can be
shown to close a bucket rather than move an aggregate. The short golden's own
configure switch is `-DMOKSHA_LOGITS_GOLDEN_SHORT=…` (the model is shared with
the long case).

A fourth gate is the MiniCPM hybrid MoE (`test_logits_minicpm`,
`-DMOKSHA_MINICPM_MODEL=…`, tol 0.750 nats). It failed at 4.32 nats at position
0 even where rope is the identity, and the layer probe below found why: the
qwen35moe graph in llama.cpp passes `norm_w = true` hard-coded to `build_moe_ffn`,
while the converters write no `qwen35moe.expert_weights_norm` key, so trusting
the metadata left the top-8 weights unnormalised — every routed expert scaled by
0.247. The arch registry now forces it on, and the gate reports 0.248 nats worst
(33% of tolerance).

`MOKSHA_LAYER_DUMP=<path>` (with `MOKSHA_LAYER_DUMP_POS` and
`MOKSHA_LAYER_DUMP_N`) is how that was found: it appends one line per activation
node — position, layer, node, element count, mean, std, min, max, and the first
and last three values — which compares directly with the `sum =` and printed
values of `llama-eval-callback` on the same prompt. The last three values are
there because a sum cannot see a wrong element order: a permuted vector sums the
same. Layer 0 of MiniCPM-V-4.7 matched llama.cpp up to the point where the
weights were missing their normalization: embedding, attn_norm, qkv, conv
(+SiLU), the delta-rule output, its gated norm, and the shared expert all agreed,
and only the routed part was 4.4x low.

`tools/layer_diff.py lec.txt dump.txt` joins the two logs on `l_out-<layer>` and
prints, per layer, the relative difference of the sum and the first/last three
element deltas. With the normalization fixed, no layer diverges: the worst edge
delta over the whole stack is 0.059 at layer 6, against `l_out` magnitudes of 6
to 35, and the end-to-end norm is 4% to 18% off on individual elements. That is
accumulated quantisation noise amplified by routing, not a layer that starts it.

A third gate checks the **expert path against ground truth** rather than against
itself. `tests/golden/qwen3-4b-instruct-2507-q4km-dense.logits` is the logits
of the upstream dense Qwen3-4B-Instruct-2507 Q4_K_M; the model under test is
`StanzaAPI/qwen-moe-stream`'s exact reformat of that checkpoint, whose FFN has
been re-laid out as 8 routed expert slices behind a uniform router (all 8
selected, down projections scaled by 8), i.e. the same function expressed as MoE.
`test_logits_moe8_resident` and `test_logits_moe8_paged` (`-DMOKSHA_MOE8_MODEL=…`)
compare one against the other only in the sense that both must reproduce the
dense dump: the paged case runs the same ids through the bounded ring at
`--ram-gb 2` (56 slots for 288 experts, so it evicts). Measured: argmax identical
at 12/12 positions, top-8 overlap 95/96, worst |dlogp| **0.6592 nats**
(87.9% of tol), mean renormalised top-8 KL **0.00098** — the reformat's own card
quotes 0.00135 mean KL and 96.47% same top token from F16-vs-Q4_K_M round-off.
The two dumps are also byte-identical to each other (`moksha_logits --paged` vs
resident: 115 identical lines), which is paged == resident on real weights with
evictions actually happening.

On Windows the same commands work with MinGW-w64 (or MSYS2) in `PATH`:
`make` emits `*.exe` and links the C++ runtime statically, and CMake needs a
standard cross toolchain file (`CMAKE_SYSTEM_NAME Windows`, the
`x86_64-w64-mingw32-*` compilers). MSVC (`cl.exe`) is **unverified**: the
`_M_X64`/`_MSC_VER` guards and the `/arch:AVX2` option for the AVX2 unit are in
place, but no MSVC toolchain was available to compile it.

## Run

```bash
./moksha_cli --model model.gguf                       # interactive
./moksha_cli --model model.gguf --prompt "Once upon" --tokens 128 --threads 4
./moksha_cli --model model.gguf --prompt "hi" --paged --copy --slots 64
./moksha_cli --model model.gguf --drafter draft.gguf --spec --prompt "Once upon" --tokens 128
./moksha_cli --model model.gguf --inspect             # GGUF tensor table (works for unsupported archs)
./moksha_bench --model model.gguf --threads 4 --paged --copy --slots 64
./moksha_bench --model model.gguf --paged --copy --slots 16 --evict lfu --steps 24
```

`moksha_bench` prints loads/hits/misses/evictions, an FNV-1a fingerprint over the
logits of every step, and the two routing rates the eviction hint lives or dies by
(cross-token reuse at the same layer, cross-layer Fate lookahead). That is what
makes the paged-vs-resident and policy-vs-policy comparisons below checkable
instead of asserted.

Four hashes, because one number cannot answer four different questions:

| field | covers | use it to ask |
| --- | --- | --- |
| `fingerprint` | every logit of the whole vocabulary, raw bits, at the prefill and after each decoded step | "did one bit in 248k floats move" |
| `fp_pre` | the same, prefill snapshot only | "did the prompt pass move, or a later step" |
| `fpnum` / `fpnum_pre` | top-8 `(id, logprob rounded to 1e-4)` at the same snapshots | "did a number that decides the next token move" |
| `fpout` | the emitted token ids only | "**is the answer the same**" |

`fingerprint` covers logits and nothing else: not routing, not cache hits, not the
KV bytes. So it cannot move for a reason outside the numbers, and it is stricter
than any dump — a logits dump shows six decimals and top-8, while this hashes all
248,144 floats to the last bit. Equal `fpout` is what "same output" means.

A `fingerprint` that differs while the tokens do not is real and sub-print. The
prompt pass is deterministic — same hash across repeats and across 8 and 16
threads at one chunk size — but not bit-identical across chunk sizes. Measured on
MiniCPM-V-4.7-35B-A3B, `--ram-gb 6`, 128-token prompt, `MOKSHA_PREFILL_BATCH`
64 / 16 / 1: `fp_pre` `ca418c4460fd1c78` / `ec35db51869569f5` /
`584f2191ac4f6dc7`, `fpnum_pre` different in all three, `fpout`
`fab448b13c1f616a` in all three. Chunking changes the reduction shape — attention
over the chunk, and the log-sum-exp over the vocabulary — and that moves the last
digits, not the output. `moksha_logits` cannot see this: it prefills one token and
then evals the rest singly, so it never runs a multi-token batch.

`--paged` streams experts through the slot arena; `--copy` selects Regime B
(copy into slots) instead of Regime A (execute over the mapping) and implies
`--paged` — copy mode has no meaning while running resident from the mmap.
Omitting both runs fully resident from the mmap.

`--ram-gb N` fits the entire load into N GiB instead of this machine's free
memory, which is what makes a 16 or 32 GiB target reproducible on a bigger box.
The budget is spent in a fixed order: dense (non-expert) weights come off the top
because they are read from the mapping on every token and cannot be streamed;
the KV ring and the expert ring then share the rest, KV capped at a third and the
ring taking the remainder — at most one slot per `(layer, expert)`, so the ring
never grows past the model. If the experts do not fit the reserve, the engine
streams them in copy mode by default, because resident mode on an over-budget
model only thrashes the page cache. A *dense* model bigger than the budget is
refused by name rather than run at a crawl, since streaming cannot shrink it.
Both tools print the breakdown (`budget = dense + kv + ring + scratch`).

`--kvq4` stores the KV ring as Q4_0 blocks (7.1x smaller than FP32) and
dequantizes one block inside the attention loop. Measured on GIGABATEMAN-7B Q8_0
at 16 threads, commit demand is 329 MB at `--ctx 4096` against 1211 MB in FP32,
and 1341 MB at `--ctx 32768` against 8394 MB, at the same decode rate inside
noise (4.65 vs 4.54 tok/s at 4K, 4.58 vs 4.59 at 32K). The logits are not
bit-identical to FP32, because Q4_0 rounds a 32-element block, so
`tests/test_kvcompress.cpp` bounds the drift instead of asserting equality:
compressed paged == compressed resident to 0 bytes, and FP32-vs-kvq4 relative
drift under the 10% gate (0.091 recorded). A model whose `head_dim` is not a
multiple of 32 cannot use 32-wide Q4_0 blocks, and the engine now says so instead
of quietly spending 7.1x the KV memory the flag asked about: `--kvq4 needs a
head_dim that is a multiple of 32; this model's head_dim is 24, so the KV ring
stays FP32`. See [docs/MEMORY_PRESSURE.md](docs/MEMORY_PRESSURE.md).

Two bench flags are easy to confuse. `--ctx N` is the number of positions
**reserved**; `--ctx-tokens N` repeats the prompt until it is N tokens, so it is
prompt **length**. On the 21 GB model below, `--ctx-tokens 4096` is a 4,096-token
prefill: 359 s at 16 threads and about 300 s at 8 (measured, both exit 0), against
40 s for `--ctx-tokens 512`. That is slow work, not a stall, and a timeout shorter
than the prompt can make it look like a hang.

**The qwen35 recurrent tail now runs on the pool.** MiniCPM-V-4.7's 30
Gated-DeltaNet layers advanced their state, ran the depthwise conv and the gated
norm on the calling thread, one token at a time. Those three loops touch only
disjoint slices — one v-head of the state, or one channel of the conv — so they
are now pool tasks: 32 v-head tasks for the delta rule and the gated norm, and
contiguous channel ranges for the conv. Each task keeps the serial summation
order for its own slice, so the numbers do not move: the same `fingerprint`,
`fp_pre`, `fpnum`, `fpnum_pre` and `fpout` as the serial build at 512 tokens /
`--ram-gb 6` and at 2048 tokens / `--ram-gb 8`. The delta-rule pass also runs one
read plus one write per state row instead of three sweeps over the same row.
The trace lists the depthwise conv and the delta rule as two rows, `linear-conv`
and `linear-state`, because the conv is the larger of the two and summed into one
row it hid the state. Traced at `--ctx-tokens 2048`, `--ram-gb 8`, 16 threads, the
two rows now read `linear-conv` 3,965 ms (5.4% of prefill wall, 64.5 µs per
layer-token) and `linear-state` 2,624 ms (3.5%, 42.7 µs). Together they went from
571 to 107 µs per layer-token, 32.0% to 8.9% of prefill wall, and prefill from
109.6 to 71.6 s (18.69 to 28.61 tok/s). The run that produced the split rows
measured 74.0 s of prefill at the same fingerprint as before
(`dff317992500734e`, `fp_pre aaedd96da0c0be6b`).
At 512 tokens / `--ram-gb 6` the same change takes prefill from 31.3 to 19.1 s.

**A paged miss is now copied as 128 KiB chunks over the pool.** A CRT handle on
Windows is synchronous, so two reads on it run one after the other; that is why
an earlier chunked attempt across the pool made acquire slower, 1.41 to 2.63 s.
The store now opens a second handle with `FILE_FLAG_OVERLAPPED` and copies each
missing expert with one pool task per 128 KiB chunk (16 tasks for a 2 MB expert),
so the chunks are in flight together. Traced at `--ctx-tokens 2048`, `--ram-gb 6`,
16 threads: acquire went from 4.00 to 2.78 s (272 to 190 µs per copy, 1.44x, two
runs each) and prefill from 87.2 to 85.4 s. The prefill difference is close to
the acquire saving and inside this machine's run-to-run spread (the same baseline
read 75.0 s in an earlier session), so the acquire line is the result. The five
fingerprints do not move: the chunks write the same bytes to the same places.
`prefetch()` takes the same handle now: its one task per predicted expert used to
read on the synchronous handle, where Windows runs the reads one after another.
Measured on Qwen1.5-MoE-A2.7B Q4_K_M, `--paged --copy --slots 200` with eight
pinned experts per layer, two runs each side: `prefetched 168`, `loads 960`,
`6201.9 MiB` read, and all five fingerprints identical before and after, so the
change moves no number. That run is not disk-bound, so no timing is claimed for
it; the handle only matters while several prefetches are in flight at once.

Measured here (Ryzen 9 5900XT, 96 GiB installed), 21.2 GB
MiniCPM-V-4.7-35B-A3B Q4_K_M — 40 layers, 256 experts top-8 — 16 threads:

| `--ram-gb` | mode chosen | ring | peak RSS | decode |
| --- | --- | --- | --- | --- |
| 16 | paged/copy (automatic) | 5693 slots = 13.68 GiB | **15.70 GiB** | 6.66 tok/s (150 ms/token) |
| 32 | resident/mmio (fits) | — | 5.6 GiB touched | 7.35 tok/s |

The 16 GiB column is a 21.2 GB model on a budget a third smaller than itself with
no evictions in the measured run (`loads 1953, evictions 0`): the ring is bigger
than the token's working set, which is the point of sizing it from the budget
instead of from a fixed fraction of free RAM. An 18.7 GB *dense* model at
`--ram-gb 16` is refused: `17.40 GiB of dense weights exceed the 16.0 GiB budget;
expert streaming cannot shrink a dense model`.


**Measured: reading ahead of the layer is a loss here.** Issuing the next
layer's predicted expert reads *during* the current layer, on a dedicated I/O
thread, instead of the default synchronous read at the start of the layer that
needs them, was built and measured on disk-bound hardware, then removed: a run
that is already bounded by the disk loses from it. A/B on the 21.2 GB
MiniCPM-V-4.7-35B-A3B above, `--ram-gb 6` (1532 slots, 838 evictions), 16
decode tokens, 16 threads, `MOKSHA_PROFILE=1`:

| read-ahead guess | decode | expert wait (`acquire=`) | bytes read speculatively |
| --- | --- | --- | --- |
| none (read at the layer start) | **7.65 / 7.77 tok/s** | 0.83–1.14 s | 0 |
| next layer, top-8 guess | 5.93 / 5.84 tok/s | 1.70 / 1.72 s | 9.6 GiB |
| next layer, top-16 guess | 5.15 / 5.13 tok/s | 2.22 / 2.24 s | 14.4 GiB |

The reason is precision, not plumbing. The Fate predictor's cross-layer guess hits
**26.9%** of the experts the next layer actually uses (1475/5488 on this run), so
speculating 8 experts reads 9.6 GiB to save 4.2 GiB of demand — 2.2× the bytes at
top-8 and 3.3× at top-16. On a workload that is already disk-bandwidth-bound,
those extra reads take the bus from the mandatory misses: expert wait roughly
doubles and decode drops by a quarter. Hiding read latency only pays when the disk
is idle; here it never is. The lever that did work is fewer bytes per token (a
bigger ring from the same RAM budget), not earlier requests. Both variants gave
bit-identical logits (115 identical lines on the exact-MoE reformat at
`--ram-gb 2`), because residency never reaches routing or reduction order, so the
loss was pure I/O and the code is gone rather than kept behind a switch.

**Measured: the layer-start Fate prefetch reads nothing either.** The default
path turns the Fate prediction into a synchronous read at the start of the layer
that needs it. `--no-prefetch` on `moksha_bench` turns every speculative read off
(both the Fate list and the sidecar's popularity list), so the two settings differ
only in whether that read happens. A/B on the same 21.2 GB MiniCPM at
`--ram-gb 6` (1532 slots, 399 evictions), 16 decode tokens, 16 threads, two runs
each: default **6.83 / 6.86 tok/s** with expert wait **0.830 / 0.837 s**;
`--no-prefetch` **6.82 / 6.83 tok/s** with **0.834 / 0.832 s**. Loads, misses,
evictions and bytes read are identical to the byte (1931 / 1931 / 399 / 3524.9
MiB), and the store's own counter says `prefetched 0` in both.

The reason is visible when the guess is traced: over 89 prefetch calls holding
911 predicted experts, **all 911 were already in the ring**, so the prefetch had
nothing to read. The Fate table's top entries are a layer's most-selected experts,
which are exactly the ones the ring holds from the previous token; in copy mode
prefetch also only fills *free* slots, so it can never take the place of an
expert the demand path was about to miss. The same holds at `--ram-gb 4` (700
slots, 476 evictions) and `--ram-gb 8` (2364 slots): `prefetched 0`. So the
layer-start prefetch buys 0 tok/s here, and the switch stays as the way to show
that rather than as a way to make a run faster.

**Follow-up: the predictor was not the only limit.** Two better guesses were
measured offline on a 87-token trace of the same model (selections dumped per
layer, guesses scored against what the next layer really chose):

| guess for layer L+1 | hit rate (8 guesses, 8 experts) |
| --- | --- |
| Fate co-selection, as shipped | 31.9% (engine counter; 32.1% replayed) |
| most-selected experts of that layer | 45.4% |
| cross-layer transition table, smoothed | 63.0% |
| next layer's router on the current residual (willow-v2's method) | **82.5%** |

The router guess ran inside the engine for the trace: 22 325 of 27 064 actual
experts covered over 3 383 records, with no layer mismatches. It costs one extra
router multiply per layer per token, and measured 7.86 / 7.87 tok/s against
8.13 / 8.00 with it off (~2.5%).

So accuracy is no longer the reason read-ahead loses, but it is also not enough
to bring it back. The default prefetch reads only into *free* slots, and at
`--ram-gb 6` the ring is full (399-946 evictions), so it issues no read at all
whatever the guess: a 82.5% guess and a 31.9% guess both yield `prefetched 0`.
The path stays removed. A retry would have to reserve a small window of slots
for guesses to land in (or evict for them), and use the router guess; that is a
different design, not a better table.

**Measured: residency pinning works where prefetch did not, and it has a floor.**
Prediction is dead because a full ring cannot take speculative reads, but a
pinned expert is never evicted, so it does not need a free slot. The experiment
dumps the per-layer selection counts of a run and then keeps the N most-selected
experts of every layer resident (the store skips a kept expert when it picks a
victim, and residency never reaches routing or reduction order).

Both tools take this as flags, and the environment form still works:

```shell
# 1. count what a first run selects
./moksha_bench --model M.gguf --ram-gb 8 --steps 64 --expert-count counts.txt
# 2. re-run with the 50 most-selected experts of every layer kept resident
./moksha_bench --model M.gguf --ram-gb 8 --steps 64 --expert-pin counts.txt:50
```

| flag | env | meaning |
| --- | --- | --- |
| `--expert-count PATH` | `MOKSHA_EXPERT_COUNT` | write `layer expert selections` lines, one per selected `(layer, expert)` |
| `--expert-pin PATH[:N]` | `MOKSHA_EXPERT_PIN` | keep the `N` most-selected experts of every layer (default 8) pinned, reading the counts file |

A flag wins over its environment variable, and both are load-time and cache-only:
they decide which experts sit in the ring, never what a forward pass computes, so
the logits fingerprint cannot move. Pinning needs a slot ring, so it needs
`--paged` or `--ram-gb N`; on a resident load the tool says so and pins nothing.
The pin never takes more than 85% of the ring, and on a looped model it pins only
the loop span, because that is the part that runs again.
21.2 GB MiniCPM-V-4.7-35B-A3B, `--ram-gb 8` (2 364 slots), 71-token prose
prompt, 64 decoded tokens, 16 threads:

| kept per layer | slots kept | misses | evictions | bytes read | decode | prefill |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (today) | 0 | 8 756 | 6 396 | 16.74 GB | 7.11 / 7.08 tok/s | 9.11 |
| 16 | 640 | 7 729 | 6 007 | 16.01 GB | 7.31 | 9.41 |
| 32 | 1 280 | 6 669 | 5 585 | 15.22 GB | 7.45 | 9.71 |
| 50 | 2 000 | **5 495** | **5 131** | **14.40 GB** | **7.66** | **10.13** |

Pin 50 removes 78% of the repeat loads (3 261 of 4 179) and 37% of all misses,
for +7.7% decode and −14% bytes. The logits fingerprint is identical in all four
runs (`658d81e56aaf37df`), as a cache-only change must be.

The floor is the cold pass. The 64 decoded tokens plus the prompt touched 4 577
distinct (layer, expert) pairs, and each one has to be read at least once, so
4 577 of the 8 756 misses cannot be removed by any residency policy; the ceiling
for an infinite pin is 47.7%, and the table reaches 37.2% while the pinned
slots also shrink the rotating part of the ring (2 364 → 364 slots at pin 50).
The in-sample coverage of the picks explains the shape: the top 16 of a layer
carry 56.3% of its selections, the top 32 74.3%, the top 50 85.8%.

**The same lever on a looped model pins only the loop span.** Inkling-2-Mini runs
layers 6..17 three times per token over the same expert tensors, so a slot that a
span layer filled on the first pass is still the right slot on passes 2 and 3.
When `--loops` is above 1 the pin only marks the span (single-pass layers keep
turning the ring over). 26.4B UD-Q2_K_XL, `--ram-gb 6` (886 slots), 32 decoded
tokens, 16 threads:

| kept per span layer | pins | misses | evictions | bytes read | decode | prefill |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 3 123 | 2 237 | 8.00 GB | 4.84 tok/s | 4.92 |
| 16 | 192 | 2 859 | 2 165 | 7.82 GB | 4.90 | 4.94 |
| 32 | 384 | **2 506** | **2 004** | **7.32 GB** | **4.90** | **5.24** |

Pin 32 removes 19.8% of the misses and 8.7% of the bytes, but only 1.2% of decode
time, and the reason is visible in the same table: 3 123 misses against 3 072 expert
slabs is one cold pass over the whole file, so this run was never disk-bound. The
logits fingerprint is identical in all three rows (`f7d13cd293309bc8`), which is
what a residency change has to show. The loop span is the right place to pin, but
at this budget the bytes are not what a token waits on.

**At `--ram-gb 16` there is nothing to pin.** The same prompt and model get a
5 693-slot ring, load 4 574 experts once each and evict **zero**, at 8.25 tok/s
decode and 16.1 GiB peak RSS: the misses are cold loads, not re-loads. The pin
lever only exists on a budget where the ring turns over, which is `--ram-gb 6`
to `--ram-gb 8` for this file.

**Batched prefill keeps the expert step per token.** On qwen35moe every dense
projection of a layer now runs through the batch GEMMs — the hybrid recurrent
layers' conv and gate matrices, and the full-attention q/k/v/wo matrices — while
the routed expert step stays one token at a time, because each token picks its
own eight experts. MiniCPM-V-4.7-35B-A3B Q4_K_M, `--ram-gb 8`, 16 threads:

| prompt | per token | batched | change |
| --- | --- | --- | --- |
| 512 | 10.58 tok/s | **15.91** (15.71 on a repeat) | +50% |
| 2 048 | 10.39 | **16.25** | +56% |

Decode is untouched by the prefill path (8.28 and 7.45 tok/s at 512 and 2 048). The
logits are **bit-identical** to the per-token path: 40 positions x top-8, max
|dlogit| = 0, same top-1 at all 40 positions. The batch panels had to be widened
to the widest row any stage writes, because a hybrid model's conv projection is
wider than one expert: sized on the expert width alone, the 512-token prefill
segfaulted inside `moe()`.
**Measured: grouping a chunk's experts by expert removes a third of the reads and
no time.** `MOKSHA_PREFILL_GROUP=1` routes a prefill chunk first, takes the union
of its selections, loads each of those experts once and pins them for the length
of the layer, so the per-token expert step hits a resident slot instead of
re-reading an expert that another token of the same chunk already read. 2048
tokens, `--ram-gb 6`, 16 threads, three runs each side:

| | expert loads | expert bytes | evictions | prefill |
| --- | --- | --- | --- | --- |
| per token (today) | 14 548 | 25 814.6 MiB | 13 016 | 87.0 / 85.9 / 85.9 s |
| grouped by expert | 9 603 | 17 136.5 MiB | 8 071 | 86.6 / 85.0 / 86.9 s |

33.6% fewer bytes and 38% fewer evictions buy no measurable time: 85.8 s against
86.3 s is inside this box's run-to-run spread. The trace says why. `ffn-gate-up`
is 34.4 s of that run and fell only 1.6% (34.4 to 33.8 s), while the staging pass
itself costs about 3.8 s of router GEMVs and its own reads (it shows up as
`unclassified`, 0.7% to 4.9%), which is where the saving goes. The expert step is
bound by arithmetic over weights that are already resident, not by the re-reads.
So it is a switch, not a default: `MOKSHA_PREFILL_GROUP=1` turns it on. The five
fingerprints are identical in all eight runs.

**Measured: the expert step is bound by its weight stream, so one read now serves a
group of chunk tokens.** Thread count settles what the step waits on: `ffn-gate-up`
takes 46.0 s at 4 threads, 27.2 s at 8 and 18.7 s at 16, so 4x the threads buys
2.5x the work — a bandwidth ceiling, not a kernel that needs tuning. The bytes are
re-read because the step runs per token: the same expert's weights stream again for
every token of the chunk that picked it, and a 64-token chunk picks only 14-35
distinct experts, so each one is asked for by about 25 tokens. `moe_batch()` moves
the expert loop outside the token loop: route the chunk, then read each expert's
gate/up pair and its down matrix once for up to four of those tokens. 2048 tokens,
`--ram-gb 6`, 16 threads, two runs each side:

| | expert misses | expert bytes | prefill |
| --- | --- | --- | --- |
| per token (`MOKSHA_PREFILL_EXPERT_GROUP=1`) | 14 548 | 25 814.6 MiB | 88.1 / 86.7 s |
| grouped, 4 tokens per read (default) | 10 003 | 17 815.1 MiB | 82.2 / 77.0 s |

7.8 s off the prefill: 87.4 s to 79.6 s, 8.9%, and the two ranges do not overlap.
The byte counter falls 31% and then stops moving, which is not a bug: it counts
loads through the store, the down matrix was already acquired once per expert per
group, and its saving is in reads the counter never saw. The time shows it. Grouping
gate/up alone measured 3.5%; adding the down matrix took the same change to 8.9%.
A 512-token check reads 21.4 s to 19.2 s (10.3%). It helps more when the ring is smaller, where the
expert step is a larger share: at `--ram-gb 4` the same 2048 tokens go 88.8 s to
75.7 s (14.8%), with 55 036 loads and 98 169.8 MiB before against 21 704 loads and
38 696.2 MiB after, and the same five fingerprints.

The five fingerprints are identical in every run, at 512 and at 2048 tokens. Nothing
in the numbers can move: routing is `moe()`'s own code on the same router output,
`moe()` already sorts the selection by expert id before it accumulates, so visiting
experts in ascending order keeps each token's adds in the order it had, and each
token's routed sum builds in its own buffer. The grouped kernels (`gemv_q4_K_q_nt`
for gate/up, `gemv_q6_K_q_nt` for down) keep `gemv_q4_K_q`'s and `gemv_q6_K_q`'s
accumulator sets and order per token, so this is the same arithmetic with fewer
reads, not a batched approximation. Anything `moe()` does that the batch path cannot
reproduce exactly (dense FFN, per-expert bias, SOFTMAX_WEIGHT gating, bake, weight
loops, a dump path) makes it decline, and the per-token loop runs instead.
`test_gemv_nt` is the gate on those two kernels: it runs each one at 2, 3 and 4
tokens and compares every token's row against the single-token kernel bit for bit,
so a wrong per-token scale or a reordered add fails in 0.01 s, not only in the
end-to-end fingerprints.
`MOKSHA_PREFILL_EXPERT_GROUP` takes 1 to 4.

Eight tokens per read was tried at the same `--ram-gb 4` and the same 2048 tokens,
two runs each: 71.0 / 72.0 s against 68.7 / 71.1 s for four. The byte counter does
not fall either, 38 821.4 MiB and 21 780 loads against 38 696.2 MiB and 21 704, so
the win is spent at four tokens. Eight also need more live accumulators than the
registers hold, which costs more time than the shorter read saves. The 8-wide
kernels were removed after the measurement, so the setting stays at 1 to 4.

**Measured: a wider prefill chunk halves the expert loads.** The expert step
re-reads an expert once per chunk of a layer, and the ring holds 700 slots for
10 240 (layer, expert) pairs, so a layer's experts are mostly gone before its
next chunk runs: 21 715 loads for 10 240 pairs. A chunk of 256 tokens makes each
load serve four times as many tokens of that layer. 2048 tokens at `--ram-gb 4`,
16 threads, two runs each side:

| chunk | expert loads | expert bytes | prefill |
| --- | --- | --- | --- |
| 64 tokens | 21 704 | 38 696.2 MiB | 67.13 / 65.83 s |
| 256 tokens (default) | 9 701 | 17 316.1 MiB | 62.04 / 61.90 s |

6.8% off the prefill (66.5 s to 62.0 s) and the two ranges do not overlap, 55%
fewer loads and bytes, and the five fingerprints are identical. It costs no
memory: 256 is the width the batch panels were already reserved at, so the ring
stays at 700 slots. 512 tokens was tried as well: 6 618
loads and 11 819.4 MiB, but 65.38 s, slower than 256, so the wider chunk loses
more elsewhere than the shorter read saves. The width is not raised further
because the panels are reserved at 256; `MOKSHA_PREFILL_BATCH` clamps it for the
A/B, 1 to 256.

**Measured: the layered pass now covers the whole prompt, so chunk width no longer
changes the reads.** The chunked path above still reads an expert once per (layer,
chunk). The layer-major path stages each chunk's ffn inputs and runs one expert
pass for the layer over every prompt token. On Qwen3-4B-MoE8 (36 layers, 8 experts,
all selected), 16-slot ring, `--paged --copy`, 8 threads, 600 tokens, `--steps 0`:

| chunk width | expert loads | expert bytes | prefill |
| --- | --- | --- | --- |
| 256 | 288 | 5 130.0 MiB | 33.7 s |
| 64 | 288 | 5 130.0 MiB | 32.2 s |

288 is 36 x 8 experts: one read per (layer, expert) for the whole prompt. Before the
whole-prompt pass the same two runs read 832 and 2 736 loads (14 820.0 and 48 735.0
MiB), i.e. once per (layer, chunk), at 49.1 s and 59.4 s. The logits fingerprint is
`4d4289cd200a22cd` in all four runs. At 4K on the 30B Q2_K at a 512-slot ring the
layered prefill falls from 564.1 s to 370.8 s and from 599 704 loads to 2 858.
**The shared expert gets the same treatment.** It still ran once per token inside
the batch path, and a timer around that loop put it at 4.01 / 4.08 s of the 39-40%
expert step: one seventh of the step and 5.6% of the whole prefill. Its gate/up
pair and its down matrix now serve the same group of four tokens through the same
two kernels, which reads each of them once instead of four times. Same setup, 2048
tokens at `--ram-gb 4`, 16 threads, two runs each: the shared expert falls to
2.21 / 2.22 s, the expert step to 26.47 / 26.63 s (38.3% / 38.6% of the prefill),
and the prefill itself from 71.73 / 72.48 s to 68.65 / 69.61 s, 4.2%. The five
fingerprints are identical. It is not the 4x of the read count: the router GEMV,
the SwiGLU and the weighted add still run per token, and only the matrix reads
became shared.

**Where the 4 GiB prefill goes.** The same trace, 2048 tokens at `--ram-gb 4`
with 16 threads, one run of 72.46 s:

| component | share | time |
| --- | --- | --- |
| `ffn-gate-up` (the whole routed expert step) | 38.4% | 27.84 s |
| `linear-projections` (DeltaNet qkv, gate, alpha, beta) | 18.2% | 13.16 s |
| `full-attn-body` (the full-attention layers) | 17.3% | 12.57 s |
| `linear-output` | 7.8% | 5.67 s |
| `full-attn-projections` | 7.5% | 5.47 s |
| `linear-conv` | 5.7% | 4.12 s |
| `linear-state` | 3.9% | 2.84 s |
| everything else | 1.1% | 0.80 s |

The expert step is the largest single cost and the attention body is second. A
second run of the same trace put them at 39.2% and 18.3%, so read the shares as
one point either way. Inside the expert step the gate/up and down GEMVs are 63%
of it, at about 7 multiply-adds per byte of expert weight.

`--loops N` (optionally bounded by `--loop-begin`/`--loop-end`) applies
weight-tied looping: every layer in the span is executed N times over the same
weights, which is how looped / Universal-Transformer-style checkpoints are
trained (arXiv:2610.40325 studies the design trade-offs). It is a runtime switch
only — a loop count cannot be inferred from tensor shapes, so a model that was
not trained with looping will produce different, not better, output. Each extra
pass needs its own KV rows for the span, so looping all layers twice doubles the
KV budget per position and halves the context that fits. `loops=1` is the plain
decoder bit-for-bit; `tests/test_loop.cpp` gates that, and it was re-checked on
two real files (identical logits fingerprint with and without `--loops 1`). On the
same files `--loops 2` is deterministic and paged equals resident bit-for-bit, a
span of `1..5` produces different logits from the full span (so the span really is
applied), and bad geometry is refused at load with a specific message rather than
clamped: `loop count 65 exceeds the supported maximum 64`, `loop span [3, 30) is
empty or outside the 12-layer model`.

`--evict lfu|next-use|least-stale` chooses the slot victim once every expert slot
is live. `lfu` (default) ranks every live slot by LFU with aging; `next-use`
additionally refuses to evict a slot holding an expert the running layer needs or
the Fate predictor expects, then ranks the survivors the same way; `least-stale`
ignores frequency and the hint and evicts the slot whose expert was touched
longest ago, so a slot read once and never again leaves before one still in use.
All three are cache state only, so `tests/test_evict.cpp` asserts that every
slot/policy configuration stays bit-identical to the resident run. On synthetic
pools the next-use hint is a wash when the predictor can name every expert
(`+1.3%` misses at 4 experts) and a win when it is a minority (`-1.7%` overall,
`-7.8%` at a 24-slot ring, but `+6.6%` at 8 slots, on 32 experts with top-4
routing). Least-stale measured `+1.2%` misses on the 4-expert toy and `+0.3%` on
the 32-expert pool, and it reads more than LFU on the 30B file at both rings, so
it stays a flag and is not a candidate for the default. **On both real checkpoints
next-use is now a wash** — see
[Measured on real checkpoints](#measured-on-real-checkpoints-next-use-vs-lfu).

30B Q2_K, 300-token prompt, 16 decode steps, 8 threads, `--paged --copy`:

| victim rule | misses at 512 slots | misses at 1024 slots |
| --- | --- | --- |
| `--evict lfu` | 5 424 | 4 007 |
| `--evict next-use` | 5 421 (-0.06%) | 4 005 (-0.05%) |
| `--evict least-stale` | 5 540 (+2.1%) | 4 189 (+4.5%) |

All six runs give the same `fingerprint` `29423ce2567a0913` and `fp_pre`
`dcb8c98f79f449f4`, so the rule moved cache state only. Least-stale is also worse
on the synthetic sweeps at every ring where it differs, which is the same story:
this workload reuses the experts it used a moment ago more than the ones it used
most often, and plain LFU with aging already keeps the recent ones.
Neither rule can change an output: they only decide which bytes occupy a slot.

## Speculative decoding (DSpark drafter)

`--drafter PATH` attaches a DSpark/DFlash block drafter (GGUF arch `dflash`) to
the loaded model, and `--spec` decodes by drafting blocks and verifying them.
This is the pairing the model authors ship: `Inkling-2-Mini-GSQ-RCO-*.gguf` as
the target and `dspark-Inkling-2-Mini-Q8_0.gguf` (or the BF16 conversion) as the
drafter, from the same repo
([ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)).
The drafter works with Inkling-2-Mini only: it has no tokenizer of its own, it
borrows the target's embedding table and LM head, and its 2304-wide hidden state
has to match.

```bash
./moksha_cli --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
             --drafter dspark-Inkling-2-Mini-Q8_0.gguf --spec \
             --prompt "def quicksort(a):" --tokens 64 --temp 0
```

**What it is.** A 3-block, 2304/9216 transformer (24 query / 8 KV heads,
head_dim 128) exported from the base model's `mtp.safetensors`. It runs as a
separate `GgufFile` beside the target, not as part of the decoder graph. Its
context comes from four taps of the target's own residuals — `target_layers =
[5, 23, 41, 48]`, where 48 is the final normed row and the other three are the
hidden state after the 5th, 23rd and 41st layer application (the loop counts
each re-run pass separately). Each layer mixes the four taps with its own
`ctx_mix`, norms, and projects `attn_k_ctx`/`attn_v_ctx` into that position's
K/V. The drafter's KV cache therefore holds the target's committed positions
and nothing of its own; its `push()` runs at the end of the target's forward
pass, so the cost is one small GEMV per committed token, not a second model.

Per proposal, the drafter reads the last committed token's embedding plus 7
learned `mask_embd` rows as one 8-row block at positions `n…n+7`, attends over
`[context, block]` non-causally (sliding-window layers keep `|q-k| < 1025`),
and runs the block through all three layers with the GEMM batched across rows.
The target's LM head produces logits for all 8 slots in one pass, then the
DSpark Markov head walks the block left to right: slot `i` adds a low-rank bias
from `markov_w1[prev]` through `joint_proj` into a gated recurrent state, and
the result is `softmax(30 · tanh((base_i + bias_i)/30))` — the drafter only ever
needs the argmax of those logits, and the softcap is strictly monotone, so it
skips the 200k `tanh` calls per slot rather than applying a transform that
cannot change a proposal. Slot 0 is a bonus
anchor (the model sets `sample_from_anchor = false`), so a block proposes 7
tokens.

**Verification.** The loop is greedy and sequential: the drafter proposes 7
tokens, the target evaluates the committed token, and a candidate is kept only
when it equals the target's own argmax. Rejected candidates are never evaluated
by the target, so there is nothing to roll back and the emitted text is
*identical* to plain greedy decode, not merely close. Measured: byte-identical
on 32 tokens for both `IQ3_S` and `Q2_K_XL`.

**Measured** (Ryzen 9 5900XT, 32 threads, greedy, 32 tokens):

| | tokens/s | ms/token |
|---|---|---|
| plain decode, Q2_K_XL | 4.10–4.15 | 241–244 |
| `--spec`, code prompts | 3.89 | 257 |
| `--spec`, prose prompt | 3.66 | 273 |

Those figures predate the SITU change below (plain decode is now 5.2–5.3 tok/s,
`--spec` 4.37 and 3.99); `--spec` is still 0.82× and 0.77× plain, so the
conclusion is unchanged.

So it is **not yet a speedup**: verification is one target forward per
committed token, so speculative decode pays the full undecoded prompt cost plus
the drafter. The
draft block is 49.1 ms/block over 16 blocks (block 22.6 = projections 12.1 +
attention 0.3 + 10.2 of norms/rope/activation, LM head 14.8, Markov head 11.7):
the block's attention runs one task per (block row, head) and the Markov GEMV is
split by row across the target's worker pool. Both split without any reduction —
every output element is still produced by one task in the serial order — so the
proposals are bit-identical to the single-threaded path.

**Why the block's projections looked like 8 GB/s.** The three block layers
re-read 251 MiB of Q8_0 weights per block, and that cost used to be written here
as "30 ms, ≈8 GB/s" — read as a kernel problem. It was two other things. First,
the first block of every process pays the drafter's demand faults: counted with
`GetProcessMemoryInfo` around `draft_propose`, block 1 takes **67,073–67,187**
page faults across two processes where blocks 2–4 take 1–82, and costs 90.7–92.5 ms
against 45.1–48.1 ms for the next block — its 21 projections run at 6.0–6.4 GB/s
against 20–31 for every later block. 67 k matches the drafter's 251 MiB of weights
in 4 KiB pages (64.3 k), and at ~0.66 µs per fault the pages resolve out of the
page cache rather than from disk, so the cost is populating the mapping, not I/O. That one-off was
averaged into the figure. Second, the multi-row GEMM
(`matmul_q8_0_batch_rows`) tiled tokens four at a time, so a block of
`block_size` = 8 walked every weight row **twice**: the kernel issued 2× the bytes
it read and sat on the box's 40 GB/s DRAM ceiling at ~21 GB/s of useful read, so
the shortfall was duplicated traffic, not a slow kernel. The Q8_0 emitter now has
an 8-token form (one weight row per pass: eight accumulators + four weight + four
x vectors in the 16 ymm registers, where the two-row form would need sixteen
accumulators) and the batch entry tiles 8 tokens when the call is that narrow and
4 for wider prefill batches, where re-loading x per row costs more than the replay
saves. Measured on 48 greedy tokens (16 blocks): projections 14.2 → 12.1 ms/block
(18.5 → 21.8 GB/s), which is **1.17× on the block's projection pass**, and block
24.9 → 22.6 ms, draft 51.6 → 49.1 ms/block, `--spec` 157.3 → 154.4 ms/token. That
is short of the 2× the replay removal should have been worth, and the reason is
not DRAM. The one-row form re-reads the whole activation once per weight row, so
its rate tracks the x footprint of a row rather than the weight stream. Per call
at `nt` = 8 on 21.5 MiB matrices, 32 threads: the 2304-wide `ffn_gate`/`up` rows
(74 KiB of x) reach **33.3 GB/s**, while the 9216-wide `ffn_down` rows (295 KiB of
x) reach only **18.4**. Switching those calls to the two-row 4-token form, which
shares each x load across two weight rows, takes `down` to **31.8 GB/s** (1.7×
faster) and leaves `gate`/`up` unchanged at 34.5 — the trade inverts with the x
width, not with the bytes. Reading one 21.5 MiB matrix repeatedly out of L3 gives
the same 20.5 GB/s as four read from DRAM (20.2), so the wide-column case is
load-throughput-bound with DRAM idle. The sweep's narrowest rows read above the
box's 40 GB/s streaming ceiling for the same reason -- a two-matrix replay leaves
one 21.5 MiB matrix in L3 -- so those rows measure a cached replay, not a
weight-streaming rate, and none of them is cited as evidence here. The 1.4× is
therefore a **per-projection figure for the narrow-column ops only** — 0.72–0.95 ms
— while the block average is 1.17×. Dense prefill keeps the 4-token tile above
`nt` = 8, so a wider prompt takes exactly the path the old build took — 4
alternating runs on a 67-token Llama-3.2-1B Q8_0 prompt put it at 157.4 vs 153.5
tok/s, inside the ~5% run spread. Tiling 8 at every width is what the rule avoids:
157.4 vs 122.7 tok/s over the same 4 alternating runs, 1.28× slower. The only
case the rule actually changes is a 5–8 token prompt, and there it is faster.
Measured warm: Llama-3.2-1B Q8_0, prefill driven through interactive mode with
`--ids` so the dense weights are already resident and no process pays fault cost,
20 samples per cell, best sample, ms per token: 5 tokens 9.2 vs 10.6
(46.0 vs 53.0 ms per prefill), 6 tokens 8.0 vs 8.7 (48.0 vs 52.2), 7 tokens
7.1 vs 7.9 (49.7 vs 55.3), 8 tokens 7.1 vs 7.3 (56.8 vs 58.4) — tile 8 ahead by
13%, 8%, 10% and 3%. The identical-code control at 4 tokens read 42.8 vs 42.8 ms,
so the same-code spread here is under 1%. An earlier attempt at this used one
process per prompt and could only bound the effect, because a 5–8 token prefill
costs ~237 ms in page faults whichever count it is; the warm replay removes that
and makes the comparison direct. The reason the rule is not narrowed to the
drafter is that tile 8 covers the whole 5–8 range in one weight pass where tile 4
needs two, which is exactly the 7–13% above. 48 greedy tokens of
`--spec` output are byte-identical to an A/B build of the same source with the
tile forced back to 4. What is left of the
block is 10.2 ms/block outside its projections: norms, rope and a scalar swiglu
over 8 × 9216 × 3 rows.

**The expert activation is now split across the pool.** SITU — two `tanh` and an
`exp` per element of every routed expert's gate/up output — was 12.3% of decode
as one scalar loop. It now runs through `kern::situ` with the element range shared
out over the worker pool (`situ_task`), which took decode from 4.47–4.57 to
5.22–5.33 tok/s on Q2_K_XL (219 → 188 ms/token, ~1.17×) and 2.22 → 2.38–2.41 on
IQ3_S (451 → 417 ms), and it is down to 1.8% of the profile. The loop is still
the exact scalar formula on purpose: an AVX2 exp lowering in the swiglu style
shifted logits enough to flip greedy tokens on 1 of 3 prose prompts, which breaks
`--spec`'s identity guarantee, whereas splitting the range across threads cannot
change a single bit. Verified by byte-identical greedy output against the
previous binary on 12 prompt/model runs (24–40 tokens each, code and prose).
An interleaved A/B on that same binary pair (24 tokens, 3 prompts × 2 runs, no
bake) puts the single-core loop at 4.03–4.15 tok/s (mean 4.09) and the pooled
version at 4.63–4.92 (4.79), against 4.58–4.92 (4.80) for the AVX2 variant that
flips the token: identical speed, and only one of them keeps the guarantee.
`ffn-activation` is 1.7–1.8% of decode in the shipped build, so there is nothing
left there for a wider vector to win.

**A batched target forward was built, measured and removed.** One pass over a
whole block is implementable — batched dense projections, per-position
attention, short conv, router and experts — and it ran at 1436 ms for a
7-position block against 7 × 242 ms sequential, 1.18× cheaper per position. It
still lost: a block commits only ~4–5 tokens and every round owes one sequential
forward for the bonus token, so it measured **0.61–0.66× plain decode** —
2.70 vs 4.12 tok/s (Q2_K_XL, code), 2.71 vs 4.13 (prose), 1.60 vs 2.27 and
1.37 vs 2.24 (IQ3_S). `MOKSHA_TRACE=1` says why: only ~25% of a decode token is
shareable dense work (`linear-projections` 14.3% + `linear-output` 11.0%), while
`ffn-down` 31.1%, `ffn-gate-up` 23.8% and the SITU activation 12.3% are per
position and are paid for rejected candidates too. It also broke the
token-identity guarantee — batched projections round differently from the
per-token GEMV, so it matched plain decode on the code prompts and diverged on
the prose prompts — so the machinery was reverted instead of being kept behind a
flag. Batching cannot pay while two thirds of decode is per-position expert work.
[`docs/SPEC_DECODE_PLAN.md`](docs/SPEC_DECODE_PLAN.md) puts that in numbers: a
batched verification pass needs about 70% block acceptance to pay (it needs
`q` <= 0.82 of a plain forward per position there, against 0.85 for plain batching
and 0.58 with grouped experts). Its cheapest gate ran and failed: `--spec` on the
Inkling drafter needs **2.08 rows per token** over three prompts (1.31 / 1.86 /
3.06) against a 1.6 limit, so only a stronger drafter reopens the idea. It is a
design note with gates and one measured gate, not a result.

Acceptance over those 7 greedy prompts: **36.0% of 455 proposals**, per slot
(hits/tries) 1: 48/65 (74%), 2: 35/47 (74%), 3: 28/34 (82%), 4: 19/26 (73%),
5: 14/18 (78%), 6: 11/14 (79%), 7: 9/11 (82%). Per prompt it ranges from 14%
(prose) to 57% (code), so the average hides most of the story. The upstream card
reports 65% and 36% on two prompts and a 6/7 block in its own comments; 65
slot-1 tries here are too few to say whether the few-point gap to that is real.
Per-slot counts are printed at the end of every run (`[spec slots] 1:6/7 2:5/6 …`),
along with `[spec blocks]` and `[draft split]`.

| factor | acceptance | note |
|---|---|---|
| rotate-half rope | 36.0% of 455 | fixed choice; vs 25.0% of 581 with interleaved rope, 7 prompts |
| anchor `token_embd_norm` (default) | +3 points | what the reference `build_dspark_inp_block` does |
| BF16 mask rows read through `dequant_row` | required | they are BF16, not F32 |
| context row 0 = anchor **before** the block | required | not one of the block's own rows |
| `markov_w2` re-packed to Q8_0 in RAM (51.9 MiB, 0.2 s at load) | unchanged | Markov phase 46 → 33 ms/block; 546 proposals, per-slot counts identical |

**Past the sliding window.** The drafter's layers attend with `|q-k| < 1025` and a
per-query window, where upstream instead lets the whole block share the anchor's
mask row (`block_uniform`). Measured on a 1432-token prompt, so every drafted slot
sits at positions 1432–1560, past the window, against the same text truncated to
368 tokens as an in-window control: **75/378 proposals accepted (19.8%, slot 1
32/54) past the window vs 64/448 (14.3%, slot 1 39/64) in-window** — no decay, so
`block_uniform` stays unimplemented and the per-query window is kept. Deeper slots
past the window are thin (32, 17, 11, 6, 4, 3 tries), so slot 1 and the totals are
the load-bearing numbers there. The cost does grow with the window: the block
phase is 33 ms in-window on that text and 41 ms once attention spans 1025+ keys
(draft 66 → 70 ms/block, decode 283 → 300 ms/token). Before the block was
threaded those were 49 and 86 ms (draft 100 → 139 ms/block).

The rope order and the anchor norm are fixed at the measured-best setting, so
there are no switches to turn. `Engine::reset()` (including the CLI's `/reset`)
drops the draft context rows along with the target KV, so a reset starts a fresh
sequence instead of leaving proposals at stale positions.

> The `dflash` families stay in the not-executable table below for a different
> reason: `--model` on a draft file is still refused, because a draft is not a
> decoder.

## The expert stream: what actually limits Inkling decode

At `--bake 8` the routed experts are `ffn-gate-up` 35.9% + `ffn-down` 17.6% of
decode wall, so "the experts are slow" is the right question to ask. It is the
wrong question to answer with a faster kernel — the resident expert GEMV is
already within 15% of what this box can read:

| config | expert GEMV | Q2_K_XL tok/s | IQ3_S tok/s |
|---|---|---|---|
| source formats, no bake | 8.1 GB/s (`Q2_K`) | 4.5–4.7 | 2.4 |
| `--bake 8` (Q8_0, 24.2 GiB) | 34.2 GB/s | 5.4–5.5 | 5.9 |
| `--bake 4` (Q4_0, 12.8 GiB) | 33.7 GB/s | 7.0–7.1 | 7.9 |
| box ceiling (sequential read, 32 threads) | 40.2 GB/s | — | — |

Greedy, 16–32 tokens, 32 threads. Bandwidths are expert bytes per token over the
traced `ffn-gate-up` + `ffn-down` time (3.25 GB/token at Q8_0, 1.72 GB at Q4_0
for 48 applications × 8 experts); the ceiling is a 3 GiB sequential sum at 4, 8,
16 and 32 threads, all 40.2 ± 0.7 GB/s.

So, in order of the questions asked:

- **The int-dot GEMV is what runs.** `qpath()` accepts Q8_0/Q4_0/Q2_K at these
  widths, so `gemv()` and the fused expert jobs go through `kern::box::gemv_q`;
  the trace just files those under `other GEMV` rather than a MoE row. It is not
  the limitation at 34 GB/s, and at the *source* formats it is slow for a
  different reason (Q2_K/IQ3 grid decode is ALU-heavy: 8.1 GB/s), which is
  exactly what the bake removes by re-packing to a cheap 32-element format.
- **The gathers are not TLB- or prefetch-bound.** The baked slabs live in one
  arena and each expert part is 2.8 MB read sequentially by 32 threads; 85% of
  the machine's achievable read bandwidth is what a transparent sequential read
  gets, and TLB thrash would not leave 15% on the table.
- **Dispatch is not the problem either.** Inkling used to issue 24 pool jobs and
  16 quantizes of the same input per layer-application (3 × 8 experts, plus
  gate/up each re-quantizing x) while the generic MoE path does 2 jobs with one
  shared quantize. Routing it through `gemv_gate_up`/`gemv_down` gave
  bit-identical text and 0–1.3% (5.43–5.48 vs 5.36–5.45 at bake 8, 7.00 vs 7.05
  at bake 4), so it was reverted rather than kept.
- **Routing overlap is real, but it cannot pay here.** Measured with
  `MOKSHA_ROUTE_LOG` (below): over a 7-position block, the 56 picks per
  (layer, application) resolve to **25.1 distinct experts** (median 25, p10 18,
  p90 34) on a code prompt and **24.6** on a prose prompt — against 46.5 if the
  router drew independently from 128 experts, so neighbouring positions share
  far more than chance. Grouping the picks would cut expert weight traffic
  **2.23×** (stream ratio: 1.31× at 2 positions, 1.73× at 4, 2.23× at 7, 2.38×
  at 8, 2.94× at 12). That is not enough to save the idea: a verify pass pays for
  7 candidate positions to accept ~4.5 tokens (1.5× redundant work) plus a
  sequential bonus forward, and the pass that was actually built measured 0.61×
  plain decode. Grouping addresses only the expert component (58% of a token),
  where even the full 2.23× is worth ~0.45× of that component — the pass would
  have to recover 1.53×, so it stays behind plain decode. Per-layer routing also
  differs sharply: L4 and L5 pick the same 8 experts at every position (i.e. they
  behave as dense layers), while L0/L2/L3 spread to 34–39 distinct experts over
  the same block.

**Measuring routing.** `MOKSHA_ROUTE_LOG=path` makes every expert selection
write one line, `<position> <layer> <application> <k expert ids>`, from
`inkling_moe`; it is a pure diagnostic and nothing in the forward pass reads it.
Decode is single-threaded there, so the file is written without a lock. The
numbers above come from 71 positions (7 prompt + 64 generated) on each of the two
prompts, grouped by (layer, application) over consecutive-position windows.

**What that leaves is bytes: use `--bake 4`.** It halves the expert payload
against `--bake 8` and is a *higher* bits-per-weight than either source
checkpoint (Q4_0 4.5 bpw against Q2_K's 2.6 and IQ3_S's 3.4), so it is bought
mainly with RAM (12.8 GiB): 1.55× on Q2_K_XL and 3.3× on IQ3_S. Bits per weight
is an argument, not a measurement, so this was measured too — and the bake is
**not numerically identical to the unbaked model**. On Q2_K_XL at temperature 0:
greedy 48-token continuations over 5 prompts differ on 2 of them (one changes its
very first token), and over 44 prompt positions dumped by
`moksha_logits --top-k 16` the top-1 logprob moves by 0.044 nats on average with
the argmax flipping at 2 positions, while shared top-16 entries move 0.135 nats
(median 0.089, p95 0.42, max 0.90). Both settings reproduce byte-identically on a
re-run, so that is the bake and not run noise. It is small against the model's own
top1–top2 gap (mean 1.55 nats), which is why 3 of the 5 prompts are untouched,
but it is not zero: a prompt sitting on a near-tie decodes a different sentence.
`--bake 0` is the exact-code path. `--spec` stays token-identical to plain greedy
at either setting, because the target verifies every candidate.

**The dense weights do not bake.** The bake covers only the expert slabs, so
`linear-projections` is still 27.0% and `linear-output` 21.1% of decode at
`--bake 4` against the experts' 38.2%: 48 applications × 24.0 MiB of Q6_K
`attn_q`/`attn_gate` plus Q8_0 `attn_k`/`attn_v`/`attn_output`/`attn_rel` is
1.13 GiB per token, and it streams at ≈19 GB/s where the *baked* expert GEMV
reaches 33.7 GB/s on the same threads. Extending the bake to every dense matrix
(0.34 GiB resident, 0.19 s at load) does halve that traffic and is **1.16–1.17×**
— 134.7 → 115.8 and 135.3 → 116.3 ms/token, 7.4 → 8.6 tok/s — but it changes the
greedy text on both prompts used: `#include` becomes `struct` on the code prompt
and "Why a compiler inlines small functions?" becomes "Why does a compiler
inline small functions?" on the prose one. Q6_K/Q8_0 → Q4_0 is a precision cut on
the dense side, unlike the expert bake, which *raises* precision over IQ1_S/Q2_0,
so it is not shippable behind `--bake` while the drafter has to stay
byte-identical to plain greedy. The precision-preserving subset is worth nothing:
converting only where the destination is at least a bit wider and costs at most
~1.35× the bytes (`attn_q`/`attn_gate` Q6_K → Q8_0 at `--bake 8`, 0.12 GiB)
measured 176.1 vs 179.6 and 178.3 vs 182.8 ms/token, i.e. 0% inside run-to-run
noise. Since 19 GB/s is nowhere near the box's 40.2 GB/s ceiling, what the dense
side has left is not bytes but whatever costs the other 15 GB/s: 240 small GEMVs
per token, or the Q6_K unpack. Both dense-bake variants were reverted; the
numbers are the result.

## Architecture support

Executable today (llama-style decoder: full attention + dense FFN + top-k MoE FFN):
`llama`, `mistral`, `mistral3`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `mixtral`,
`olmoe`, `gpt-oss`, `deepseek2`, `qwen35`, `qwen35moe`, `nemotron_h`, `bitnet`,
`qwen4exp`, `gptoss_moe`, plus unlisted families that follow the same `blk.N.*` tensor
naming. Verified on real files here: `llama`, `qwen2moe`, `qwen3moe`, `qwen35`
(Qwen3.5-0.8B) and `gpt-oss` (120b, greedy parity with llama.cpp); the rest are
implemented but not re-run in this session, and split (2D) expert tensors are not
implemented.

Recognised but **not executable** — the loader fails with a specific message
rather than miscomputing:

| Family | Missing subsystem |
|---|---|
| `qwen3next` | Gated DeltaNet + gated full-attention hybrid layers |
| `qwen4_exp` | Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding |
| `deepseek4`, `deepseek4-dspark` | DeepSeek V4 sparse-attention block layout |
| `nemotron_h_moe` | Nemotron-H MoE block layout (gate-less routed experts) |
| `gemma4-assistant`, `gemma3` | Gemma block layout (per-head norms, sliding-window attention) |
| `granite` | Granite block layout |
| `phi3` | Phi-3 block layout (needs the qwen4 pre-tokenizer with ignore_merges) |
| `starcoder2` | StarCoder2 block layout |
| `laguna`, `spark2_5` | Laguna / Spark 2.5 block layout |
| `dflash`, `dflash-draft`, `qwen35-dflash-draft`, `dspark` | a DSpark draft is not a decoder: attach it to its target with `--drafter` instead (see [Speculative decoding](#speculative-decoding-dspark-drafter)) |
| `modern-bert` | ModernBERT encoder layout |
| `k2-horizon` | K2-Horizon block layout |
| `lfm2moe`, `llada-moe` | LFM2 / LLaDA MoE block layout |
| `muse-glimmer`, `limite` | Muse-Glimmer / Limite block layout |
| `qwen3vl` | Qwen3-VL vision-language layout |
| `deepseek_moe`, `glm4_moe`, `flint`, `flintmoe` | DeepSeek / GLM-4 / Flint MoE block layout |
| `mellum` | Mellum block layout (no verified GGUF mapping yet) |
| `clip` | CLIP vision tower (mmproj, not a text decoder) |

`--inspect` still parses any of them, which is the intended way to map their
tensor layout before writing the kernels.

Gemma 4 (dense E4B/E2B and the 12B/26B/31B families) runs through a dedicated
path: per-layer head dims (sliding-window 256 vs full 512), per-layer KV head
counts, KV-sharing layers, per-layer embeddings (PLE), GeGLU FFN, and the
30.0 logit softcap. Verified: E4B Q4_K_M greedy is token-exact with
llama.cpp; E4B Q8_0 logits match at cos 0.99996; the 12B top-1 matches the
reference for each quant (Q4_K 496, Q6_K 9079), with logit drift that grows
with depth on the 48-layer Q4_K file.

## Quantisation support

| Format | Path |
|---|---|
| F32, F16, BF16 | AVX2 float path, scalar oracle |
| Q8_0 | AVX2 cvt + FMA (needs no activation quantize) |
| Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_S | AVX2 integer dot (`vpmaddubsw` + `vpmaddwd`, no VNNI required), scalar oracle |
| IQ2_XS, IQ2_XXS, IQ1_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4, ROCMFP4, ROCMFP4_FAST, Q1_0, PTQ1_0 | AVX2 kernels in `src/kernels/x86_avx2.cpp`, scalar oracle; PTQ1_0 also has an AVX-512F row-2 form, selected only when CPUID allows it |
| IQ3_XXS, IQ3_S, IQ1_M, TQ1_0, TQ2_0, ROCMFP6, ROCMFP2 | scalar oracle only |

Every one of those kernels was checked **byte-exactly** (max `|diff| == 0`) against
`gguf.quants.dequantize` — llama.cpp's own Python port, used only as an external
oracle outside this repo — over whole tensors of the models below: 18 tensor/format
combinations, plus 4 tensor shapes per Q5_K model. `tests/test_dequant.cpp` keeps one
real super-block per K-format as a permanent regression fixture, generated by
`tests/gen_dequant_fixture.py`.

Anything else — `PQ2_0` (ggml type 142), `Q8_K`, and any type not listed in
`type_supported` (`src/core/types.h`) — is
parsed and then **refused at load** with the offending tensor and format named, for
example `tensor 'token_embd.weight' uses UNKNOWN quantisation which this build cannot
execute (151 such tensor(s))`. `--inspect` still prints the whole table, marking those
rows `UNKNOWN`.

## Models exercised

All files come from a single shared folder and were run on the 2-core machine
described below (greedy, 2 threads). 10 of the 12 run; the two that cannot are
refused loudly instead of producing numbers.

| Model | Shape | Result |
|---|---|---|
| `Qwen2.5-1.5B-MoE-A0.9B-Q4_K_M` (1.1 GB) | 28L, 32 experts top-8, shared FFN 1792 | runs: "The capital of France is Paris, the Eiffel…", 1.0 tok/s |
| `Tiny-Moe.Q4_K_M` (86 MB) | 12L, 768d, 2 experts top-2 | runs, 6.5 tok/s |
| `smollm-135m-instruct-add-basics-q8_0` (138 MB) | dense llama, Q8_0 | runs, 75 tok/s |
| `tinyllama-15M-stories-Q3_K_M` | dense, 6L, 288d, GQA | runs, 134 tok/s |
| `Tiny-LLM` Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K | dense, 1L, 192d | all nine run, 597–1183 tok/s (Q6_K fastest) |
| `Tiny-LLM.IQ4_XS` | dense | refused at load: IQ4_XS not implemented *at the time of that run* |
| `Ternary-Bonsai-2-2B-PTQ1_0` (409 MB) | `qwen35` hybrid (SSM + full attention), `PTQ1_0` (type 143) | refused at load *at the time of that run*: the `qwen35` Gated-DeltaNet layer stack was not implemented; 151 of 320 tensors were also `PTQ1_0` |

Both refusals are now stale, and that is checked rather than assumed: `qwen35`
Gated-DeltaNet layers and the `PTQ1_0`/`Q1_0` kernels both exist. Re-run on
`Bonsai-27B-Q1_0.gguf` (27B `qwen35` hybrid, 3.6 GiB of data, every tensor
`Q1_0`): loads as supported, `experts resident/mmio`, and decodes
"Hello, I'm a new user of the" at 0.60 tok/s (8 threads, this box). `IQ4_XS` has
an AVX2 GEMV now; an `IQ4_XS` file is refused only for its architecture, which
is what `Laguna-XS.2-IQ4_XS.gguf` reports.

## Measured on real checkpoints: next-use vs LFU

Greedy argmax, 2 threads, one 10-token prompt followed by 24 forced decode steps,
paged/copy, same file for both policies. "Identical" means the FNV-1a fingerprint
over the logits of every step matched the fully resident run to the last bit.

`Qwen2.5-1.5B-MoE-A0.9B-Q4_K_M` — 28 layers, 32 experts top-8, 896 expert slabs:

| slots | lfu misses | next-use misses | delta | vs resident |
|---|---|---|---|---|
| 8 | 7616 | 7616 | 0 | identical (`64f58bd383a3802f`) |
| 16 | 7572 | 7572 | 0 | identical |
| 32 | 7557 | 7557 | 0 | identical |

Measured with per-slot aging (2 cores, 4 GiB, `--threads 2 --steps 24`): the
no-flag run reproduces the `lfu` column (checked at 16 slots, 7572) and both rules
now pick the same victim within a handful of evictions, so the miss counts are equal
at every ring size; all runs carry fingerprint `64f58bd383a3802f`, the resident
run's. The hint is redundant on this checkpoint, not harmful — see "the hint is
redundant" below.

`Tiny-Moe.Q4_K_M` — 12 layers, 2 experts top-2, 24 expert slabs:

| slots | lfu misses | next-use misses | delta | vs resident |
|---|---|---|---|---|
| 4 | 836 | 836 | 0 | identical (`beed7de9b753de45`) |
| 8 | 684 | 684 | 0 | identical |
| 12 | 532 | 532 | 0 | identical |
| 24 | 2 | 2 | 0 | identical (cold start only, 0 evictions) |

That is still the opposite of the synthetic sweep in the section above (`-7.8%` at
24 slots on a 32-expert pool). The probe now explains why, from the routing itself:

| | cross-token reuse at the same layer | cross-layer Fate lookahead |
|---|---|---|
| Qwen2.5-1.5B-MoE | 61.7% (4563/7392) | 27.1% (2061/7608) |
| Tiny-Moe | 100% (888/888) | 100% (910/910) |

`reuse` is how often an expert routed at layer `l` was also routed at layer `l`
on the previous token — the only reuse an expert slot can still serve, since a
slot holds one `(layer, expert)`. `lookahead` is how often the Fate prediction
consumed by the hint named an expert the layer then actually used. On Tiny-Moe
both are 100% because it routes both of its experts, so there is nothing to
predict and the only question is ring capacity.

What per-slot aging changed, measured on the same files and flags: under the
previous global halving the tables read 7555 / 7493 / 7360 (lfu) versus 7616 /
7537 / 7421 (next-use) on Qwen at 8 / 16 / 32 slots, and 799 / 721 / 569 on
Tiny-Moe at 4 / 8 / 12. Correcting the decay therefore costs Qwen 0.8% / 1.1% /
2.7% and Tiny-Moe 4.6% at 4 slots, while it saves 5.1% and 6.5% at 8 and 12
slots. That is the honest trade: the old ranking was not measuring frequency at
all (every counter reached 0 within a few evictions), and on a cyclic scan plain
index rotation happened to do slightly better.

So the exploitable structure is real on the 32-expert model (62% of routing
repeats) but the hint cannot reach it: `pick_victim` only protects slots whose
layer is the one currently running, and a slot holding `(l, e)` that the next
token would reuse has been evicted ~27 layers earlier by the time layer `l` runs
again. What protection does fire only chooses *which other layer's* expert to
drop instead of the freshly loaded one, which is why it loses. Confirmed by
experiment rather than argued: feeding the previous pass's selection in as an extra
hint was implemented, measured on both checkpoints, and changed no miss or
eviction count at all (its experts are gone before the layer runs), so it was
reverted.

`protected_evictions` stayed `0` in every real run, and that was never evidence
the rule was unused: it only increments when *every* live slot is inside the hint,
which an 8..32-slot ring cannot reach with a top-8 hint over 32 experts.
Instrumented runs (`--evict next-use`, 6 decode steps, 2 threads, per-slot aging)
counted both: the rule skipped at least one slot on 3129 / 3122 / 3121 of 3576 /
3557 / 3545 evictions (12516 / 12580 / 12620 slots, 3.6–4.0 per eviction), never
saturated at any ring size, and the chosen victim's score was 3.0 on average — one
load plus two part reads, no longer 0. The hint changed the victim at all on only
0 / 5 / 1 of ~3,120 evictions, which is why the miss counts are now equal: once
scores are real and the tie-break takes the slot touched longest ago, the fresh
slots the hint protects are already the last candidates.

The decay is per slot now: a global eviction clock advances once per eviction and a
slot's score loses one bit per 4096 evictions since it was last touched, applied
lazily in `slot_score` at comparison time instead of halving every counter on every
eviction. A sweep of half-lives 64 / 128 / 256 / 512 / 1024 / 4096 on Qwen (12
steps, slots 8 / 16 / 32) moved misses by at most 0.4%: 4096 was best at 16 and 32
slots (4899 / 4888 versus 4925 / 4923 at 512), and 8 slots reported 4928 for every
value, so that ring is capacity-bound rather than policy-bound.

Exploiting cross-token reuse needs a different mechanism: pinning one expert per
layer so it survives the intervening layers, which requires a ring at least as
large as the layer count. That is a design change, not a tuning knob, so it is
recorded here instead of guessed at. Practical consequence: `--evict lfu` remains
the default; on the two real files `--evict next-use` now selects nothing, and it
is a 1.7% win only on the synthetic 32-expert pool.

Both columns are Gate B evidence on real files rather than on the synthetic
fixture: fourteen copy-mode slot/policy configurations across two MoE
checkpoints, plus a `--loops 2` run, each produced logits identical to the
resident run.

Two limits on what that covers. `--paged` without `--copy` (Regime A) executes
over the mapping and never touches a slot, so `--slots` and `--evict` are inert
there — measured: both files report `misses 0 | evictions 0` with 22848 and 2736
expert acquisitions, and the logits match resident. That is a check of Regime A
arithmetic, not of cache behaviour. And the dense files stay resident even under
`--paged` because they have no experts to page, so they only exercise the loop
path.

Getting here meant fixing three real defects that only the real files exposed: Q6_K
used the wrong scale indices (it scrambled `attn_v` and the output layer, which is what
turned the Qwen model's replies into word salad), Q3_K advanced the hmask pointer it
must not advance, and Q5_K had a declared block size with no kernel behind it at all.

## Gate results on this machine

x86-64, 2 cores, AVX2/FMA/F16C/BMI2 (no AVX-VNNI silicon), g++ 13.3:

- **Gate 0** — GGUF v3 parse, metadata, tensor bounds, tokenizer round-trip, BPE merge: pass.
  `test_dequant` adds bit-exact fixtures for Q6_K, Q5_K and Q3_K: pass.
- **Gate A** — scalar vs dispatched AVX2 GEMV parity over 31 formats: every type
  the loader admits except `IQ1_M`, which has no AVX2 kernel, so a comparison
  there would be the oracle against itself, and `PTQ1_0`, which `test_dequant`
  gates separately. The float rows compare directly (`4e-8` to `1e-6`); the
  integer-dot rows use the bound the activation quantization allows
  (`0.5 * d_x * sum|w|` per row), which a layout bug overshoots by an order of
  magnitude. One-hot layout checks (a row must equal `dequant_row` bit for bit)
  cover every integer-dot format. Q8_0 quantize round-trip error `0.0039`. `test_kquant` adds Q2_K/Q4_K/Q5_K/Q6_K and the
  4-bit float set, and `test_dequant` gates the PTQ1_0 dispatch against its
  scalar oracle (and the AVX-512F forms where the CPU has them).
  This gate caught a real BF16 byte-shuffle bug in the first AVX2 draft.
  Note the limit honestly: for formats with no AVX2 kernel the dispatcher *is* the
  scalar kernel, so parity there is vacuous, and K-quant correctness also rests on
  the `test_dequant` fixtures and the whole-tensor oracle runs.
- **Gate B** — resident vs paged at 25% (1 slot) and 50% (2 slots) residency, plus
  zero-copy paged and an independent repeat run: **0-byte logit diff** and
  **identical route tables** in every case (synthetic 3-layer, 4-expert MoE).
  Repeated on the real checkpoints above (Qwen2.5-MoE and Tiny-Moe): 14 copy-mode
  slot/policy configurations, 4 zero-copy runs and a looped run, all with
  identical logits fingerprints.

## Backlog

Everything below is deliberately absent, and the loader refuses models that need it
instead of guessing. Nothing in this table is a small edit.

| Item | What it needs | State of the blocker |
|---|---|---|
| Qwen3.8-Flash-Next / Qwen4 (`qwen3next`, `qwen4_exp`) | Qwen Sparse Attention micro-block indexer, gated residual, n-gram embedding table, hyper-connections | refused at load with the missing subsystem named; the Gated DeltaNet half now runs (`qwen35`, `qwen35moe`) |
| DeepSeek V2/V3/V4, Flint MoE | MLA absorbed attention (`q_lora`/`kv_lora`), V4 sparse-attention block, Flint block layout | refused at load |
| split (2D) expert tensors | second expert-layout path in `expert_index` | packed-3D only; refused at load |
| `io_uring` / `IoRing`, QD 24–48 | raw syscall ring, batched submission, `O_DIRECT` alignment | today `pread` + worker-parallel batches, which is why Regime B is copy-based |
| AVX-VNNI `vpdpbusd` dispatch | a VNNI kernel family behind the same table | optional accelerator only: the AVX2 integer-dot kernels in `src/kernels/zen3_box.cpp` already run the whole K-quant set without VNNI, so Zen3 covers it; `t.avx_vnni` is detected and never dispatched to |
| ARM NEON `sdot`/`i8mm` kernels | a second kernel family behind the same dispatch table | no ARM machine here to gate it; x86-64 only for now |
| Turbo3/Roto4 KV rotation, suffix lookup, static bytecode VM, ARD directory, `.moksha.bp` packer, Vulkan | one subsystem each | KV is FP32 or Q4_0 (`--kvq4`); none of these have code. Batched dense prefill does exist (the routed expert step stays per token), and a neural DSpark drafter runs at 0.82x greedy. |
| chat templates, SentencePiece unigram encoder | template table + SPM encoder | SPM models fall back to greedy longest-match; the byte-level BPE path is fixture-tested but never diffed token-for-token against a reference encoder |
- Windows: cross-compiled for x86-64 Windows (clang/MinGW-UCRT) with both the
  direct `make` and CMake builds; the test binaries pass and inference matches
  the Linux build byte-for-byte under Wine. **Not yet** compiled with MSVC
  (`cl.exe`) or run on a real Windows machine.

## Design notes worth knowing

- **Determinism (Gate B) holds by construction**: routing is decided by the
  Logical Cache and experts are accumulated in ascending `expert_id`; physical
  residency never changes arithmetic. GEMV parallelism splits only across output
  rows, so reduction order is fixed.
- **Regime A vs B share bytes**: the index stores absolute file offsets so a
  slot copy is byte-identical to the mapping. That equality is what the gate checks.
- **Prefetch never evicts**: the Fate predictor only fills free slots, so a guess
  can never displace a live expert mid-token.
- **Arena sizing is explicit**: KV (FP32) is fitted to a third of free RAM and the
  context is clamped accordingly; everything else is allocated once at load.
- **Routing weights are normalised only when the file asks for it**: the loader
  reads `<arch>.expert_weights_norm` with a `false` default (llama.cpp's default)
  and never renormalises Qwen2-MoE top-k weights, matching the reference graph.
  Assuming `true` rescaled the routing of every file that omits the key.
- **Routing width is validated, not clamped**: `expert_used_count` above 16 is
  refused at load rather than silently narrowed to the forward pass's array size.
