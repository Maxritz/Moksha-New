# MOKSHA — Deep Audit, Component Map, Methodology Flow & Implementation Roadmap

**Audit type:** repository-wide, evidence-led (goli-mat-de).
**Revision:** `eb7126e` (2026-12-04) — "Update target hardware baseline with u225h CPU check".
**Auditor scope:** all of `src/`, `include/`, `tests/`, `tools/`, `docs/`, build files, and the real
model corpus at `H:\OLLAMA-Models\GGUF` + `G:\More-models`.
**Goal this audit serves:** make Moksha run **really large MoE models on low-RAM / low-VRAM**
machines. Every recommendation below is tied to that goal and to a measured code gap.

> **Status note (2026-12-09, revision `810352a`):** several rows below are out of
> date and are kept as the record at `eb7126e`. Since then: the K-quant set,
> IQ2/IQ1 and PTQ1_0 got AVX2 kernels, the KV ring can be Q4_0-compressed
> (`--kvq4`), the slot index is the flat `uint16_t` table described above,
> `qwen35`/`qwen35moe` (Gated DeltaNet) execute, and a chunked expert copy on an
> overlapped handle cut acquire from 4.00 to 2.78 s at the 6 GiB budget. The
> README section "Where this stands, and what is left" is the current record.

> Method note: this is an **audit**, not a fix. No code was changed and no task/issue was created.
> A prioritised task list is at the end, gated on your acknowledgement.

---

## 1. Verdict

**CONFIRMED: the low-level engine is real and honest; the headline architecture is ~15% built.**

The README is unusually candid — its Status/Backlog sections already admit most of the
"demoscene" architecture is absent. The audit confirms the *implemented* core is genuine,
deterministic, and well-tested (Gate 0/A/B are real and substantive). The gap is that **the
three subsystems that actually decide whether a huge model fits and runs fast on low RAM are
either missing or scalar**:

1. **KV cache is raw FP32, uncompressed** (`src/kv/kv_cache.cpp:22`) — the single largest
   consumer of RAM at long context, and the docs' own 5.12× `turbo3` design is 0% implemented.
2. **No high-queue-depth batched I/O** — PAL exposes only `pread`/`mmap`/`fadvise`
   (`src/pal/pal.h`); `io_uring`/`IoRing`/`O_DIRECT` are absent, so Regime B is a synchronous
   per-expert `pread` loop (`src/moe/physical_store.cpp:222-232`). This is the throughput wall
   when the model far exceeds RAM.
3. **No SIMD for the formats real models actually use** — `dispatch.cpp:29-35` wires AVX2 only
   for F32/F16/BF16/Q8_0/Q4_0. **Every K-quant (Q2_K…Q6_K) runs on the scalar oracle**, and
   `avx_vnni` is detected (`topology.cpp:102`) but **never dispatched to**. The flagship
   `Q4_K_M` / `Q5_K_M` / `Q6_K` models in the corpus therefore run at scalar speed.

So the engine *works* on small/medium models, but the "run 30B–120B on 8–16 GB" claim rests on
subsystems that do not exist yet.

---

## 2. Coverage ledger

Status: PASS = implemented + gated; PART = implemented but ungated/partial; GAP = absent;
REFUSED = loader rejects. "Evidence" is file:line I actually read.

| Unit | Contract | Status | Evidence |
|---|---|---|---|
| Arena (static bump) | zero post-init heap | PASS | `src/core/arena.cpp:8-41` |
| Topology/ISA detect | P/E + AVX2/FMA/F16C/VNNI/BMI2 | PASS | `src/core/topology.cpp:52-106,199-240` |
| ThreadPool | spin-then-futex, row-parallel | PASS | `src/core/threadpool.*` (used `engine.cpp:451`) |
| GGUF v2/v3 parser | zero-copy map + tables | PASS | `src/gguf/gguf_reader.h`, `gguf_reader.cpp` |
| Arch registry | llama/qwen2/3/moe/mixtral/olmoe | PASS(limited) | `arch_registry.cpp:14-15,92-184` |
| Tokenizer (BPE) | GGUF merges | PASS | `src/tokenizer/*` |
| Sampler | greedy/top-k/top-p/min-p | PASS | `src/tokenizer/sampler.*` |
| Scalar dequant/GEMV | all listed formats | PASS | `src/kernels/ref_scalar.cpp` |
| AVX2 GEMV | f32/f16/bf16/q8_0/q4_0 | PASS | `src/kernels/x86_avx2.cpp:42-153` |
| **AVX-VNNI GEMV** | Q4_K…Q6_K SIMD | **GAP** | `dispatch.cpp:28` sets flag, never used |
| Expert index (packed 3D) | (layer,expert,part)→extent | PASS | `src/moe/expert_index.cpp:37-88` |
| Split (2D) experts | per-expert tensors | **REFUSED** | `expert_index.cpp:43-45` |
| Logical Cache L | deterministic routing | PART | `logical_cache.cpp` — `layer` ignored (`:40,:63`) |
| Physical Store P (Regime A) | zero-copy mapped | PASS | `physical_store.cpp:239-244` |
| Physical Store P (Regime B) | copy via pread | PART | `physical_store.cpp:222-265` — no batching |
| Slot table | O(1) L1-resident | **GAP** | `physical_store.cpp:117-125` linear scan |
| KV cache | compressed (turbo3/roto4) | **GAP** | `kv_cache.cpp:22` FP32 only |
| Attention | SWA / sinks / retrieval | **GAP** | `engine.cpp:52-71` full O(n) FP32 |
| Prefill | layer-major expert sweep | **GAP** | `engine.cpp:722` token-major loop |
| Decode dispatch | flat (expert,tile) queue | **GAP** | `engine.cpp:578-598` per-expert loop |
| MTP / speculative | 3–5 draft tokens | **PART** | neural DSpark drafter (`--drafter`/`--spec`, `src/vm/dflash.cpp`): exact greedy output, correct but not yet faster (one target forward per committed token, no batched Inkling forward); suffix lookup still absent. See README "Speculative decoding" |
| Vulkan UMA | zero-copy iGPU | **GAP** | absent |
| ARM NEON/i8mm | second kernel family | **GAP** | absent (`topology.cpp:11` x86-only) |
| Bitplane sidecar/repack | 2-bit cold plane | **GAP** | absent |
| Memory-pressure elasticity | arena shrink on trim | **GAP** | absent |
| Gate 0/A/B tests | parser/parity/determinism | PASS | `tests/test_gate*.cpp` |
| Long-context benchmark | RULER/LongBench | **GAP** | only `moksha_bench` |

**Uninspected / not run:** `tests/test_dequant.cpp`, `test_evict.cpp`, `test_loop.cpp`,
`test_gguf.cpp`, `test_tokenizer.cpp` bodies (headers + CMake confirm they exist and are wired);
`src/tokenizer/*` and `src/core/threadpool.cpp` bodies (contracts confirmed via call sites);
`gguf_reader.cpp` body (header contract confirmed). **No build or test was executed in this
audit** — all PASS statuses are "code present + wired", not "recompiled green here". The
README's Gate results are treated as SUPPORTED (real fixtures + oracle), not independently
reproduced.

---

## 3. Component map (what exists, and how it is wired)

```
                         ┌───────────────────────────── PUBLIC C ABI ─────────────────────────────┐
                         │  include/moksha.h  (load / eval / generate / tokenize / logits)        │
                         └───────────────┬───────────────────────────────────────────────────────┘
                                         │  src/moksha_api.cpp
                                         ▼
   ┌──────────────────────────────── VM Engine (src/vm/engine.cpp) ────────────────────────────────┐
   │  load(): gguf.open → arch_resolve → tokenizer.init → experts.build → logical.init → kv.init   │
   │          → store.init → resolve_tensors → arena.alloc(activations)                            │
   │  forward(token,pos):  embed → per-layer{ rmsnorm → q/k/v gemv → rope → kv.write → attention  │
   │          → wo → +res → rmsnorm → moe() } → out_norm → lm_head gemv → logits                    │
   │  prefill(): for each token → forward()      ← TOKEN-MAJOR (not layer-major)                    │
   └───┬─────────────┬─────────────┬─────────────┬─────────────┬───────────────────────────────┘
       │             │             │             │             │
       ▼             ▼             ▼             ▼             ▼
  GgufFile      ExpertIndex   LogicalCache   PhysicalStore   KvCache        KernelTable
  (mmap+tabs)   (offsets)     (co-select)    (slots/pread)   (FP32 ring)    (dispatch)
       │             │             │             │             │             │
       │             │             │             │             │        ┌────┴─────┐
       │             │             │             │             │        ▼          ▼
       │             │             │             │             │   AVX2 kernels  scalar oracle
       │             │             │             │             │   (5 formats)   (all formats)
       │             │             │             │             │
       └─────────────┴─────────────┴─────────────┴─────────────┴──────► PAL (src/pal/)
                                   (all state in one static Arena)     vm_reserve/mmap/pread/fadvise
                                                                        (NO io_uring/O_DIRECT/IoRing)
   ThreadPool (src/core/threadpool) ── row-parallel gemv + attention heads
   Telemetry  (src/core/telemetry) ── JSONL events
```

**Data-flow of one routed expert (decode):** `moe()` router softmax → top-k select →
`order_ascending` → for each expert: `store.acquire(gate/up/down)` → 3× `gemv` → `swiglu` →
`down` → weighted accumulate. Prefetch/hint are advisory and never change logits.

---

## 4. Methodology flow charts

### 4.1 Token lifecycle (as implemented)

```
        ┌──────────────┐   tokenize    ┌──────────────┐   for each id   ┌───────────────────────┐
        │  prompt text │──────────────►│  ids[]       │───────────────►│  forward(id, pos)     │
        └──────────────┘               └──────────────┘                └──────────┬────────────┘
                                                                                │  (prefill = this N times)
                                                                                ▼
   ┌─────────────────────────────── forward(token,pos) ───────────────────────────────┐
   │  x = dequant(token_embd[token])                                                   │
   │  for l in [0, loop_begin):            run_layer(l, kv=l)                          │
   │  for r in [0, loops): for i in span:  run_layer(lb+i, kv=lb+i*loops+r)            │
   │  for l in [loop_end, n_layer):        run_layer(l, kv=...)                        │
   │  logits = lm_head(rmsnorm(x))                                                     │
   └───────────────────────────────────────┬───────────────────────────────────────────┘
                                            ▼
   ┌──────────────────────────── run_layer(l, kv_slot) ──────────────────────────────┐
   │  xb = rmsnorm(x, attn_norm)                                                       │
   │  q,k,v = gemv(wq,wk,wv,xb); (+b) ; q/k rmsnorm ; rope(q,k,pos)                   │
   │  kv.k[slot,pos]=k ; kv.v[slot,pos]=v                                              │
   │  attn = softmax(q·kᵀ/√d)·v   over t=0..pos     ← FULL O(pos) FP32, no SWA/sink    │
   │  x += gemv(wo, attn)                                                              │
   │  xb = rmsnorm(x, ffn_norm)                                                        │
   │  moe(l, xb)  ──► (dense: 3 gemv)  or  (MoE: route → per-expert 3 gemv → reduce)   │
   └───────────────────────────────────────────────────────────────────────────────────┘
                                            ▼
   ┌───────────────────────────── moe(l, x) ─────────────────────────────────────────┐
   │  router = softmax(gate_inp·x) ; sel = top_k ; order_ascending(sel,w)             │
   │  store.hint(layer, sel) ; if pred: store.hint+prefetch(layer, pred)              │
   │  for e in sel:  wg,wu,wd = store.acquire(l,e,0/1/2)                             │
   │                 gu=gemv(wg,x); uu=gemv(wu,x); act=swiglu(gu,uu)                  │
   │                 down=gemv(wd,act); moe_out += w[e]*down                         │
   │  (+ shared expert) ; x += moe_out ; logical.record(l,sel) ;                      │
   │  pred = logical.predict(l+1)                                                      │
   └───────────────────────────────────────────────────────────────────────────────────┘
                                            ▼
                         ┌───────────────────────────────────────┐
                         │  sampler: argmax/top-k/top-p → next id │──► on_text callback
                         └───────────────────────────────────────┘
```

### 4.2 L + P determinism contract (the one thing that is architecturally sound)

```
   ROUTING (L, math, I/O-blind)                STORAGE (P, timing only)
   ┌────────────────────────────┐             ┌─────────────────────────────────┐
   │ router softmax → top-k     │             │ Regime A: run over mmap bytes    │
   │ order_ascending(expert_id) │             │ Regime B: pread into slot arena  │
   │        │                   │             │   victim = LFU(+aging)/next-use  │
   │        ▼                   │             │   miss ⇒ load, hit ⇒ reuse       │
   │  sel[], w[]  ──────────────┼────────────►│  acquire(l,e,part) → bytes       │
   └────────────────────────────┘             └─────────────────────────────────┘
                 │                                           │
                 └──────────────► 3×gemv → swiglu → reduce ◄┘
                                     (ascending id order)
   INVARIANT: P never changes sel[], w[], or reduction order  ⇒  Gate B (0-byte logit diff)
```

### 4.3 Target-state flow (what the docs promise but is NOT built) — dashed = missing

```
   prompt ─► [Layer-Major Expert Sweep]  ─► [Flat (expert,64-row) atomic work queue]
                ✗ token-major today            ✗ per-expert loop today
   KV:  FP32 ring ─► [sink+recent exact] + [FWHT-rotated Lloyd-Max turbo3/roto4]  ✗ none
   I/O: pread loop ─► [io_uring/IoRing QD24-48 + O_DIRECT coalesced DMA]         ✗ none
   GEMV: scalar K-quant ─► [vpdpbusd + vpshufb LUT, in-register]                 ✗ none
   decode: 1 token ─► [DSpark drafter, 7-token block verify]                     ~ drafter done,
                                                                                    verify unbatched
                     [suffix lookup]                                                  ✗ none
   prefill N>1 ─► [UMA Vulkan zero-copy GEMM]                                    ✗ none
```

---

## 5. Findings (evidence-backed, prioritised)

Priority is impact on the *low-RAM / large-model* goal; confidence is separate.

### P1 — core capability missing on the target path

- **F1 — KV cache is uncompressed FP32.** `src/kv/kv_cache.cpp:22`
  `bytes_ = n_layer*n_ctx*stride*sizeof(f32)`. At 32K ctx, Qwen3-30B-A3B KV ≈ 3.15 GB FP32
  (docs' own number, `MERITS…md:47`). This RAM is taken directly from expert residency.
  *Impact:* caps context and/or forces more SSD streaming. *Fix:* implement the already-designed
  `turbo3`/`roto4` (FWHT + Lloyd-Max) path in `src/kv/`. *Acceptance:* Gate B stays 0-byte
  (compression is deterministic); measured KV bytes drop 3.5–5×; logits within declared tol.

- **F2 — No batched/high-QD I/O; Regime B is synchronous per-expert pread.**
  `src/pal/pal.h` (no ring/O_DIRECT), `physical_store.cpp:222-232` (`load_into` loops 3 parts
  sequentially), `:315-331` (prefetch batches only into free slots). *Impact:* when model ≫ RAM
  (the corpus has 20–78 GB files) cold-miss throughput is the binding constraint; QD=1 pread
  ~590 MiB/s vs 2.5–4.5 GB/s coalesced (docs). *Fix:* add `io_uring`/`IoRing` + `O_DIRECT`
  backends behind PAL, coalesce (gate,up,down) extents, raise QD. *Acceptance:* `moksha_bench`
  shows higher decode tok/s at fixed slots; Gate B unchanged.

- **F3 — K-quants and all sub-4-bit formats have no SIMD; `avx_vnni` detected but unused.**
  `dispatch.cpp:20-35` (AVX2 only for 5 float/legacy formats), `:28` (`avx_vnni` never
  dispatched). Real corpus is mostly `Q4_K_M/Q5_K_M/Q6_K/IQ*`. *Impact:* flagship models run at
  scalar speed; VNNI silicon on 135H/235U is idle. *Fix:* `gemv_vnni.cpp` (vpdpbusd) +
  `gemv_lut_pshufb.cpp` for K-quants/IQ. *Acceptance:* Gate A parity per new kernel (not
  scalar-vs-scalar); tok/s uplift on a Q4_K_M model.

- **F4 — Prefill is token-major, so each expert is re-touched per prompt token.**
  `engine.cpp:722` loops tokens calling `forward`; `moe()` acquires per token. *Impact:* the
  "load each active expert at most once per prompt" claim (`README:26`) is false; multi-turn
  prefill thrashes a small slot ring. *Fix:* layer-major sweep bucketing prompt tokens by expert.
  *Acceptance:* expert `loads` per prompt ≈ unique experts, not ×N tokens; TTFT down.

### P2 — material integration / throughput / verification gaps

- **F5 — Slot lookup is O(n_slots) linear scan, not an L1 uint16 table.**
  `physical_store.cpp:117-125`. *Impact:* 3×k linear scans/token at 4096 slots; not L1-resident.
  *Fix:* direct-mapped `uint16_t slot_table[n_layer*n_expert]`. *Acceptance:* Gate B unchanged;
  fewer cycles/acquire.

- **F6 — Decode is per-expert, not a flat (expert,tile) atomic queue.**
  `engine.cpp:578-598`. *Impact:* P-core/E-core stragglers; coarse MoE (Mixtral 96 MB experts)
  underutilised. *Fix:* flatten tiles into one atomic cursor.

- **F7 — `LogicalCache` ignores `layer` (global co-selection, not per-layer Fate).**
  `logical_cache.cpp:40,63` `(void)layer;`. *Impact:* prefetch hint quality capped → README's
  "hint is redundant" result. *Fix:* per-layer co-selection tables. *Acceptance:* lookahead%
  rises in `moksha_bench`; Gate B unchanged.

- **F8 — No long-context correctness harness (RULER/LongBench).**
  Only `moksha_bench` exists. *Impact:* cannot validate any KV-compression/context claim.
  *Fix:* add `run_logits_probe`/RULER subset. *Acceptance:* nightly gate.

- **F9 — Loader refuses the formats/archs that dominate the corpus.**
  `types.h:279-296` (IQ*/PTQ1_0/PQ2_0/MXFP4/NVFP4/Q4_1/Q8_K unsupported), `arch_registry.cpp:24-38`
  (qwen35/qwen3next/deepseek/gptoss refused). *Impact:* most 20–78 GB models won't load.
  *Fix:* add IQ4_XS/IQ2/IQ3 + ternary + NVFP4/MXFP4 decode; add qwen35/gptoss/deepseek blocks.
  *Acceptance:* `--inspect`→load→1-token logits on one file per format/arch.

- **F10 — Windows PAL prefetch is partly no-op; no memory-pressure elasticity.**
  `pal_windows.cpp:112-134` (`advise_willneed`/`dontneed` no-ops), no `onTrimMemory` path.
  *Impact:* Regime A cold reads + low-RAM phones. *Fix:* `PrefetchVirtualMemory` +
  `DiscardVirtualMemory`/arena shrink.

- **F10b — Deeper read queues are not the lever; the file's age is.** A run reads faster from a
  freshly written copy of the same bytes than from the model file as shipped. `physical_store.cpp:308-320`
  splits an expert copy into 128 KiB chunks and runs one `pread_exact_async` per chunk over the
  pool, so each chunk costs one submit and one wait. Every number below opens the file with
  `FILE_FLAG_NO_BUFFERING`, reads random 2 MiB extents in 128 KiB chunks, 4 threads, 512 MiB per
  run, on G: (XPG GAMMIX S70, NVMe):
  - the 53.5 GiB V4 model file: 0.37, 0.39, 0.40; 0.37, 0.39, 0.40 seven minutes later; 0.34,
    0.40, 0.39 in a third session. One thread 0.25-0.30. Sequential 1 MiB requests 1.49-1.88.
    `fsutil file queryextents` reports **one** extent.
  - a fresh 50 GiB copy of the same bytes on the same volume: 1.95, 1.94, 1.92 straight after the
    write; 1.79, 1.77, 1.73 after 10 minutes idle; 1.82, 1.81, 1.76 in a third session.
    Sequential 1 MiB requests 2.18-2.90. `fsutil` reports **102** extents.

  *Impact:* a paged run on the file as stored today should expect about **0.4 GB/s**, and one
  reading a rewritten copy about **1.8 GB/s**. Fragmentation is ruled out as the cause, since the
  slow file is the contiguous one. The cause is **inferred** to be block age: the model was
  written in August and the copy a few minutes before the test, so the copy's blocks were still
  in the drive's fast write path. Whether a copy keeps that rate for days is untested.
  *Fix:* none in the engine. Rewrite the GGUF (copy, delete, rename), re-measure, and measure
  again a day later. Queue depth still cannot beat a file's own rate: on the model file four
  reads in flight reach it (0.37 against 0.25 for one), and posting 32 or 128 before waiting does
  not beat that (0.38 and 0.33).



Three Windows routes to get model bytes from NVMe towards a device, if a GPU path is ever
built. None has a target today: `src/` has no GPU code. Checked 2026-12-10.

| Route | Reaches VRAM with no CPU copy | Notes |
|---|---|---|
| DirectStorage into a `D3D12_HEAP_FLAG_SHARED` buffer, then import the shared NT handle (`hipImportExternalMemory` or the CUDA equivalent), and share a fence as an external semaphore | Yes | Read-only by design (Microsoft's own README). Works on Windows 10 and 11. Adds a D3D12 device to the process. |
| `IoRing` batched reads into pinned host memory, then `hipMemcpyAsync` | No, it stages through RAM | `ioringapi.h`, minimum build 22000. It cuts CPU overhead per read, not the drive's cold-read rate. |
| `hipFile` / `cuFile` (GPUDirect Storage) | Yes | Linux only. NVIDIA states that GDS is not supported on Windows. |

The published DirectStorage figures (11.7 GB/s on an RTX 3060 over a PCIe 3.0 x4 drive) are
above that link's ceiling, so they are cache-warm and **inferred** to be page-cache reads,
not device reads. Do not use them as a cold-read target. No storage API lifts the read rate
of the file it reads (F10b); DirectStorage removes the copy and the per-read CPU cost, which
is a different saving.

**No-cache reads, added 2026-12-10.** `--no-cache` on `moksha_bench` opens the model file with
`FILE_FLAG_NO_BUFFERING` (`pal::open_ro_direct`) and reads each expert part as one sector-aligned
span through a per-thread staging buffer (`PhysicalStore::read_aligned`), so the page cache is out
of the path and the counters describe the drive. It implies `--paged --copy`. Same file, same
128-slot ring, 8 threads, 10-token prompt:

| run | decode | fingerprint |
|---|---|---|
| page cache | 145-240 ms/token | `298ad347e74cf6bd` |
| no cache | 1043, 1046 and 1416 ms/token | `298ad347e74cf6bd` |

The logits and the eight emitted tokens are identical in both modes, so the switch is cache-only
as claimed. Load counts move a little (6887 against 6897) because prefetch timing changes which
misses land where; the result does not. So at 128 slots on this file a decode token waits on the
device for about a second, and the quicker figure was RAM.

**Paged decode, measured 2026-12-10.** The V4 file cannot be run: `arch: 'deepseek4' needs
the DeepSeek V4 sparse-attention block layout` is the clean refusal. `moksha_bench` now prints
the store counters and one `stopped` line for that case, carrying the reason, the file, the
mode, the ring and step counts, and the time the attempt took, so a refusal cannot read as if
no run was made. The run below uses
`Qwen3-30B-A3B-abliterated-erotic.i1-Q2_K.gguf` (11.2 GiB, 48 layers, 128 experts, top 8),
`--paged --copy`, 10-token prompt, 8 threads, 96 GiB box.

| ring | decode | bytes read | per token | misses/loads |
|---|---|---|---|---|
| 128 slots | 6.11 tok/s, 164 ms | 10.48 GiB over 16 extra tokens | 655 MiB | 13023/13023 |
| 1024 slots | 10.55 tok/s, 95 ms | 7.97 GiB total | 348 MiB | 4140/13023 acquires |

At ring 128 the arithmetic against the 0.39 GB/s file rate would be 1.68 s per token, and the
run took 0.164 s. That gap is the page cache, not the engine: an 11.2 GiB model on a 96 GiB box
is resident after the first pass, so the 655 MiB a token counts as read costs RAM bandwidth
(655 MiB / 164 ms is 4.0 GB/s, above the drive's own rate). No supported file here is larger
than RAM, so a real "how much of a token is disk" figure needs a file bigger than 96 GiB, and
the only two that size are the V4 and V4.1 files this build refuses.

**Ring size, measured 2026-12-10.** Same method (`--paged --copy --no-cache`, 8 threads, 10-token
prompt, 96 GiB box, 82.9 GiB reported free). A slot costs what the largest expert part in the file
costs: 1.93 MiB on the 30B Q2_K, 3.69 MiB on `Qwen3-Coder-53B-A3B ... i1-Q4_K_M.gguf` (29.9 GiB,
10752 slots, 28.6 GiB of expert payload).

| file | ring | ring size | decode | loads / evictions |
|---|---|---|---|---|
| 30B Q2_K | 128 | 0.24 GiB | 926 ms | 6897 / 6850 |
| 30B Q2_K | 256 | 0.48 GiB | 905 ms | 6852 / 6770 |
| 30B Q2_K | 512 | 0.97 GiB | 570 ms | 4324 / 4171 |
| 30B Q2_K | 1024 | 1.93 GiB | 263 ms | 2170 / 1882 |
| 30B Q2_K | 2048 | 3.87 GiB | 161-201 ms | 1528-1665 / 217-351 |
| 30B Q2_K | 4096 | 7.73 GiB | 200 ms | 1645 / 0 |
| 30B Q2_K | 6144 (whole model) | 11.60 GiB | 159-198 ms | 1645 / 0 |
| 53B Q4_K_M | 2048 | 7.38 GiB | 1003 ms | 6233 / 4170 |
| 53B Q4_K_M | 10752 (whole model) | 38.76 GiB | 481 ms | 4038 / 0 |
| 53B Q4_K_M, `--ram-gb 16` | 3687 (rule) | 13.29 GiB | 474 ms | 4048 / 346 |
| 53B Q4_K_M, `--ram-gb 16` | 2048 | 7.38 GiB | 1505 ms | 6233 / 4170 |

Two things read out of it. First, the gain saturates at the working set, not at the model: 30B at
2048, 4096 and 6144 slots all touch 1645 of 6144 experts on this prompt and all land in 159-201 ms,
so the 7.7 GiB between 2048 and 6144 buys nothing here, and the spread inside that band is noise.
The 53B is the opposite case, because 18 tokens touched 4038 of its 10752 experts: 2048 slots miss
4170 times and the whole-model ring misses none, for 2.1x the speed. A ring smaller than the working
set pays per token; a ring larger than it pays once, in RAM. Second, the ring's cost is set by the
biggest expert part in the model, so one slot per (layer, expert) holds 38.8 GiB on the 53B for
28.6 GiB of weights. The extra 10 GiB is not wasted in principle (a small expert can sit in a big
slot), but it is RAM that a plain sum of the expert extents would not ask for.

**What the slot budget rule does with that, and whether to change it.** `engine.cpp:1001` sizes an
unpinned ring as `(budget - dense - kv - scratch) / slot_bytes`, capped at one slot per
(layer, expert) and at 65535, floor 4. On this box that cap, not RAM, binds: the rule returns the
whole model for both files above (6144 and 10752 slots, peak RSS 13.3 and 42.3 GiB, against 82.9
GiB free). The formula earns its keep only when the budget is pinned: at `--ram-gb 16` on the 53B
it picks 3687 slots and 474 ms/token, where the 2048 ring it replaces gives 1505 ms. So the rule
should keep its shape. Two guards are now in (`engine.cpp:1001`, built 2026-12-10), and neither
changes the arithmetic when the model cap binds:

- Leave the page cache something. At `--ram-gb 16` on the 53B the rule spends 15.0 of 16.0 GiB
  (RSS 16.2 GiB with the mapping) on the arena, and the dense weights are mapped, not resident, so
  every dense read on every token wants page cache the budget no longer has. The rule now holds back
  `min(2 GiB, 10%)` of the budget before the division. On the 35B Q4_K_M (2.46 MiB slots) a pinned
  `--ram-gb 8` ring now comes out at 2096 slots (5.04 GiB); the hold-back there is 0.8 GiB, about
  330 slots. A default run is unchanged, because the whole-model cap binds first (10240 slots,
  24.61 GiB). *Inferred:* the cost of the
  squeezed cache is not measured here, because no file on this box is larger than RAM with
  `--no-cache` off.
- Say the target out loud: ring >= working set. The rule cannot know the working set at load, but the
  engine now prints the ring at load, so a ring below the model is visible:

  ```
  moksha: ring: 10240 slots x 2.46 MiB = 24.61 GiB; model has 10240 (layer, expert) pairs
  moksha: ring: 2096 slots x 2.46 MiB = 5.04 GiB; model has 10240 (layer, expert) pairs (ring below the whole model)
  ```

  Same 35B file, default budget then `--ram-gb 8`. The line prints whenever a slot ring exists, so
  a user-pinned `--slots` shows too.

The `avail / 10`, cap-4096 rule in `physical_store.cpp:99-105` is a second, disagreeing formula. It
only runs when the engine passes `n_slots == 0`, and the engine floors its own choice at 4, so it is
dead from the engine path and should be removed or replaced with the same expression.

The same document set does support one thing Moksha already has. PSR (2610.34721, section
32.1) routes against a deterministic logical cache so that transfer timing can move only the
clock, never the selection. That is the `L`/`P` split in this engine, and it is what makes
Gate B possible. PSR also measured speculative decoding with block-level expert selection as
slower than its own predictor on OLMoE, which agrees with the expert-prediction note in
`docs/SUFFIX_DRAFTER_CANDIDATE.md` section 7.

### P3 — polish / honesty

- **F11 — Docs describe built features in present tense.** `README:18-31` "Core Architectural
  Breakthroughs" reads as shipped; Status/Backlog later correct it. Recommend a one-line banner.
- **F12 — `moksha_bench` default `zero_copy=true` even without `--paged`** — harmless (resident
  ignores it) but `--copy` semantics are subtle; already documented `README:119-122`.

---

## 6. Mapping `trimmed-report.md` → Moksha (what to adopt, ranked for low-RAM/large-model)

The trimmed-report maps 56 papers + 10 doc one-liners onto **ligguf-XL** hooks. Below is the
subset that moves Moksha's goal, with the Moksha hook each would touch. Status = Moksha today.

| Priority | Technique (report #) | Moksha hook | Today | Why it matters here |
|---|---|---|---|---|
| **1** | TurboQuant online KV VQ (29) + Roto4/rot3 | `src/kv/kv_cache.cpp` | GAP | 3.5–5× KV shrink → more experts resident (F1) |
| **1** | StreamingLLM sinks + window (30) | `engine.cpp:52-71` attention | GAP | bounded KV at long ctx |
| **1** | H2O/SnapKV/Quest query-aware KV (31,32,34) | attention loop | GAP | keep hot KV, evict cold |
| **1** | DuoAttention/RazorAttention retrieval heads (36,37) | per-head budget | GAP | full history only where needed |
| **1** | MoE-Infinity request-trace cache (1) | `moe()`/`physical_store` | GAP | prefetch the *right* experts (F7) |
| **1** | HOBBIT mixed-precision expert loads (2) | `physical_store.cpp:364` | GAP | cold tail at lower bits |
| **2** | DAOP predictive pre-calc (4) | `logical_cache.predict` | PART | better lookahead (F7) |
| **2** | Expert pruning/skip (7), EAC-MoE (8) | router top-k | GAP | fewer expert loads |
| **2** | PowerInfer hot/cold locality (10) + PowerInfer-2 (11) | `matmul`/slot policy | PART | the L+P substrate exists; locality not exploited |
| **2** | Speculative/EAGLE/Medusa (42-47) + MoE-Spec (48) | `generate()` | GAP | 1.6–2.2× tok/s; gate on bytes/accepted |
| **2** | Activation sparsity skip (49,50,54) | `ffn_swiglu`/layer loop | GAP | skip FFN on easy tokens |
| **2** | KIVI/KVQuant/GEAR KV quant (26,27,28) | KV cache | GAP | 2-bit KV |
| **3** | GPTQ/AWQ/SmoothQuant/QuaRot/SpinQuant (14-17,23,24) | weight prep / hadamard | PART | rotation to make low-bit usable |
| **3** | QMoE/QuIP#/Additive/SVD-LLM/ASVD (9,20,21,22,52,53) | dequant/`read_llama` | GAP | sub-2-bit capacity |
| **3** | SSD-offload energy (13) | `timed_inference` | GAP | log joules/token, not just bytes |
| **3** | LongBench/RULER (40,41) | new harness | GAP | validate context (F8) |
| **3** | AlignKV/SealKV/PACER/DLA one-liners | KV + prefetch | GAP | block-aligned selection, trellis KV, expert prefetch |

**Net:** the report's biggest wins for Moksha are the **KV-compression cluster (#26–39, 29)** and
the **MoE-caching cluster (#1–8)** — precisely F1/F2/F7. Speculative decoding (#42–48) is the
biggest *speed* lever but must stay gated behind a bytes/accepted-token estimator on paged runs
(their #13/#48 caution, and `MERITS…md:101`).

---

## 7. Proposed build tasks (gated on acknowledgement — none created yet)

Ordered by goal impact. Each has deps, effort, steps, acceptance. **I will not create issues,
tickets, or task records until you acknowledge and say where.**

| ID | Task | Deps | Effort | Acceptance |
|---|---|---|---|---|
| T1 | `turbo3`/`roto4` KV compression (FWHT+Lloyd-Max) in `src/kv/` | — | M | KV bytes ↓3.5–5×; Gate B 0-byte; logits ≤ tol |
| T2 | Attention sinks + sliding window + per-head budget | T1 | M | long-ctx memory bounded; RULER subset passes |
| T3 | `gemv_vnni.cpp` (vpdpbusd) + `gemv_lut_pshufb.cpp` for K-quants/IQ | — | L | Gate A parity per kernel; Q4_K_M tok/s ↑ |
| T4 | PAL `io_uring`/`IoRing` + `O_DIRECT`, coalesced (gate,up,down), QD↑ | — | L | decode tok/s ↑ at fixed slots; Gate B 0-byte |
| T5 | Layer-major prefill sweep | T4 | M | expert loads/prompt ≈ unique; TTFT ↓ |
| T6 | Flat (expert,64-row) atomic decode queue + O(1) slot table | — | M | P/E balance; Gate B 0-byte |
| T7 | Per-layer Fate predictor | — | S | lookahead% ↑; Gate B 0-byte |
| T8 | IQ4_XS/IQ2/IQ3 + ternary + NVFP4/MXFP4 decode | T3 | L | load+1-token logits per format |
| T9 | qwen35 / gptoss / deepseek block support | — | L | load+generate on one corpus file each |
| T10 | MTP + suffix-lookup speculative (gated by bytes/accepted) | T3,T5 | L | ≥1.3× tok/s, bytes/accepted gate holds |
| T11 | RULER/LongBench harness + nightly gate | T1,T2 | M | CI gate green on 8/16 GB caps |
| T12 | Windows PrefetchVirtualMemory + memory-pressure arena shrink | — | S | no double-buffer; low-RAM trim handled |

**Suggested first wave (biggest goal impact, lowest risk):** T1, T3, T7 (all keep Gate B
bit-identical), then T4/T5. T8/T9 unlock the actual large corpus files.

---

## 8. Residual risks & honest limits

- No build/test was run in this audit; "PASS" means *code present and wired*, not *recompiled green
  on this machine*. First build task should re-run `make test` and record real output.
- The corpus is dominated by formats (IQ*, ternary, NVFP4/MXFP4) and archs (qwen35, gptoss,
  deepseek4) Moksha refuses today — so "run really large models" is blocked on T8/T9 first, before
  the speed work pays off.
- Speculative decoding can *hurt* on paged MoE (their #13/#48); keep it gated.
- Cold-miss bandwidth is a hard wall (`MERITS…md:75`): a 53–78 GB model on a 2.5 GB/s SSD is
  physically capped; the realistic target is fine-grained 12–35B MoE (Qwen3-30B-A3B, Mellum2.1,
  LFM2.5-24B-A2B) on 16 GB, and Q2/Q3 35B on 8 GB phones.

---

## 9. Acknowledgement gate

Please confirm:
1. Do you accept this audit and its findings (F1–F12)?
2. Which tasks (T1–T12) should I proceed to implement, and in what order?
3. Where should task records live (in-repo `docs/` checklist, GitHub Issues — requires your
   explicit approval of that destination — or nowhere)?

No tasks have been created. Awaiting your acknowledgement.

---

## 10. Build progress log (implementation)

**Machine:** AMD Zen3, 16 identical P-cores, AVX2+FMA3+F16C+BMI2, **no AVX-VNNI / no AVX-512**,
Windows + MinGW-w64 g++ 13.2. All builds/tests run natively here.

**Baseline:** fixed a real Windows portability bug — `PROCESSOR_RELATIONSHIP::EfficiencyClass`
absent in older MinGW SDKs; guarded with `MOKSHA_HAS_EFFCLASS` (Zen3 has no E-cores, so all cores
stay Performance). After fix: all 7 original tests PASS.

| Task | Status | Evidence |
|---|---|---|
| T1 — Q4_0 compressed KV ring (`--kvq4`) | **DONE** | `test_kvcompress`: ring 98,304→13,824 B (7.1×), compressed resident==paged 0-byte, FP32-vs-kvq4 rel 0.091. Real model: private RAM 325→132 MB |
| T7 — per-layer Fate predictor | **DONE** | per-layer co-selection with 16 MiB cap + global fallback; Gate B still 0-byte |
| T3 — AVX2 K-quant GEMV | **PARTIAL (high coverage)** | AVX2 `gemv_q4_K`+`gemv_q5_K`+`gemv_q6_K` done, Gate A parity 1.5e-05/9.5e-06/3.8e-06 (covers Q4_K_M/Q5_K_M/Q6_K models); Q2_K/Q3_K + IQ4_NL + VNNI remain |
| T6 — O(1) slot table | **DONE** | direct-mapped (layer,expert)->slot+1; find_slot O(1); test_evict 18 configs bit-identical |
| RAM overhead | **DONE** | meta arena 256→64 MB (was the ~244 MB fixed cost); measured private 325→132 MB with --kvq4 |
| T8 — new formats | **DONE (26 formats)** | +IQ4_XS/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/TQ1_0/TQ2_0/Q1_0/Q4_1/Q2_0/MXFP4/NVFP4/ROCmFP4(100)/ROCMFP4_FAST(101)/ROCMFP6(102)/ROCMFP2(107). Remaining: IQ1_S/IQ1_M, PTQ 142/143 |
| T9 — archs | **PARTIAL** | gpt-oss DONE (sinks+SWA+post_attention_norm+router bias+head_dim; **gpt-oss-120b 59GB loads+generates**). Remaining: qwen35 (Gated DeltaNet), deepseek (MLA), nemotron (Mamba2) |
| T11 — long-ctx probe | **DONE** | `--ctx-tokens N` in bench |
| T12 — Windows prefetch | **DONE** | PrefetchVirtualMemory/DiscardVirtualMemory |
| T2 (sinks/SWA) | **PARTIAL** | done for gpt-oss |
| T4,T5,T10 | NOT STARTED/BLOCKED | io_uring(Linux-blocked), layer-major prefill, suffix lookup. T10's neural drafter landed (DSpark, output-identical) but the verify path costs one target forward per committed token, so the ≥1.3× gate is not met |

**Format support matrix (corpus-driven):** AVX2 for f32/f16/bf16/q8_0/q4_0/q4_1/q4_K/q5_K/q6_K/q2_K/
iq4_nl/iq4_xs/mxfp4/nvfp4/q1_0 (14). Scalar for q5_0/q5_1/q3_K/tq1_0/tq2_0/q2_0/iq2_xxs/iq2_xs/
iq2_s/iq3_xxs/iq3_s (11). **22 formats total.** Remaining corpus formats needing fork-specific
specs: ROCmFPX 100/101/102/107 (layouts not in standard headers), PTQ 142/143, IQ1_S/IQ1_M (grid
extraction), Q8_K (intermediate). Remaining archs: qwen35 (Gated DeltaNet+M-RoPE), gpt-oss
(SWA+sink), deepseek2/4 (MLA), nemotron (Mamba2), bitnet/laguna/flint/dspark/granite.

All 8 test binaries PASS after T1+T7+T3(13 formats)+T6+T8(4 formats)+T11+T12+RAM fix.

**Zen3-specific plan:** real int8/4-bit speedup on this box must come from AVX2
(`vpmaddubsw`/`vpshufb`), not VNNI; cold-expert `prefetch`/`stream_load` and 2 MB huge pages are
the decode wins; the 16 identical cores validate flat work-queue scaling (T6).

---

## 11. Arch implementation research (authoritative specs, from cloned llama.cpp + HF)

Cloned `ggml-org/llama.cpp` (all `src/models/*.cpp` builders) + PrismML docs. Specs below are
implementation-ready; the remaining work is the forward-pass code + validation loop on the huge files.

### deepseek2 MLA (e.g. DeepSeek-Coder-V2-Lite 9.6 GB)
Hparams: n_embd 2048, n_head 16, kv_lora 512, head_k 192 (nope 128 + rope 64), head_v 128, n_rot 64,
n_expert 64 top-6, leading_dense 1, ffn 10944, expert_ffn 1408, ctx 163840, YaRN factor 40 / orig 4096 / logmul 0.0707.
Tensors: `attn_q.weight`[n_embd×n_head*head_k], `attn_kv_a_mqa.weight`[n_embd×(kv_lora+rope)],
`attn_kv_a_norm.weight`[kv_lora], `attn_kv_b.weight`[kv_lora×n_head*(nope+head_v)], `attn_output.weight`.
Forward (MHA form): q=Wq·x → split q_nope/q_pe, RoPE(q_pe); kv_cmpr_pe=Wkv_a·x → split kv_cmpr[kv_lora]/k_pe, RoPE(k_pe);
kv=Wkv_b·kv_cmpr → per-head k_nope/v; K=concat(k_nope,k_pe); softmax(q·K/√head_k)·V; ·Wo.
KV cache stores compressed (kv_cmpr + k_pe) per position; expand via Wkv_b on read.

### qwen35 Gated DeltaNet (Qwen3.5/3.6/Next)
Hybrid: ~75% linear (Gated DeltaNet) + 25% full attention (every 4th layer). Per linear layer:
`attn_qkv`/`attn_gate` (or fused `attn_qkv_gate`), `ssm_conv1d`[dconv×conv_dim], `ssm_dt`[dt_rank],
`ssm_a`[dt_rank], `ssm_alpha`/`ssm_beta`[n_embd×n_v_heads], `ssm_norm`[head_v], `ssm_out`[value_dim×n_embd].
Forward: qkv_mixed = Wqkv·x; conv1d (causal, dconv=4) over qkv; split q,k,v; L2-norm q,k;
alpha=exp(-A·softplus(a+dt)); beta=sigmoid(b); per-head gated delta rule:
S=alpha·S; err=v−Sᵀk; S+=beta·k·errᵀ; o=Sᵀq; gated RMSNorm(o,z); ·Wout. M-RoPE (text→RoPE).

### nemotron / mamba2
Mamba2 fused selective scan (state per layer); `ssm_*` tensors + A/D params. Needs the fused scan kernel.

### Bonsai ternary (PrismML): PTQ1_0 (type 143) = group-128 TQ1_0 packing (qs[24]+qh[2]+f16 d = 28 B/128);
PQ2_0 = group-128 (34 B/128); Q2_0 (42) = upstream group-64. **Weights are Hadamard-rotated: runtime must apply
matching FWHT + sign flips to activations or output is gibberish** (per PrismML docs).

### ROCmFPX (fork types): 100 Q4_0_ROCMFP4 {u8 qs[16]; u8 e[2]} 18 B; 101 FAST {u8 qs[16]; u8 e} 17 B;
102 Q6_0 {u8 qs[24]; u8 e[2]} 26 B; 107 Q2_0 {u8 qs[8]; u8 e[2]} 10 B. Codebook10 {0,1,2,3,4,6,8,10,…}. **DONE.**

---

## 12. DSpark / DFlash block drafter (implemented, measured)

`--drafter PATH` + `--spec` run the model authors' speculative draft for
Inkling-2-Mini (`dspark-Inkling-2-Mini-Q8_0.gguf`, arch `dflash`) beside the
target. Code: `src/vm/dflash.{h,cpp}` (drafter), `Engine::attach_drafter` /
`draft_propose` (`src/vm/engine.cpp`), the tap capture inside
`Engine::forward_inkling`, and the verify loop in `tools/moksha_cli.cpp`.

**Graph, as implemented** (checked against llama.cpp `src/models/dflash.cpp` and
`src/models/dspark.cpp`):

- Target features: `target_layers = [5, 23, 41, 48]` are 1-based layer
  applications, 48 being the final normed row; the others are the hidden state
  before applications 5, 23 and 41. Each drafter layer mixes them with its own
  `ctx_mix` → `ctx_norm` → `attn_k_ctx`/`attn_v_ctx` (per-head norm + rope at the
  token's position) into that position's context K/V.
- Block: the last committed token's embedding (rms-normed with the target's
  `token_embd_norm`) followed by `mask_embd` rows 0..6, at positions `n..n+7`,
  non-causal attention over `[context, block]`, `|q-k| < 1025` on sliding layers.
  Slot 0 is a bonus anchor (`sample_from_anchor = false`), so 7 tokens per block.
- Markov head: `joint = [state, markov_w1[prev], hidden_i, f_rnn]` → `joint_proj`
  (5120→768) → `gate = sigmoid(chunk0)`, `cand = tanh(chunk1)`,
  `state = cand + gate*(state - cand)`, `markov = tanh(chunk2)` → `markov_w2` +
  bias → `col = softcap(30)·tanh((base_i + bias)/30)`; `prev` is the argmax of the
  previous slot.
- Verification is greedy and sequential and evaluates only committed tokens, so
  the emitted text is identical to plain greedy decode (measured: 32/32 tokens
  byte-identical on IQ3_S and Q2_K_XL).

**Measured acceptance** (Q2_K_XL + Q8_0 draft, greedy, 32 tokens, 7 prompts):
36.0% of 455 proposals overall; per slot (hits/tries) 1: 48/65 (74%),
2: 35/47 (74%), 3: 28/34 (82%), 4: 19/26 (73%), 5: 14/18 (78%), 6: 11/14 (79%),
7: 9/11 (82%). The 65 slot-1 tries are too few to resolve a few points of the
gap to the card's 6/7 (86%); the remaining suspects are untested rather than
identified.
Code prompts 51–57%, prose 14%. The upstream card reports 65%/36% on two
prompts; this drafter reproduces that range on code but not on open prose.

**Past the sliding window** (closes the `block_uniform` question): on a
1432-token prompt every drafted slot sits at positions 1432–1560, past the 1025
window, and acceptance there was 75/378 (19.8%, slot 1 32/54) against 64/448
(14.3%, slot 1 39/64) for the same text truncated to 368 tokens. No decay, so the
per-query window stays and upstream's anchor-row sharing is not implemented.
What does grow is cost: the block phase goes 33 → 41 ms because attention spans
1025+ keys for every block row (49 → 86 ms before that phase was threaded),
which is the real long-context cost here.

**Cost** (same box, 32 threads): draft block 49.1 ms/block over 16 blocks =
block 22.6 (projections 12.1, attention 0.3, norms/rope/activation 10.2) +
LM head 14.8 + Markov 11.7; 417 ms before the head/block batching, 104 ms before the rope
cos/sin table was hoisted and masked scores skipped, 94 ms before `markov_w2`
was re-packed to Q8_0 in RAM and the monotone-logit softcap dropped from the
argmax, 82 ms before the block's attention and the Markov GEMV were split
across the target's pool. At `--bake 4` plain decode is 134.7 ms/token and
`--spec` 154.4, i.e. 0.87× (241–244 against 0.94×/0.89× before the bake and the
block fix): verification costs one target forward per committed token, and the
batched alternative measured 0.61–0.66× (below), so it was removed.

**Batched target forward: tried, measured, removed.** A whole-block verification
pass (`forward_inkling_batch` + `inkling_apply_batch`: batched dense projections,
per-position attention, short conv, router and experts, longest-prefix
acceptance) measured 0.61–0.66× plain decode — 2.70 vs 4.12 tok/s (Q2_K_XL code),
2.71 vs 4.13 (prose), 1.60 vs 2.27 and 1.37 vs 2.24 (IQ3_S). The pass is 1.18×
cheaper per position (1436 ms for 7 positions against 7 x 242 ms), but only ~25%
of a decode token is shareable dense work: `linear-projections` 14.3% +
`linear-output` 11.0% against per-position `ffn-down` 31.1%, `ffn-gate-up` 23.8%
and SITU activation 12.3%, and a block commits ~4–5 tokens while each round owes a
sequential bonus forward. It also lost token identity, because batched projections
round differently from the per-token GEMV: prose prompts diverged from plain
decode while code prompts matched. The machinery was reverted rather than kept
behind a flag — the reasoning is the durable part: batching cannot pay while two
thirds of decode is per-position expert work, and grouping a block's expert picks
is the lever that could.

**Activation cost** was the one component that was pure single-core scalar work:
SITU, two `tanh` and an `exp` per element over every routed expert, 12.3% of
decode. Sharing the element range across the pool (`kern::situ` + `situ_task`)
took Q2_K_XL decode 4.47–4.57 → 5.22–5.33 tok/s (219 → 188 ms/token) and IQ3_S
2.22 → 2.38–2.41 (451 → 417 ms), with `ffn-activation` down to 1.8% of the
profile. It stays exact scalar math: vectorising it with the same exp lowering
swiglu uses flipped a greedy token on one of three prose prompts, which `--spec`
cannot absorb, so the only change is which thread computes which element. Greedy
output was byte-identical to the previous binary on 12 model/prompt runs.
Interleaved A/B, 24 tokens, 3 prompts × 2 runs: single-core 4.03–4.15 tok/s
(4.09 mean), pooled 4.63–4.92 (4.79), AVX2 4.58–4.92 (4.80) — the vector buys
nothing over the pool split and loses the token identity, which is why it is not
the shipped form. The activation is 1.7% of decode now (was 12.3%).

**Expert stream: bandwidth-bound, and the answer is bytes.** Measured decode
expert bandwidth is 34.2 GB/s at `--bake 8` and 33.7 GB/s at `--bake 4`, against
40.2 GB/s that a 3 GiB sequential read reaches on this box at 4–32 threads: the
resident expert GEMV is within 15% of the machine, so a faster int-dot kernel has
~1.18× left in it at most, while halving the bytes (`--bake 4` over `--bake 8`)
is 1.30× on Q2_K_XL and 1.40× on IQ3_S, and 1.55×/3.3× over the unbaked source
formats (whose 8.1 GB/s is ALU-bound grid decode, not bandwidth). The bake is not
numerically free, which the bits-per-weight comparison alone would have implied:
against the unbaked model at temperature 0, 2 of 5 greedy 48-token continuations
differ and 2 of 44 positions flip their argmax, with the top-1 logprob moving
0.044 nats on average (mean top1–top2 gap 1.55) and shared top-16 entries 0.135
(median 0.089, p95 0.42, max 0.90). Both settings reproduce on a re-run, so this
is the re-pack, not noise; `--bake 0` is the exact path. Rejected with
measurements: the fused `gemv_gate_up`/`gemv_down` route for Inkling (bit-identical
text, 0–1.3% — 24 dispatches and 16 redundant x-quantizes per application are not
where the time goes), gathers/TLB (85% of achievable bandwidth on contiguous
slabs), and routing overlap. The overlap itself is real and better than chance —
`MOKSHA_ROUTE_LOG` over 71 positions gives 25.1 distinct experts for a 7-position
block's 56 picks on code (24.6 on prose) against 46.5 for independent draws, i.e.
a 2.23×/2.27× reduction in expert weight traffic (1.31× at 2 positions, 1.73× at
4, 2.38× at 8, 2.94× at 12), and L4/L5 route identically at every position —
but the only consumer would be a verify pass, which pays ~1.5× redundant
candidate work plus a bonus forward and measured 0.61×; the 2.23× applies to the
expert component alone (58%), so it recovers ~0.45× of it and cannot close a
1.53× deficit. After baking, the largest remaining slices are
`linear-projections` 27.0% and `linear-output` 21.1% against the experts' 38.2%,
and those dense tensors are still executed in the checkpoint's format.

**The dense bake was built, measured, and reverted.** Re-packing every dense
matrix into Q4_0 (0.34 GiB resident, 0.19 s at load) halves 1.13 GiB/token of
Q6_K/Q8_0 attention traffic and is 1.16–1.17× decode: 134.7 → 115.8 and
135.3 → 116.3 ms/token (7.4 → 8.6 tok/s) on a code and a prose prompt. It also
changes the greedy text on both (`#include`→`struct`, "Why a compiler inlines
small functions?"→"Why does a compiler inline small functions?"), because
Q6_K/Q8_0 → Q4_0 lowers precision where the expert bake raises bits-per-weight
(and the expert bake moves the distribution too — measured above). Unlike a
kernel change, `--spec` cannot absorb that: both plain decode and the verifier
would decode the changed text, so it is a fidelity decision about the model, not
a free 1.17×, and it was reverted rather than kept. The
precision-preserving subset (Q6_K → Q8_0 at `--bake 8`, 0.12 GiB) measured
176.1 vs 179.6 and 178.3 vs 182.8 ms/token — no win. What the dense side has
left is not bytes: it streams at ≈19 GB/s against the baked experts' 33.7 GB/s
and the box's 40.2 GB/s ceiling.

**The drafter's projection pass: measured, fixed (1.17× on the block, 1.4× per
projection).** The "≈8 GB/s" that
used to sit here was two artifacts. The first block of a process pays demand
faults on the drafter's mappings — counted with GetProcessMemoryInfo around
draft_propose: 67,073 and 67,187 page faults on block 1 in two processes, 1–82
on blocks 2–4, 90.7–92.5 ms against 45.1–48.1 ms for the same block on its second
call — which makes its 21 projections run at 6.0–6.4 GB/s against 20–31 for later
blocks, and that one-off was averaged in. 67 k is the drafter's 251 MiB of weights
in 4 KiB pages (64.3 k); at ~0.66 µs per fault they are soft faults served from
the page cache, so the cost is first-touch page-table population, not disk reads. And
`matmul_q8_0_batch_rows` tiled tokens four at a time, so `block_size` = 8 walked
every weight row twice — 2× issued bytes for one useful pass, sitting on the
40 GB/s DRAM ceiling at ~21 GB/s of useful read. The Q8_0 emitter now has an
8-token form (one row per pass, eight accumulators + four weight + four x
vectors) and the batch entry tiles 8 when the call is that narrow, 4 for wider
prefill. 48 greedy tokens, 16 blocks: projections 14.2 → 12.1 ms/block (18.5 →
21.8 GB/s, **1.17×**), block 24.9 → 22.6, draft 51.6 → 49.1 ms, `--spec` 157.3 →
154.4 ms/token. Dense prefill keeps the 4-token tile above nt = 8, so a wider
prompt takes exactly the path the old build took, confirmed at 4 alternating runs
on a 67-token Llama-3.2-1B Q8_0 prompt (157.4 vs 153.5 tok/s, inside the ~5%
run spread); tiling 8 at every width is what the rule avoids, 157.4 vs 122.7
tok/s over 4 alternating runs (1.28× slower), and the one case the rule does
change — a 5–8 token prompt — is 3–13% faster: measured warm on Llama-3.2-1B Q8_0
(interactive mode + `--ids`, weights resident, 20 samples, best sample, ms/token
and total per prefill) 5 tokens 9.2 vs 10.6 (46.0 vs 53.0 ms), 6 tokens 8.0 vs 8.7
(48.0 vs 52.2), 7 tokens 7.1 vs 7.9 (49.7 vs 55.3), 8 tokens 7.1 vs 7.3
(56.8 vs 58.4); the identical-code 4-token control was 42.8 vs 42.8 ms. The rule
stays because tile 8 covers 5–8 tokens in one weight pass where tile 4 needs two. Output byte-identical to an A/B build of the same
source with the tile forced to 4. The 2× the replay removal should have bought is not reached, and the
cause is activation traffic, not DRAM: the one-row form re-reads x once per weight
row, so the rate tracks a row's x footprint. Per call at nt = 8, 32 threads, on
21.5 MiB matrices (test_batch's streaming sweep, nt 5–8): ffn_gate/up at 2304 cols
(74 KiB of x) 33.3 GB/s, ffn_down at 9216 cols (295 KiB) 18.4 GB/s; the two-row
4-token form takes down to 31.8 GB/s (1.7×) and leaves gate/up at 34.5. One 21.5
MiB matrix read repeatedly from L3 gives the same 20.5 GB/s as four from DRAM
(20.2), so the wide-column case is load-bound with DRAM idle. Rows reading above
the box's 40 GB/s ceiling (the narrowest ones) are a two-matrix L3 replay, not a
streaming rate, and are not used as evidence. The 1.4× per-projection figure
(1.0–1.3 → 0.72–0.95 ms) is therefore the narrow-column ops.

**Resolved: the RoPE pairing.** llama.cpp rotates pairs of *consecutive* head
values for the llama family (ggml's `ROPE_TYPE_NORM`), and its converter permutes
the q/k rows for those architectures to suit it; the Qwen, Gemma and Phi families
use `ROPE_TYPE_NEOX`, i.e. half-split pairs `(i, i + head_dim/2)`, on unpermuted
rows. Moksha used half-split for every architecture. Getting llama.cpp's own
layer-0 tensors settled it: `llama-eval-callback` built from this box's source
(MinGW needs a `THREAD_POWER_THROTTLING_STATE` shim and `-D_WIN32_WINNT=0x0A00`
for cpp-httplib) dumps `attn_norm-0`, the raw `Qcur-0`/`Kcur-0`/`Vcur-0`
projections and the post-`ROPE` tensors at 3 values per dimension. On
`[128000, 87]` (llama.cpp adds the BOS itself, so `-p "x"` gives that prefix):
`attn_norm-0` matches to 3.2e-5; undoing moksha's rope reproduces llama.cpp's raw
q to 1.3e-3 and k to 6.8e-3; **re-applying rope to that raw q matches llama.cpp's
consecutive-pair reconstruction to 6.4e-3 and the half-split one to 3.19**. So the
projections, the KV rows and the scale were all right and only the pairing was
wrong, which is why the error grew with the key count and why the hand
recomputation agreed with the engine (both used the same wrong pairing).
`ModelConfig::rope_norm` now selects the pairing per architecture, copied from
llama.cpp's `llm_arch_rope_type` table (NORM for llama/mistral/mixtral/mistral3/
deepseek2, NEOX for everything else this build runs), and
`kern::rope_inplace` takes it as a parameter. Measured: the short gate goes 0.0333
→ 0.0333 at one key, 0.4527 → 0.0690 at two, 2.2450 → 0.0924 at three; the long gate
0.0333 at one key through 0.0924 at its worst bucket, tol 0.750; the Qwen3-4B
oracle is unchanged (half-split, as before) and all 19 tests pass. The history
`tests/test_arch_registry.cpp` pins one pairing per supported architecture (18 of them:
adjacent for llama/mistral/mixtral/mistral3/deepseek2, half-split for the rest, with
qwen35/qwen35moe and inkling2_loop listed as carve-outs that do not run the shared
rope), and fails when a supported arch has no pin — verified by flipping a pin and by
adding a probe arch. The history
below is kept as written: it is what the wrong pairing looked like.

**Open work, in order of payoff:** the logits differential gate is now wired up
(`-DMOKSHA_LOGITS_MODEL=… -DMOKSHA_LOGITS_GOLDEN=…`) and it **fails** on
Llama-3.2-1B Q8_0 against a dump this box's `llama-server` 0.5.0-dev produced:
worst |dlogp| **6.58 nats** at position 11 of a 12-token prefix, argmax wrong at
5 of 12 positions, and two logprobs matching at position 0 (0.03 nats) then
drifting to 0.45, 2.2, 4.2, … as the prefix grows. Feeding the prefix as one
prefill batch or as `prefill(1)` + `eval` gives identical numbers, so it is not a
prefill/decode inconsistency, and an older 1.1.1-dev dump from 8 positions shows
the same growth, so it is not the oracle. **RoPE scaling is ruled out.** The GGUF
carries a 32-entry `rope_freqs.weight` (1.0 for entries 0–14, a ramp of
1.65/3.29/9.67, then 32.0 — i.e. llama-3 scaling folded into a per-dimension
divisor on the inverse frequency, and `inv/table[i]` reproduces llama.cpp's
scaled frequencies exactly). The llama attention path did not apply it, so it was
implemented and measured: on this dump the worst |dlogp| moves 6.5772 → 6.5833,
and on a 47-position dump generated the same way the per-position change is
±0.035 nats even at position 46 while the error there is 8.6 nats. The table only
rescales the long-wavelength dims (18–31), whose angles are ~1e-6 at these
lengths, so it cannot be the cause; the change was reverted rather than shipped
unmeasured. What the numbers do point at is the number of cached keys: error is
0.033 nats at 1 key, 0.453 at 2, then 2.246 at 3, 1.720 at 4, 4.246 at 5, with
argmax flipping from 3 keys on, and 45 of 47 positions fail on the long dump
(worst 8.63 nats). One key means attention output is `v` whatever the scores, so
the fault is in attention over ≥2 keys — the score computation, the softmax or
the KV layout — not in RoPE and not in prefill-vs-decode.

**The two-key trace exonerates attention.** Dumping `q`, the KV rows and the
attention output from the engine and recomputing them by hand reproduces the
engine's own per-head output to **≤1.7e-7** at all 16 layers, at both the 2-key
and the 3-key position: scores are `dot(q,k)/8`, the softmax is over exactly the
`t0..pos` rows, and the GQA mapping is `kv = h / 4`. The KV layout is consistent
with itself — `load_k`/`load_v` return distinct, monotonic rows per position, and
feeding them back through the hand computation reproduces the stored values. Going
one stage deeper, layer 0 was rebuilt from scratch in numpy straight from the
GGUF (Q8_0 dequant, rmsnorm eps 1e-5, rope base 500000) and matches the engine
exactly at position 1: `q` 2e-6, `k`/`v` 1e-6/0, attention output **0**, the
post-attention residual **0**, `ffn_norm` **0**, and the post-MLP residual **0**.
So for a two-key prefix the whole layer — projections, rope, scores, softmax, KV
read, both residuals, SwiGLU MLP — is arithmetically what it should be. The
0.45-nat gap against llama.cpp is therefore not a layout or a score/softmax bug;
it is either a convention difference both implementations share with my reference
(the next candidates are the rope pairing/scale convention and plain f32
accumulation across 16 layers) or something outside the attention stage.
**The gate now reports this directly.** A 3-token golden
(`tests/golden/llama32-1b-q8_0_short.logits`) runs the same comparison in about a
second as `test_logits_ref_short`, and both runs print the worst |dlogp| bucketed
by **how many keys the attention had to look at** (`keys 1`, `keys 2`, …) under
the per-position table. On the short dump: 0.0333 nats at one key, 0.4527 at two,
2.2450 at three — the jump between buckets is the fault, and a candidate fix can
be shown to close a bucket (or not) instead of shifting one aggregate number.

The per-token detail supports "convention, not corruption": at position 1 all
eight reference tokens are off by a *uniform* -0.1 to -0.45 nats (the whole
distribution is slightly flatter), while at position 5 the disagreement is large
and sign-mixed (-4.7 nat on the reference's top token, its argmax lost). Then: what
the block still spends outside its
projections — 10.2 ms/block of norms, rope and a scalar swiglu over 8 × 9216 × 3
rows — then the dense GEMV gap: 240 small GEMVs per token at 19 GB/s, to be split
between per-call overhead and the Q6_K unpack before anything is built.