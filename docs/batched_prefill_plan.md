# Batched Prefill — Design & Implementation Plan

> **Status, 2026-12-10.** Stages A to D are built: `forward_batch()` runs batched QKV/wo GEMM,
> batched attention and the dense FFN, and `moe_batch()` runs the expert step expert-major for
> Q4_K/Q6_K experts. The plan below is kept as written; section "Layer-major prefill" at the end
> covers what is still missing for MoE models.

Goal: replace the token-by-token `prefill()` (currently `forward()` called n times,
~9 tok/s) with a **batched** path that processes all n prompt tokens together
(target 400+ tok/s on Llama-3.2-1B, per the 2-core SFM reference).

Hard gate: **every stage must match the existing per-token `forward()` bit-for-bit
at greedy** and pass `lcpp_ref_new.exe` greedy parity + full test suite. No stage
ships unless the per-token path and the batch path produce identical logits.

---

## Why this is a new path, not a kernel swap

`forward()` → `run_layer()` is a *sequential* chain:
`rmsnorm → gemv(q/k/v) → rope(pos) → kv.store → attention(pos) → gemv(wo) →
moe(routing per token)`. Batching only the GEMV but looping attention/MoE per token
keeps the n× cost. The whole layer must become batch-aware.

---

## Data layout (the core change)

Today all scratch is single-token: `x_[n_embd]`, `q_[q_dim]`, etc. The batch path
needs a **token-major** panel for the whole prompt:

| buffer | today | batch |
|---|---|---|
| `x_`  | `[n_embd]`        | `[nt, n_embd]` |
| `xb_` | `[n_embd]`        | `[nt, n_embd]` (normed) |
| `q_`  | `[q_dim]`         | `[nt, q_dim]` |
| `k_/v_` | `[kv_dim]`      | `[nt, kv_dim]` |
| `attn_` | `[q_dim]`       | `[nt, q_dim]` |
| `proj_`| `[n_embd]`        | `[nt, n_embd]` |
| `gu_/uu_/act_` | `[n_max_ff]` | `[nt, n_max_ff]` |
| `moe_out_` | `[n_embd]`     | `[nt, n_embd]` |
| `router_` | `[n_expert]`    | `[nt, n_expert]` |

`nt` = prompt length, capped by a new `prefill_batch_max` (default 256; larger
prompts chunk). Allocate lazily in `prefill()` from `arena_` (freed in `unload()`),
sized `nt_max * max_dim`. `scores_/kbuf_/vbuf_` already sized `n_ctx*nt_head` and
`nt_head*hd` — reused per (token,head) inside batched attention.

---

## The 5 stages

### Stage A — Batched QKV / wo / FFN GEMM  (the 9→400 lever)
New kernel `box::matmul_q8_0_batch(w, X[nt,cols], Y[nt,rows], rows, cols, nt)`
(already drafted): each weight row loaded once, applied to all nt tokens; each
token's activation quantized to int8 once. Loop order **row→block→token** keeps the
weight block in L1 across the batch.
- Add `matmul_q4_0_batch`, `matmul_f16_batch`, `matmul_f32_batch` as needed by the
  target models (Llama-3.2-1B is Q8_0 → only q8_0 batch needed first).
- Engine gets `gemm(t, w, X, Y, rows, cols, nt)` that dispatches to the batch kernel
  (threaded over row-chunks like `gemv()`), falling back to per-token `gemv` for
  types without a batch kernel.
- **Gate A2**: new test `test_batch.cpp` — batch vs per-token scalar, tol 2e-3.

### Stage B — Batched attention
`attention_batch(kv_slot, pos0, nt, sinks)`: for each token t (pos = pos0+t) and
each head h, reuse `attn_task` math but write to `attn_[t,q_dim]`. Parallelise over
(nt*n_head) tasks. KV is written for all nt tokens first (`kv_.store` per token),
then attention reads `pos0..pos0+nt-1`. Causal mask is implicit (token t attends
only to ≤ pos0+t). Per-token rope uses `pos0+t`.
- **Gate B2**: batch attention output == per-token, exact (same `dot_f32`/softmax).

### Stage C — Batched MoE / dense FFN
- Dense: `gemm` gate/up/down over `[nt,n_embd]` → swiglu per token → `gemm` down.
- MoE: routing is **per token** (router GEMM batched, then top-k per token row).
  Group tokens by selected expert; for each expert do one `gemm` over its token
  subset (weight loaded once for the group). Accumulate weighted down into
  `moe_out_[t]`. Same acquire/pin/unpin + sidecar prefetch as today, but the hot
  expert serves many tokens → the real prefill win on MoE.
- **Gate C2**: MoE batch == per-token, exact routing + logits.

### Stage D — `forward_batch(ids, nt, pos0)` + wire into `prefill()`
New `forward_batch()` mirrors `forward()` structure (same layer loop incl.
looped-span `kv_slot` logic) but token-major. `prefill()` calls it once per chunk
instead of `forward()` per token. `want_logits_` only on the last chunk's last row.
- **Gate D2**: `test_loop` + full suite; greedy parity on Llama/Qwen/gpt-oss/gemma4.

### Stage E — K-quant + non-Q8 batch (Spark / Qwen3-8B lever)
After Q8_0 batch is proven, add `matmul_q4_K_batch` / `q6_K` (dequant-to-f32 panel
once per token, then FMA GEMM) — the 0.5→8 tok/s fix. Separate change, separate gate.

---

## Order of work (each step gated before the next)

1. `matmul_q8_0_batch` kernel + `test_batch` parity/speed.  ← isolated, no engine risk
2. Engine `gemm()` dispatch + batch scratch alloc (unused until stage D).
3. `attention_batch` + unit parity vs `attn_task`.
4. `moe_batch` / dense batch + parity.
5. `forward_batch` + `prefill()` wiring; full suite + `lcpp_ref_new.exe` greedy.
6. (later) K-quant batch kernels.

## Risk controls
- Batch path is **additive**: `forward()` (decode) untouched. If any batch stage
  fails parity, `prefill()` falls back to the per-token loop (env `MOKSHA_NO_BATCH`).
- Every stage has a scalar-oracle + per-token equivalence test before wiring.
- No gate weakened. Measured regressions are recorded, not hidden (cf. Q8_0 madd).

## Open choices for you
- `prefill_batch_max` default 256 (chunk larger prompts). OK?
- First target model to validate end-to-end: **Llama-3.2-1B Q8_0** (your master
  target) — then gpt-oss MoE, then K-quants (Spark/Qwen3-8B).

---

## Layer-major prefill: one expert pass per layer for the whole prompt

### The gap, in code

- `forward_batch()` declines every routed layer: `if (cfg_.n_expert && !L.has_dense_ffn) return false;`
  (`engine.cpp:5186`). A MoE prompt therefore falls back to `forward()`, one token at a time.
- `moe_batch()` (`engine.cpp:2629`) is the expert-major step, but it takes `nt` tokens at a time and
  declines unless the experts are Q4_K gate/up and Q4_K or Q6_K down. The V4 file is IQ2XXS, so it
  declines there.
- `prefill()` cuts the prompt into `prefill_batch_max_` (256) token chunks (`engine.cpp:5331`).

So today an expert is read once per (layer, chunk) at best. A 64K prompt is 256 chunks, which is
the 11.7 TB figure in the report against 47 GB for a layer-major pass.

### The move

Invert the two loops for the expert step only. For each layer L:

1. Run attention for every chunk of the prompt, in position order, and keep each token's
   `ffn_norm` input. Chunk c needs the keys of positions before it, and those were written at
   this same layer by chunks before c, so the order is fine.
2. Run one expert pass over all `n` tokens of the layer.
3. Add the routed sum back to the residual.

Attention repeats per chunk as it does now. Only the expert step becomes layer-wide.

### Two ways to run the expert pass

**A. Whole-prompt staging, no new kernel.** Route all `n` tokens, take the union of their picks,
pin it, then run the existing per-token `moe()` for all of them. This is `stage_chunk_experts()`
(`engine.cpp:2556`) with `nt = n` instead of a chunk. It only works when the union fits the slot
ring with room to spare; for V4 (256 experts, top 6) a long prompt uses nearly every expert, so
this needs a ring of several hundred slots. Cheap to try, and it is the first measurement.

**B. Expert-major over the prompt, any expert type.** New `moe_layer_major(layer, n)`:
route every token once, invert the routing to a token list per expert, then for each expert
acquire it once and run `gemv` gate/up, `swiglu`, `gemv` down for each token on its list, and
accumulate `w * down` into that token's contribution row. Accumulate in the same order `moe()`
uses (expert ids ascending, `LogicalCache::order_ascending`), and add the row to the residual once
at the end. This reuses `moe()`'s arithmetic exactly and does not care about the expert type,
which is what makes it work on IQ2 files where `moe_batch()` declines.

B is the one that moves the number. A is the cheap check that the theory holds on this box.

### Memory it costs

The expert pass needs the layer's inputs and one contribution row per token, both in f32, plus
the residual rows. That is three buffers of `n x n_embd`:

| prompt | @ n_embd 4096 | @ n_embd 5120 |
|---|---|---|
| 4K | 192 MiB | 240 MiB |
| 8K | 384 MiB | 480 MiB |
| 16K | 768 MiB | 960 MiB |
| 64K | 3.0 GiB | 3.75 GiB |

Per token that is 48 KiB at 4096 and 60 KiB at 5120. Routing tables add `n x k x 8` bytes, which
is 3 MB at 64K and does not matter. KV cache and every other buffer stay as they are.

The contribution row cannot be skipped by adding straight into the residual: `moe()` sums each
token's experts into a temporary and adds once, so adding per expert would change the rounding
and break bit-exactness.

Cap: `n_max = budget / (3 * n_embd * 4)`. With a 512 MiB default that is 10.9K tokens at 4096.
Above the cap, fall back to chunked prefill for that prompt.

### The gate

1. **Exact logits.** Same prompt, layered on and off, raw logits identical (not just the same
   greedy token). Reuse `moksha_logits` and the `test_logits_moe8_*` harness. This is the hard
   gate; anything that moves a digit kills the change.
2. **Traffic.** `StoreStats.bytes_read` per prompt token must fall by roughly the number of
   chunks. Report the ratio, not just "faster". At 4K that is up to 16x, at 64K up to 256x; the
   real figure is lower because the ring already keeps hot experts (mark **inferred** until run).
3. **TTFT.** `moksha_bench` at 4K and 8K, before and after. Accept only if 1 holds and TTFT does
   not rise.
4. **Decode unchanged.** Same tokens and same decode rate after the prompt; the decode path is
   not touched, and `moe_batch()`'s own gate stays as it is.

### Order of work

1. ~~Lift `forward_batch()`'s layer body into `run_layer_chunk(l, kv_slot, rows, nt)` that reads and
   writes a passed activation base.~~ **Done, 2026-12-10.** `run_layer_chunk()` and
   `forward_batch_dense_ffn(..., f32* rows)` take the activation base; `forward_batch()` passes
   `x_` and keeps its old loop order. Gate passed: Qwen3-8B Q4_K_M (64-token prompt) and
   qwen35 4B Q8_0 (300 tokens, two chunks) give the same `fingerprint`, `fp_pre`, `fpnum` and
   emitted tokens as the build before the change, and all 25 tests pass.
2. ~~`moe_layer_major(layer, n)` with a parity test against per-token `moe()` on a small MoE
   file, the way `test_moe_batch` already checks `moe_batch()`.~~ **Done, 2026-12-10.**
   `moe_layer_major()` routes every token once, inverts the picks into a token list per expert,
   acquires each expert once and runs the per-token `gemv`/`swiglu` chain over its list; the
   shared expert (`qwen35moe`) is built per token after the routed sum, as `moe()` does. It
   reads the ffn inputs from the rows the caller passes (`bxb_`, one chunk, when the self-check
   calls it) and adds the routed sum into the given rows. It declines what it cannot reproduce: dense layer, hadamard rotation, gating 3,
   per-expert bias, bake, dump path, looped span, and a prompt with no supplied rows that is
   longer than one chunk (the self-check hook's case). The pass itself takes the whole prompt:
   `prefill_layered()` stages the inputs and calls it once per layer.
   `test_moe_layer_major` compares one routed layer over 14 tokens with attention from the
   real weights and needs every activation bit-identical; it passes on MiniCPM-V-4.7-35B-A3B
   Q4_K_M (shared expert) and Qwen3-30B-A3B Q2_K, and `ctest` passes.
3. ~~`prefill_layered(ids, n)`: chunk loop per layer, budget check, env switch
   `MOKSHA_PREFILL_LAYER=1`, default off until gates 1 to 3 pass.~~ **Done, 2026-12-10; on by
default after gate 3.**
   `prefill_layered()` stages the whole prompt's residual rows in `lay_rows_` and that layer's
   ffn inputs in `lay_in_`: three f32 row buffers, counting the routed contribution. The cap is
   what is left of the RAM budget after the dense mapping, the KV ring and the expert ring
   (`min(512 MiB, budget - dense - kv - arena)`), so a pinned ring cannot leave the staging with no
   room; above it the path declines and the reason is printed. It then runs the layer loop outside
   and the chunk loop inside. Each chunk calls `run_layer_chunk()`, which writes its ffn inputs
   into that chunk's slice of `lay_in_` and stops at a routed layer. When every chunk of the layer
   has run, one `moe_layer_major(l, n, rows, inputs)` pass covers the whole prompt, so an expert is
   read once per layer and not once per chunk. A last chunk of one token is fine now, because the
   pass needs two tokens in total, not per chunk; the per-chunk rule that avoided such a tail is
   gone. It declines dense models, qwen35,
   MLA, gemma4, nemotron_h, inkling, qwen4exp, a looped span, hadamard, a bake, the dump path,
   softmax-weight gating and per-expert bias; `moe_layer_major()` declines anything else, and
   `prefill()` then takes the chunked path with the reason printed.

   One thing the gate found: `gemm()`'s batch kernels are not bit-identical to `gemv()` on every
   type and shape. On Qwen3-4B-MoE8 (Q4_K attention weights, `n_embd` 2560) a 34-token chunk moved
   the prefill logits. So the layered path walks that flag down as a parameter: `prefill_layered()`
   calls `run_layer_chunk(..., exact=true)`, which passes it to `gemm()`, and `gemm()` then uses the
   per-token GEMV: slower, but the arithmetic is the per-token path's. The batch kernels stay in use
   for `forward_batch()`, whose calls leave the flag at its default `false`, so no engine-wide state
   has to be set or reset.

   Gate 1 passed. Qwen3-4B-MoE8-exact-f16, 8 threads, `--paged --copy`, two decode steps, switch
   off then on: 34 tokens and 300 tokens (two chunks) give the same `fingerprint`, `fp_pre`,
   `fpnum`, `fpnum_pre`, `fpout` and emitted tokens. Prefill time fell from 51.2 s to 16.3 s at
   300 tokens, and from 6.3 s to 2.4 s at 34. `ctest` 27/27. Since then `test_prefill_layer` keeps
   this gate in `ctest`: two engines, one prefill each, switch off and on, every logit compared bit
   for bit; it skips when the model is missing or declines the path. It now also runs the layered
   side at `MOKSHA_PREFILL_BATCH=13`, so 40 tokens become 13 + 13 + 13 + 1 and four chunks of
   per-chunk attention are covered, and repeats the default path after `reset()`.

   That case is a real gate, not just a wider prompt: dropping the per-chunk offset when the ffn
   inputs are staged (`lay_in_.data()` for every chunk instead of `+ done * n_embd`) fails it at
   logit 0 (`2.63210297` against `2.5452137`), while the single-chunk cases still pass. So the
   many-chunk path is what catches a wrong staging offset.

**Gate 2, measured 2026-12-10: what the layered pass saves.**
`Qwen3-30B-A3B-abliterated-erotic.i1-Q2_K.gguf` (11.2 GiB, 48 layers, 128 experts, top 8, 1.93 MiB
per slot), 8 threads, `--no-cache` so every byte is a device read, 300-token prompt (two chunks),
`--steps 0` so the numbers are prefill only. Switch off = per-token prefill, on = `prefill_layered()`.
Every run returned the same `fingerprint` `dcb8c98f79f449f4` and `fp_pre` `dcb8c98f79f449f4`.

| ring | path | expert reads | bytes read | reads / prompt token | MiB / prompt token | prefill |
|---|---|---|---|---|---|---|
| 512 (0.97 GiB) | per token | 55,660 | 91,254.6 MiB | 185.5 | 304.2 | 157.4 s |
| 512 | layered | 3,560 | 5,794.0 MiB | 11.9 | 19.3 | 35.4 s |
| 2048 (3.87 GiB) | per token | 4,981 | 9,319.0 MiB | 16.6 | 31.1 | 42.6 s |
| 2048 | layered | 2,719 | 4,424.1 MiB | 9.1 | 14.7 | 32.7 s |
| 6144 (whole model) | per token | 2,211 | 4,824.8 MiB | 7.4 | 16.1 | 34.7 s |
| 6144 | layered | 2,719 | 4,424.1 MiB | 9.1 | 14.7 | 33.0 s |

The saving depends on the ring, not on the prompt. At 512 slots the ring holds less than one
chunk's working set, so the per-token path re-reads an expert for almost every token that picks it:
15.6x the reads and 15.7x the bytes of the layered pass, for 4.4x the prefill time. At 2048 slots
the ring already covers most of a chunk and the gap narrows to 1.8x the reads and 2.1x the bytes.
At a whole-model ring both paths read roughly the same (the per-token path reads slightly less
because prefetch counts as a load), and the times match. So the layered pass buys nothing when the
ring already holds the model, which is what the default budget picks on this box; it buys a lot when
the budget is pinned low, which is the case the ring measurement in `AUDIT_AND_ROADMAP.md` calls
out. Why a small ring misses so much is the routing spread: measured in `ARCHITECTURE_PLAN.md`
§2.1, the hottest 512 pairs hold 44% of the picks on this file.

**What it costs in memory.** `lay_rows_` is `n * n_embd * 4` bytes: 2.4 MiB for this 300-token
prompt, 32 MiB at 4K, 128 MiB at 16K, and capped at 512 MiB (the path declines above it). It is
held only for the pass: the vector is swapped out, capacity included, when `prefill_layered()`
returns, so decode does not carry it. The
contribution row is now the whole prompt as well (`lm_contrib_` is `n x n_embd`), so the pass
holds three row buffers at peak, not one. Against a 0.97 GiB ring that saves 83.5 GiB of reads
and 122 s of prefill, the staging is small; against a ring that already holds the model it is pure
cost. Note the timing win above is with `exact` on, so it comes from the reads, not from
batched GEMM.

**Gate 3, measured 2026-12-10: TTFT at 4K and 8K.**
30B Q2_K again, 8 threads, `--paged --copy`, `--steps 0` so the number is prefill only, default
ring (6144 slots, 11.60 GiB) and a small ring pinned at 512 slots (0.97 GiB). Every pair below
returned the same `fingerprint`, `fp_pre`, `fpnum`, `fpnum_pre` and `fpout`, so the switch moved
the time and nothing else.

| prompt | ring | per token (off) | layered (on) | speedup | fingerprint (both) |
|---|---|---|---|---|---|
| 4096 | 6144 | 645.434 s | 528.866 s | 1.22x | `770a9e9c56de6218` |
| 4096 | 512 | 811.288 s | 564.056 s | 1.44x | `770a9e9c56de6218` |
| 8192 | 6144 | 1979.777 s | 1472.127 s | 1.34x | `5402aaca590c2ac3` |
| 8192 | 512 | 2102.887 s | 1391.761 s | 1.51x | `5402aaca590c2ac3` |

That table is the per-chunk pass. The whole-prompt pass below it reads less at both lengths and is
now the default. The 4K and 8K fingerprints differ because they are different prompt lengths, not
because of the switch. Expert reads at 8K on the 512 ring: off 1,173,863 loads / 1,912,722 MiB, on 21,544 loads /
35,093 MiB.

**Decision: the layered path is now the default.** It is faster in all four cases, never slower,
and exact in all of them; the small ring gains most, which is the case this work exists for.
`MOKSHA_PREFILL_LAYER=0` keeps the chunked path, and a model or prompt the path cannot reproduce
falls back to it by itself with the reason printed. The cost is the staged rows: three buffers
of `n x n_embd`, about 96 MiB at 4K and 384 MiB at 16K on this model, held only during the pass.

**Whole-prompt expert pass, 2026-12-11: the read is now per layer, not per chunk.**
The pass used to run once per chunk, because `bxb_` holds one chunk of rows and
`moe_layer_major()` took its inputs from there. `run_layer_chunk()` now writes each
chunk's ffn inputs into a whole-prompt buffer (`lay_in_`), and the layer's chunks all
run before one expert pass over every token. Two checks:

1. Chunk width must no longer change the reads. Qwen3-4B-MoE8 (36 layers, 8 experts,
   all selected), 16-slot ring, `--paged --copy`, 8 threads, 600 tokens, `--steps 0`:

   | chunk width | expert loads | expert bytes | prefill |
   | --- | --- | --- | --- |
   | 256 | 288 | 5 130.0 MiB | 33.7 s |
   | 64 | 288 | 5 130.0 MiB | 32.2 s |

   288 = 36 x 8, one read per (layer, expert) for the whole prompt. Before the change
   the same pair read 832 and 2 736 loads (14 820.0 and 48 735.0 MiB), i.e. once per
   (layer, chunk), at 49.1 s and 59.4 s. The logits fingerprint is
   `4d4289cd200a22cd` in all four runs.
2. The Gate 3 case, 30B Q2_K, 8 threads, `--paged --copy --slots 512`, `--steps 0`,
   prefill only:

   | prompt | per token (off) | layered (on) | speedup | fingerprint (both) |
   | --- | --- | --- | --- | --- |
   | 4096 | 657.907 s, 599 704 loads / 977 470.8 MiB | 370.836 s, 2 858 loads / 4 655.4 MiB | 1.77x | `770a9e9c56de6218` |
   | 8192 | 2 056.899 s, 1 173 863 loads / 1 912 722.0 MiB | 1 459.852 s, 2 894 loads / 4 714.1 MiB | 1.41x | `5402aaca590c2ac3` |

   At most one read per (layer, expert) is now arithmetic, not a target: 2 858 and
   2 894 loads against 48 x 128 = 6 144 pairs. The per-chunk pass read 21 544 at
   8K, so the reads fell 7.4x there, yet the prefill time only went 1 391.8 s to
   1 459.9 s: at 8K the reads were no longer what the pass waits on, and the box
   read about 4% slower today on the same off path (1 979.8 s to 2 056.9 s). Read
   the ratios, not the seconds. The 6144-slot rows of the Gate 3 table were not
   re-run.

The staged rows cost more, and the cap moved to match: three buffers of `n x n_embd`
(32 MiB each at 4K on this model) instead of one, capped by what the load left of the
RAM budget rather than by `budget/4`. A prompt that would overrun declines with
`prompt staging over the RAM budget left after the rings` and the chunked path runs.

One regression this fixed: the layered pass used to skip the bookkeeping that `moe()`
and `moe_batch()` do after their expert step, so on the default path `--expert-count`
wrote an empty file, `--warm` settled 0 experts, and `last_routes()` stayed 0.
`moe_layer_major()` now records the logical cache, the route tables, the warm map and
the expert counts. Measured on Qwen3-4B-MoE8, 40 tokens: 289 count lines on both
paths: `[warm] experts=288` on both; identical `fingerprint`.

**Grouping does not replace the layered pass.** The grouped step (`moe_batch()`,
`MOKSHA_PREFILL_EXPERT_GROUP`) only takes Q4_K gate/up with Q4_K or Q6_K down, and it is the
fallback path: the default prefill is the layered one.

- **30B Q2_K**: the grouped step declines on the expert type, so group 4 and group 32 give
  the same run, the per-token loop. The group setting moves nothing on this file.
- **Ornith**: a group of 64 cut device reads by only 1.9%. The reads this file waits on are
  not the ones grouping can merge, so a bigger group does not close the gap.

**Gate 4, measured 2026-12-10: one Q4_K file, all three columns.**
`Qwen3-30B-A3B-Q4_K_M.gguf` (18.6 GB, 48 layers, 128 experts, top 8, gate/up Q4_K 2048x768,
down Q6_K). It is the file the earlier attempts did not have: its experts are the type the
grouped step accepts, and its arch (`qwen3moe`) is eligible for the layered pass. The local
copy is the whole file (18,556,685,824 bytes, the same length the host reports), so it loads.
8 threads, `--paged --copy --no-cache` so every byte is a device read, `--steps 0` so the
numbers are prefill only, 300-token prompt, ring pinned at 512 slots.

| run | expert reads | MiB read | reads / token | MiB / token | prefill | fingerprint |
|---|---|---|---|---|---|---|
| group 4 | 57,653 | 157,882.8 | 192.2 | 526.3 | 119.8 s | `0f691a3508e257b7` |
| group 64 | 57,653 | 157,882.8 | 192.2 | 526.3 | 113.4 s | `0f691a3508e257b7` |
| layered | 2,694 | 7,339.1 | 9.0 | 24.5 | 22.7 s | `0f691a3508e257b7` |

All three runs returned the same `fingerprint` and `fp_pre` `0f691a3508e257b7`, the same
`fpnum` and `fpnum_pre` `8aaae0f0566a4dc5`, and the same `fpout` `14650fb0739d0383`. So the
path moved the time and the bytes, not the logits.

**Why group 4 and group 64 are the same row.** They are the same code path on this file. The
chunked prefill reaches `moe_batch()` only through `forward_qwen35_batch()`, and this is a
standard decoder, so the group value changes nothing: both runs read the same 57,653 experts
and the same bytes. The 6 s between them is run-to-run noise, not a grouping effect. Against
group 4, the layered pass reads 21.4x fewer experts, 21.5x fewer bytes, and finishes 5.3x
sooner.

**Why the group columns stay on the per-token loop.** The grouped step does accept this file.
Wired into the chunk path as a local change, it cut reads from 25,259 to 2,542 and prefill from
15.7 s to 5.0 s at 100 tokens and 512 slots. But `moe_batch()` is not bit-exact against `moe()`
on this file, so the change is not committed: `test_moe_batch` fails at logit 0, 6.53825998
from the grouped step against 6.56308746 from the per-token loop, with `MOKSHA_PREFILL_LAYER=0`.
On this file layer 0 routes the same 8 experts with the same weights in both paths, and the two
layer-0 routed sums agree, so the first difference is further down. Until that is fixed the
group setting is not a column that can be trusted on this model, and the table above shows the
code as it stands.

Checked again after the flip, on models that decline the path: `Opus4.7-GODs.Ghost.Codex.Distill.4B-Q8_0`
(qwen35, dense) prints `declined: dense model`, and MiniCPM-V-4.7-35B-A3B (qwen35moe) prints
`declined: qwen35 has its own recurrent batch path`. A 300-token prefill in each case gives the
same `fingerprint`, `fp_pre`, `fpnum`, `fpnum_pre` and emitted tokens as `MOKSHA_PREFILL_LAYER=0`.

### What it does not fix

Attention cost, KV size, decode, and the bytes per expert. It only removes the repeat reads of
the same expert inside one prompt.
