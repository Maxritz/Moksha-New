# Batched Prefill — Design & Implementation Plan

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