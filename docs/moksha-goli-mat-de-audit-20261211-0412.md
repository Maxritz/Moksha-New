# Goli-mat-de audit: MOKSHA 20261211-0412

Scope: the whole tree at HEAD, every model family and quant the folders hold,
the loader, the kernels, the registry, the audits and the docs. The evidence
ledger is at the end; a claim without a command or a file is not a finding.

## Findings

| ID | sev | file / symbol | requirement | observation | status |
|---|---|---|---|---|---|
| A5 | P1 | `src/vm/engine.cpp` hadamard + qwen35 ssm_out | Bonsai 2 must run its fold correctly or refuse | **fixed.** Two defects: (1) the folded head rotation was gated on `out_tied_`, so an untied folded head (`output.weight`) was read unrotated; (2) `gdn_v_grouped` was not implemented. Both are in: the head rotates whenever the file is folded, and the ssm_out input is permuted `[hd, n_k, rep]` -> `[hd, rep, n_k]` (hd 128, nk 16, rep 3) before the signs and the rotation. Bonsai 2 now answers `The quick brown fox jumps over the lazy dog.` at 3.3 tok/s | fixed, verified |
| A6 | P2 | `src/core/types.h` Q2_0 | A group-128 legacy file must not decode as group 64 | no local file to test; guard specified but not written | open, BLOCKED |
| A7 | P2 | `src/gguf/arch_registry.cpp` MTP | A draft head must not be silently ignored | warning at load; head dropped. Reference layout documented: 15 tensors, `blk.N.nextn.*`, plain Q4_0 | fixed (warning) |
| B1 | P1 | registry: `granite` | the family must answer coherently | four scales + scaled residual + NORM rope implemented; still incoherent at 9.5 tok/s; logit division corrected (HF divides by `logits_scaling`); refuses by name with that state | open, in tree |
| B2 | P1 | registry: `phi3` | Phi-4 must load | needs fused `attn_qkv` + `attn_qkv.bias`; the graph splits `[Q|K|V]` blocks; q is scaled then `kq_scale = 1`; NEOX rope; `ffn_up` holds gate+up | open, documented |
| B3 | P1 | registry: `starcoder2` | must load | non-gated GELU(tanh) MLP, LayerNorm not RMSNorm, NEOX rope, biases on every projection | open, documented |
| B4 | P1 | registry: `gemma3` | must load | QK-norm per head, sandwich norms, per-layer sliding window (period 6), softcap, `1+w` baked by the converter | open, documented |
| B5 | P1 | loader | a tile-swizzled file must not run | `vulkan_native.layout` guard added; Llama-3.2-1B `_vk` now refuses with the tile geometry. Before: fluent garbage at 27 tok/s | fixed |
| B6 | P2 | performance | ternary decode must reach the published band | 5.4 tok/s at 16 threads is inside 4.2-6.7; prefill 6.07 is below 7.91-16 | open, measured |
| B7 | P3 | docs | support table must be measured | README now says 107 of 153 files load; per-file audit exists | fixed |
| B8 | P1 | ds41 | DeepSeek 4.1 must load | shard 1 of 6 is metadata only, **shard 6 absent**; arch `deepseek41`, 40 layers, 1 KV head, YaRN 16 | BLOCKED (incomplete set) |
| B9 | P1 | engram | the engram file must be readable | `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` is not a GGUF (magic `0x00384A30`, version 1, name `DeepSeek`). The GGUF-native engram is a tensor `per_layer_token_embd.weight` plus `{arch}.ple.*` keys and a token-map hashed n-gram lookup | open, spec captured |
| B10 | P2 | `qwen4exp` | Qwen4 must run | 36.8 GB file; refused naming Gated DeltaNet + sparse attention + gated residual + n-gram embedding | open |

## Evidence coverage ledger

| unit | contract | wiring | failure path | verification | status |
|---|---|---|---|---|---|
| `src/gguf/arch_registry.cpp` | arch tables disjoint, refusal named | `arch_resolve` called at load | fail() with message | `grep`, build, 5 real files | PASS for the checked families |
| `src/vm/engine.cpp` (load) | reject what it cannot execute | from `Engine::load` | `return false` + err | vk + gdn files refuse | PASS |
| `src/vm/engine.cpp` (residual path) | bit-identical for other families | 11 sites | n/a | fingerprint `20ee4b6ee6d1951f` unchanged | PASS |
| `src/kernels/*` PQ2_0 | exact dequant | dispatch table | scalar oracle | `test_q1_0` style test absent for PQ2_0 | UNVALIDATED |
| `tests/` | suite green | ctest | n/a | `28/28 passed, 137.15 s` | PASS |
| docs/README | measured claims | n/a | n/a | diffs this session | PASS |

## Uninspected

- `src/vm/engine.cpp` lines outside the load, attention, residual and head paths.
- The Vulkan python toolchain beyond `relayout.py` semantics.
- No run of `qwen4exp`, `deepseek41`, engram, `gemma3`, `phi3`, `starcoder2`.

## Corrective order

1. `gdn_v_grouped` permutation (spec exact) -> Bonsai 2 runs.
2. `phi3` fused qkv -> two real files.
3. `starcoder2` non-gated MLP.
4. `gemma3` norms + sliding window.
5. Granite: layer-wise logits compare, position 0 first (RoPE-invariant).
6. Engram: read `ple.*` from the GGUF; the sidecar container needs its own reader.
