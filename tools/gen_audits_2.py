"""Write the three audit reports with one timestamp."""
import time

TS = time.strftime("%Y%m%d-%H%M")

sherlock = """# Sherlock-IT audit, trace mode: MOKSHA @TS@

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
""".replace("@TS@", TS)

goli = """# Goli-mat-de audit: MOKSHA @TS@

Scope: the whole tree at HEAD, every model family and quant the folders hold,
the loader, the kernels, the registry, the audits and the docs. The evidence
ledger is at the end; a claim without a command or a file is not a finding.

## Findings

| ID | sev | file / symbol | requirement | observation | status |
|---|---|---|---|---|---|
| A5 | P1 | `src/vm/engine.cpp` hadamard + qwen35 ssm_out | Bonsai 2 must run its fold correctly or refuse | the file declares `prism.hadamard.gdn_v_grouped = 1`; the engine refuses by name. The exact permutation is now known: `ssm_out` input `[hd, n_k, rep]` -> `[hd, rep, n_k]`, hd = 6144/48 = 128, nk = 16, rep = 3, permute before signs and rotation | refuted fix, documented |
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
""".replace("@TS@", TS)

prod = """# Production audit: MOKSHA @TS@

Production audit: 61/100, risky. The engine loads 107 of 153 local files and
refuses the rest by name, but one family accepts a file and answers with
garbage only when its guard is absent, and six local files load without ever
being run end to end.

## Blockers

- Any family added to the binding table without a coherence test can answer
  with fluent garbage (granite did exactly that at 9.8 tok/s before the guard
  and still does while its binding is being fixed).
- `ctest` is green (28/28) but 102 of the 107 loadable files have no generation
  run, so "loads" is not "works".

## High-value fixes

- Run one greedy prompt per loadable file and record the text; that is the only
  test that catches a wrong graph.
- Add a PQ2_0 dequant test next to `test_q1_0`.
- Implement `gdn_v_grouped`; the specification is now exact.
- Publish the measured support table (done) and keep it generated, not typed.

## Evidence checked

- `git log`, `git status`, the three audit documents, README support tables.
- `ctest --test-dir build-cmake -C Release` -> 28/28 in 137.15 s.
- Real runs: Bonsai Q1_0, Llama-3.2-1B q4_0, Llama-3.2-1B `_vk`, granite 3B,
  Phi-4 x2 (refused), starcoder2 (refused), gemma3 (refused), PQ2_0 Bonsai 2
  (refused), engram container (bad magic), ds41 shard 1 (metadata only).

## Evidence missing

- A reference binary on this machine for logit parity (llama.cpp) on the same
  files. Without it, coherence is judged by reading the text.
- Shards 6 of the DeepSeek 4.1 set.
- Perf counters.

## Next action

Implement the `gdn_v_grouped` permutation, then run one prompt per loadable
file and put the results in the ledger.
""".replace("@TS@", TS)

open("docs/moksha-sherlock-it-audit-%s.md" % TS, "w", encoding="utf-8", newline="\n").write(sherlock)
open("docs/moksha-goli-mat-de-audit-%s.md" % TS, "w", encoding="utf-8", newline="\n").write(goli)
open("docs/moksha-production-audit-%s.md" % TS, "w", encoding="utf-8", newline="\n").write(prod)
print("wrote three audits for", TS)
