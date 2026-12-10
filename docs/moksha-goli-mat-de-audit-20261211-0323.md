# Goli-mat-de audit — Q1_0 ternary path — 2026-12-11 03:23

Scope: the Q1_0 change made this session, plus the load path for the Bonsai
family and the engram story. Evidence only; no claim below is from inspection
alone where a run was possible.

Build under test: `build-cmake`, Release, MSVC toolchain via CMake, AVX2+FMA3
selected at runtime. Machine: 32 logical cores, 95.9 GiB RAM. Model:
`G:/More-models/Bonsai-27B-Q1_0.gguf` (3.62 GiB of Q1_0 weights, 64 layers,
5120 embd, 17408 ffn, qwen35 hybrid).

## Findings

| id | sev | file / symbol | finding |
|---|---|---|---|
| G1 | P1 | `src/kernels/x86_avx2.cpp: gemv_q1_0` | The inner loop rebuilt the eight weights of one sign byte with eight scalar shifts, eight stores, an i8 load and two converts. That cost about six times the FMA it fed. Fixed: byte-indexed sign-mask LUT, one XOR per eight weights. |
| G2 | P1 | `src/kernels/x86_avx2.cpp: gemv_q1_0` | One row was a chain of dependent FMAs, so the FMA ports idled. Fixed: four rows per pass, shared x load, four chains. Each row keeps its block-then-byte order, so output is bit-identical. |
| G3 | P1 | `src/kernels/x86_avx2.cpp: gemm_q1_0` (new), `Engine::gemm`, `gemm_task` | Q1_0 had no batched GEMM, so prefill re-read every weight once per token. Added a four-token tile. **But the prefill run below shows `batch gemm=0.000s`, so this kernel is not reached on the qwen35 dense path.** Open. |
| G4 | P1 | `src/core/types.h` | `PQ2_0` (ggml type 142, group 128, 34 B/block) is not known to the build. `moksha_cli --inspect` on `Ternary-Bonsai-2-27B-PQ2_0.gguf` reports "402 use quantisation this build cannot execute (first: output.weight)". Open. |
| G5 | P2 | `src/core/types.h` | `Q2_0` is type 42 at group 64 (18 B), which matches prism-v7 and upstream. The legacy group-128 files (34 B under the same id) will be decoded as garbage, not refused. Needs a size check at load. Open. |
| G6 | P2 | `docs/deepseek4_support_plan.md` §9 | Engram exists only as a plan. No tensor, no hash table, no `--v41-no-engram` flag in code. `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` cannot run. Open. |
| G7 | P3 | `kernels/ref_scalar.cpp` | `scalar_gemv(Q1_0)` dequantises a row to f32 then dots. It is the oracle only; the hot path reads packed blocks. Kept, because the reference must stay simple. |

Quantisation policy: the hot path never converts weights to f32. `gemv_q1_0`
and `gemm_q1_0` read the packed `block_q1_0` records. Only the scalar oracle
dequantises, one row at a time, for tests. No model was re-quantised or baked.

## Evidence

| command | result |
|---|---|
| `moksha_bench --ctx 64 --ctx-tokens 32 --steps 4 --threads 8` before | prefill 0.96 tok/s, decode 0.91 tok/s (1100 ms/token), fp `20ee4b6ee6d1951f` |
| same, after LUT + 4-row GEMV + GEMM | prefill 4.65 tok/s, decode 3.86 tok/s (258.8 ms/token), fp `20ee4b6ee6d1951f` |
| fingerprints and tokens, before vs after | identical: fp, fp_pre, fpnum, fpnum_pre, fpout, and tokens `13477 37550 33075 888` |
| `moksha_bench --ctx 320 --ctx-tokens 256 --steps 0 --threads 16` + `MOKSHA_PROFILE=1` | prefill 256 tokens in 68.660 s (3.73 tok/s); `batch gemm=0.000s`; `decode gemm=8.987s` |
| `ctest -C Release` after the LUT + GEMM change | 27/27 passed, 202.31 s |
| `ctest` after the 4-row change | **not run**; the binary was killed on request. Verified instead by the identical fingerprint above |
| `moksha_cli --inspect` on `Ternary-Bonsai-2-27B-PQ2_0.gguf` | `402 use quantisation this build cannot execute` |
| `moksha_cli --inspect` on `Ternary-Bonsai-27B-dspark-Q4_1.gguf` | `unsupported by this build (needs the DSpark block layout)` |
| `moksha_cli --inspect` on `Bonsai-27B-Q1_0.gguf` | `supported`; generation returns coherent text |

## Wiring check

- `gemv_q1_0` is registered for Q1_0 only when AVX2 is present
  (`dispatch.cpp`), and the GEMM guard now keeps Q1_0 on the per-token loop
  when AVX2 is absent.
- `gemm_q1_0` is called from two places: `Engine::gemm` (small work, serial)
  and `gemm_task` (pooled rows). Both index `y[t * y_rows + row0 + r]`, the same
  layout the Q4_K batch kernel uses.
- The four-row GEMV assumes `rows >= 4` for the fast loop and falls back to the
  one-row loop for the tail, so odd row counts are covered.

## Open items, by risk

1. G3: why the prefill GEMM is not reached. This is the difference between
   ~4 tok/s and the class of speed a ternary model should show on this box.
2. G4: `PQ2_0` decode, so the 27B PQ2_0 file loads. Layout is known: id 142,
   group 128, `fp16 d + 32 B qs`, value `(q - 1) * d`, code order low bits first.
3. G5: refuse a type-42 file whose block gap says group 128, instead of
   decoding it.
4. G6: engram is a plan, not code.

## Regression test that should exist

`tests/` has no case that pins a Q1_0 GEMV against its scalar oracle. The
fingerprint comparison above is the only guard. A synthetic `test_q1_0` that
fills a block, runs both paths and compares bit for bit would have caught G1
and would protect the 4-row rewrite.
