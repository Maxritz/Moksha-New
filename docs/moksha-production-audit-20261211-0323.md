# Production audit — MOKSHA inference engine — 2026-12-11 03:23

Production audit: 58/100, risky, with two format gaps (PQ2_0, legacy Q2_0) and
one performance gap (prefill not batched) as the blockers for calling this
usable on the Bonsai family.

This is a local inference engine, not a web app. There is no auth, payment,
database or tenant boundary to review. The launch surface is: does a supported
model file load, does it produce the same tokens as the reference, and is it
fast enough to use.

## Blockers

1. **PQ2_0 does not load.** `moksha_cli --inspect` on
   `Ternary-Bonsai-2-27B-PQ2_0.gguf` prints "402 use quantisation this build
   cannot execute". Type 142 is unknown to `types.h`. The PrismML default
   download for CPU is exactly this file, so the default Bonsai file fails.
2. **Prefill is not batched on the qwen35 dense path.** A 256-token prefill
   costs 68.66 s (3.73 tok/s) and `MOKSHA_PROFILE=1` reports `batch gemm=0.000s`.
   The per-token cost equals decode. The new four-token Q1_0 GEMM exists but is
   never reached.
3. **No regression test for Q1_0.** The kernel change this session was verified
   by fingerprint equality on one model, not by a unit test. A future change can
   break the unpack silently.

## High-value fixes

- Add `PQ2_0` (id 142, group 128, 34 B: `fp16 d` + 32 B of 2-bit codes, value
  `(q - 1) * d`, low bits first) to types, dequant, scalar oracle, AVX2 GEMV and
  the batched GEMM, then load the 27B PQ2_0 file end to end.
- Refuse a type-42 file whose measured block gap is 34 B with the message the
  fork uses, instead of decoding it as group-64 garbage.
- Find and fix the guard that sends prefill to the per-token loop.
- Add `test_q1_0` (fill blocks, compare GEMV against the scalar oracle bit for
  bit) and a prefill fingerprint test on a Q1_0 model.
- Engram is documentation only. Either remove the claim that V4.1 runs, or keep
  the file out of the supported list.

## Score rationale

| band | cap | why |
|---|---|---|
| blocked 0-49 | no | no data loss, no security issue; the engine builds and runs three model families |
| risky 50-69 | **58** | the strongest local ternary file does not load; prefill is at per-token speed; tests are green but do not cover the changed kernel |
| launchable 70-84 | capped at 84 | launch-critical path (fast prefill) not demonstrated |
| strong 85-100 | no | above gaps |

## Evidence checked

- `git log --oneline -5`, `git status --short` (working tree held the Q1_0
  change; nothing else).
- `ctest --test-dir build-cmake -C Release`: 27/27 passed after the LUT + GEMM
  change (202.31 s). The four-row rewrite was verified by fingerprint instead;
  a full `ctest` after it was not run (the run was stopped on request).
- `moksha_bench` before/after on `Bonsai-27B-Q1_0.gguf`: fingerprints
  `20ee4b6ee6d1951f` / `1f04092d5dd168b4` / `253aa6f6b6d3eacb` /
  `01dc1a43635e00b3` identical, tokens `13477 37550 33075 888` identical,
  prefill 0.96 to 4.65 tok/s, decode 0.91 to 3.86 tok/s.
- `MOKSHA_PROFILE=1` on a 256-token prefill: `batch gemm=0.000s`,
  `decode gemm=8.987s`.
- `moksha_cli --inspect` on the Q1_0, PQ2_0 and dspark files.
- `docs/deepseek4_support_plan.md` §9 for engram (plan only, no code).

## Evidence missing

- Reference-token comparison against llama.cpp for the same file and prompt
  (only our own before/after fingerprint is available here).
- A full `ctest` run on the final four-row kernel.
- Any run on a 4-core machine like the user's reference system, so the 20 tok/s
  comparison is external, not measured here.

## Next action

Add `PQ2_0` decode and load the 27B PQ2_0 file, then rerun the same bench so the
default PrismML download works. After that, trace the prefill guard that keeps
`batch gemm` at zero.
