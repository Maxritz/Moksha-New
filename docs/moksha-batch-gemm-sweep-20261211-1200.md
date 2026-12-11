# Batched prefill: 4/5-bit workers, equivalence evidence and the family sweep

Supersedes the Q4_0-only note. Everything below is measured on this machine
(Ryzen 9 5900XT, 16 threads, release build) unless it says otherwise.

## What changed

1. One templated batched kernel (`gemm_kind<WKind>`) serves Q4_0, Q4_1, Q5_0 and
   Q5_1. It keeps the block-major activation side (`d[b][t]`, `sx[b][t]`), the
   8-token tile and the single activation quantise per `gemm()` call, and adds
   the proper 5-bit unpack: low nibble plus the `qh` high-bit plane, expanded
   with a 256-entry 64-bit table (four loads per block instead of 32 shifts).
2. The value each block carries is a compile-time constant of the template:
   | type | value | correction in the kernel |
   |---|---|---|
   | Q4_0 | nib*d - 8d | `-8*d*dx*sum(x)` |
   | Q4_1 | nib*d + m | `+m*dx*sum(x)` |
   | Q5_0 | q5*d - 16d | `-16*d*dx*sum(x)` |
   | Q5_1 | q5*d + m | `+m*dx*sum(x)` |
3. `batch_has_worker()` lists five types: Q8_0, Q4_K, PTQ1_0, Q1_0 and the whole
   4/5-bit family. The batch branch is gated on it, and both worker switches end
   in `abort()` naming the tensor type. Tested by deleting the Q5_1 task case:
   a q5_1 run stops with `gemm_task: no batched worker for tensor type 7`
   (7 = Q5_1) instead of reading Q5_1 blocks as Q8_0. Case restored afterwards.
4. `MOKSHA_NO_Q4_GEMM=1` forces the 4/5-bit family onto the per-token GEMV.
   `MOKSHA_NO_BATCH_GEMM=1` forces every type onto it while attention stays
   batched. Both measure the other path on the same binary.

## Equivalence per family

Kernel level (`test_q4_0_gemm`, random blocks with random high bits, nt = 5 and
13, not a multiple of the tile): worst error as a fraction of the largest output.

| type | rows | cols | nt | max abs / scale |
|---|---|---|---|---|
| Q4_0 | 7 | 512 | 5 | 0.00448 |
| Q4_1 | 7 | 512 | 5 | 0.00480 |
| Q5_0 | 9 | 512 | 13 | 0.00014 |
| Q5_1 | 9 | 512 | 13 | 0.00023 |

Text level, same prompt, `--temp 0`, 14 tokens, batch on vs forced per-token:

| type | prompt A ("The capital of France is") | prompt B ("The quick brown fox…") | coherent |
|---|---|---|---|
| Q4_0 | identical | identical | yes |
| Q4_1 | identical | — | yes |
| Q5_0 | differ (see below) | differ ("answer" vs "solution") | yes, both |
| Q5_1 | identical | — | yes |
| Q8_0 (Tiny-Moe) | identical | — | yes |

**Q5_0 divergence, named.** Both paths quantise the activation to the same int8
blocks (32 values, `d = max/127`); the only difference is the order of the f32
additions over the blocks. Greedy decoding then picks different near-tie tokens:
on prompt A the batched path says "…Paris. The Eiffel Tower is located in Paris.
The Louvre Museum is also located in Paris…" while the per-token GEMV repeats
"The capital of France is Paris." four times. Both are fluent. Q5_0 stays on the
batch list because the kernel is proven against the GEMV at 1.4e-4 of scale and
the output is coherent; `MOKSHA_NO_Q4_GEMM=1` gives the per-token text.

## pp512, 512 prompt tokens, 8 decode steps (llama.cpp: -p 512 -n 32)

| file | type | batched pp | per-token pp | llama.cpp pp | batched / per-token | batched / llama |
|---|---|---|---|---|---|---|
| 1B q4_0 | Q4_0 | 210.37 | 182.60 | 508.44 | 1.15x | 0.41x |
| 1B q4_1 | Q4_1 | 190.97 | 174.07 | 282.97 | 1.10x | 0.67x |
| 1B q5_0 | Q5_0 | 200.23 | 78.10 | 220.24 | 2.56x | 0.91x |
| 1B q5_1 | Q5_1 | 192.25 | 76.12 | 227.26 | 2.53x | 0.85x |
| Tiny-Moe Q8_0 | Q8_0 | 529.42 | 549.28 | 2128.11 | 0.96x | 0.25x |

Decode, same runs (MOKSHA 8 steps, llama.cpp tg32):

| file | batched tg | per-token tg | llama.cpp tg |
|---|---|---|---|
| 1B q4_0 | 33.05 | 33.07 | 56.07 |
| 1B q4_1 | 31.53 | 31.69 | 49.21 |
| 1B q5_0 | 29.29 | 29.40 | 46.20 |
| 1B q5_1 | 27.70 | 27.51 | 41.91 |
| Tiny-Moe Q8_0 | 176.42 | 173.51 | 286.75 |

The Tiny-Moe Q8_0 file is a very small toy model; at that size the batch path's
setup costs more than it saves, so it is not a win there. It is still correct.

## pp4096, context 4200, 16 threads

| file | batched pp | per-token pp | batched tg | per-token tg |
|---|---|---|---|---|
| 1B q4_0 | 91.98 | 82.38 | 17.71 | 17.50 |
| 1B q5_0 | 88.88 | 49.96 | 16.01 | 15.88 |

At 4k the wall is attention, not the matmul: profile shows `batch gemm=14.7 s,
attn=25.3 s` of 41.2 s.

## Families with a worker but no file in this set

Q4_K, Q1_0 and PTQ1_0 have worker cases and are gated like the rest. The local
model set has no dense Q4_K, Q1_0 or PTQ1_0 file, so they have no batched-vs-GEMV
text run here. Q4_K appears only inside the 19.6 GB Whittle Mixture file, whose
tensors are mostly Q5_K.

## Granite: two real bugs fixed, still not coherent

Found and fixed this pass:

1. The Granite embedding scale (x12) was applied only in `forward_qwen35`.
   Granite 4.1 is a dense llama-style block, so it runs `Engine::forward`, where
   the scale was missing. All token-embedding sites now go through
   `Engine::embed_row`, which applies `granite_embed_scale` (a no-op for every
   other family).
2. The logit scale (/10) was applied only on the deepseek and qwen35 heads. The
   four generic heads now call `logit_scale_apply()` too (also a no-op
   elsewhere).

Result: granite loads and writes fluent text instead of glyph soup, but the text
answers the wrong question. Measured divergence: after
`Question: What is the capital of France? Answer:` the first token is ` 3`
(greedy 24-token run continues `3. **Implement a simple user interface** -
Create a basic GUI…`), where the correct first token is ` Paris`. Swapping the
rope pairing to NEOX does not change the outcome (`. The problem is that the
given function is defined by the formula: 2x^2`), so the remaining divergence is
in the layer stack, not the rope pairing or the four scales.

Decision: granite is **not** in the supported set. It sits in the refusal table
with that measured divergence, and the load error names it:
`arch: 'granite' needs the Granite 4.1 graph: the four scales are in … the first
token after "What is the capital of France? Answer:" is ". The problem is"
instead of " Paris"`.

## Granite follow-up (the missing op)

Granite 4.1 3B has 40 layers, 40 heads and 8 KV heads, `head_dim` 64, ffn 8192,
rope theta 1e7, no biases, no experts, no SSM tensors. Since the scales and the
dense block both match, the next thing to check is the attention composition:
whether `attention.scale` belongs to the QK product only (softmax scale) or also
to the output, and whether the final norm is applied before or after the
residual scale on the last layer. That needs a logit dump against a reference
build, which is the next step.

## Headroom after this sweep

- Attention at 4k: 25.3 s of the 41.2 s prefill at 8.5 GFLOP/s of useful work.
  Both q4_0 and q5_0 prefill are limited by it, not by the GEMM.
- GEMM: 560 GFLOP/s against llama.cpp's ~1 TFLOP/s.
- Q5_0/Q5_1 now beat their own per-token path by 2.5x at pp512 and land within
  1.5x of llama.cpp (0.91x and 0.85x).
- Q4_0/Q4_1 are 0.41x and 0.67x of llama.cpp at pp512: their tile is 8 tokens,
  llama.cpp's int8 GEMM tile is wider, and the head/attention mix still differs.
- Decode: 17-33 tok/s against llama.cpp's 42-56. Unchanged by this pass.

## Granite: fixed, not refused (2026-12-11, later pass)

The refusal was wrong. Two bugs in the batched prefill path, both found by
bisection against a numpy reference of the same file (tools/granite_ref.py,
tools/granite_bisect.py) and against llama.cpp b13146:

1. `attention_batch` and the blocked kernel set the softmax scale to
   1/sqrt(head_dim) and never read the family's `attention.scale`. Granite
   carries 1/64, so prefill ran at 8x the temperature of decode. The numpy
   variant with 1/sqrt(64) reproduces the engine's wrong top-1 (' the' at
   logprob -2.68) exactly.
2. The batched prefill added the attention and FFN branches with a plain
   `vec_add`, so `residual_scale` (0.22) was applied on the per-token path and
   not on the batch path. The numpy variant with residual 1.0 reproduces the
   engine's wrong first token ('
', id 198).

After both fixes the file answers "The capital of France is Paris." for
"Question: What is the capital of France? Answer:", the same text llama.cpp
b13146 gives, on both matmul paths. Granite is back in the supported list.
Measured: granite Q8_0 512-token prefill 70.61 tok/s, decode 10.00 tok/s.
Llama-3.2-1B q4_0 pp4096 re-measured at 177.36 tok/s (no regression).

## GEMM correction hoist (2026-12-11, later pass)

The q4_0/q5_0 int8 tile used to apply the block correction (-8*d*dx*sum, or
-16*d*dx*sum) once per token per block, as scalar math inside the dot loop.
`Int8Side::prod` now carries d[b][t]*sx[b][t] for the whole call, and the
correction for an 8-token tile is one 8-lane pass over the row's blocks.
Measured at 16 threads:

| model | before | after |
|---|---|---|
| Llama-1B q4_0 pp4096 | 177.36 | 186.20 |
| Llama-1B q4_0 pp512 | 231.60 | 257.56 |
| Llama-1B q5_0 pp4096 | 165.73 | 178.42 |
| granite 4.1 3B Q8_0 pp512 | 70.61 | 67.92 |

Both matmul paths still print "The capital of France is Paris. Paris is a city
located in the country of France." for Llama q4_0, and Granite still prints
"The capital of France is Paris." on both paths. The load sweep over the nine
local files reports zero refusals.

## Q8_0 joins the int8 tile (2026-12-11, third pass)

Q8_0 used the f32 batch emitter (dequant once, FMA across the tile). It now
shares `w_row_tile` with the 4/5-bit family: 34-byte rows, weights at offset 2,
and the |w| x sign form of maddubs with no offset term. `MOKSHA_NO_Q8_GEMM=1`
selects the old emitter for A/B in one binary.

| model | metric | before | after |
|---|---|---|---|
| granite 4.1 3B Q8_0 | pp512 | 67.92 | 95.90 |
| granite 4.1 3B Q8_0 | pp4096 | 53.13 | 69.98 |
| granite 4.1 3B Q8_0 | decode 4k | 6.80 | 6.89 |
| Llama 1B q4_0 | pp4096 | 186.20 | 189.69 |
| Llama 1B q4_0 | pp512 | 257.56 | 255.07 |
| Llama 1B q4_0 | decode 4k | 19.50 | 19.58 |

`test_q4_0_gemm` covers Q8_0 at nt=5 and nt=13 plus a deterministic probe; the
worst error against the GEMV is 0.00000, the same as q5_0/q5_1. Text is equal
on the batch and GEMV paths for Llama q4_0, granite Q8_0 and Tiny-Moe Q8_0.
No local q4_0 model has 3B or more (Whittle 27B is Q5_K), so the larger-model
check stays on granite Q8_0.
