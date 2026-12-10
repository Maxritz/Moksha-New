# Sherlock-it audit — where prefill and decode time goes — 2026-12-11 03:23

Mode: `trace`. Target: Q1_0 ternary decode and prefill on
`Bonsai-27B-Q1_0.gguf`. The question from the user: a 4-core reference system
runs this class of model at about 20 tok/s decode and 900+ tok/s prefill. We
measurably run far below that.

## Baseline

| item | value |
|---|---|
| hardware | 32 logical cores, 95.9 GiB RAM, Windows 10/11, MSVC Release |
| model | Bonsai-27B-Q1_0, 3.62 GiB weights, 64 layers, 5120 embd, 17408 ffn |
| run | `moksha_bench --ctx 64 --ctx-tokens 32 --steps 4 --threads 8` |
| before | prefill 0.96 tok/s; decode 0.91 tok/s (1100.5 ms/token) |
| correctness | fp `20ee4b6ee6d1951f`, fp_pre `1f04092d5dd168b4`, fpnum `253aa6f6b6d3eacb`, fpout `01dc1a43635e00b3`, tokens `13477 37550 33075 888` |

## Decompose

The trace build (`MOKSHA_PROFILE=1`) prints one line at exit:

```
PROFILE experts=0 router=0.000s acquire=0.000s gemv=0.000s act=0.000s acc=0.000s |
        batch gemm=0.000s attn=0.000s tok=0.000s | decode gemv=1.195s
```

with a wall time of 1.2 s for three decode steps. So **99.6% of decode is in
`Engine::gemv`**. Batch GEMM, attention, router and accumulate are all zero at
this step count. That kills every hypothesis except "the Q1_0 GEMV is slow".

A 256-token prefill with the same profiler:

```
prefill 256 tokens in 68.660 s (3.73 tok/s)
PROFILE ... | batch gemm=0.000s ... | decode gemv=8.987s
```

Two facts: prefill per-token cost (268 ms) equals decode per-token cost
(259 ms), and `batch gemm` never runs. Prefill is not batched on this path.

## Instrument

Thread scaling before the fix (`--ctx 32 --ctx-tokens 8 --steps 3`):

| threads | decode |
|---|---|
| 1 | 2864.2 ms/token |
| 8 | 435.4 ms/token |
| 16 | 278.9 ms/token |

Near-linear to 16 threads, so the limit was per-core work, not RAM bandwidth
and not a serial section. That is the signature of an instruction-bound kernel.

## Root cause of the GEMV cost

`gemv_q1_0` turned one sign byte into eight weights with eight scalar shifts,
eight stores to a stack array, an `_mm_loadl_epi64`, two widening converts and
a multiply. Eight weights cost roughly twenty-four micro-ops and four memory
touches for one FMA. Measured throughput was about 0.3 weights per cycle per
core, against a ceiling of about 16 for the FMA itself.

Second cause: one accumulator per row made every FMA wait on the previous one
(latency 4 cycles), so even a good unpack could not fill the ports.

## Optimise, one variable at a time

1. Sign-mask LUT: `v[256][8]`, bit `k` of byte `q` becomes `0x80000000` in lane
   `k`. One XOR with the broadcast block scale gives the eight weights. Same
   values, same order, so bit-identical.
2. Four rows per pass: four independent accumulator chains, one shared `x`
   load. Each row keeps its own block-then-byte order, so still bit-identical.
3. Batched `gemm_q1_0` with a four-token tile (one mask load feeds four FMAs).

## Results

| run | prefill | decode | ms/token | fingerprint |
|---|---|---|---|---|
| before | 0.96 tok/s | 0.91 tok/s | 1100.5 | `20ee4b6ee6d1951f` |
| LUT + GEMM | 4.28 tok/s | 2.39 tok/s | 419.2 | `20ee4b6ee6d1951f` |
| LUT + GEMM + 4-row | 4.65 tok/s | 3.86 tok/s | 258.8 | `20ee4b6ee6d1951f` |

Speed: prefill 4.8x, decode 4.2x. Correctness: every fingerprint and every
emitted token identical to the baseline.

Thread scaling after the fix: 332.4 ms/token at 8 threads, 204.3 ms/token at
16 threads, same fingerprint (`047ee5a3…` on the 32/8 shape).

## What is still wrong

| rank | cost | evidence | next experiment |
|---|---|---|---|
| 1 | prefill never batches (`batch gemm=0.000s`) | 256-token run above | find which guard sends qwen35 dense prefill to the per-token loop: `forward_qwen35_batch` returns false, or the chunk loop breaks to per-token |
| 2 | decode is 259 ms/token at 8 threads, 204 at 16 | bench runs | the GEMV still unpacks a sign byte per 8 weights; a 32-weight pass with `vpshufb` would cut the mask loads |
| 3 | `gemv` is 99% of decode | PROFILE line | int8 dot (`vpmaddubsw`/`vpdpbusd`) over quantised x is the only way to reach 20 tok/s; Q1_0 is ±1 so the dot is a signed sum of x, exact in int32 |

Against the user's reference (20 tok/s decode, 900 tok/s prefill on 4 cores) we
are at 3.9 tok/s decode on 8 threads (about 5x short) and 4.65 tok/s prefill
(about 190x short). The prefill gap is a wiring gap, not a kernel gap: the
four-token kernel exists and is not called.

## Reproduce

```
build-cmake/moksha_bench.exe --model G:/More-models/Bonsai-27B-Q1_0.gguf \
  --ctx 64 --ctx-tokens 32 --steps 4 --threads 8
MOKSHA_PROFILE=1 build-cmake/moksha_bench.exe --model ... --ctx 320 \
  --ctx-tokens 256 --steps 0 --threads 16
```

Kill any earlier `moksha*`, `ctest`, `test_*` process before a run; several
were left running earlier in this session and they steal threads.
