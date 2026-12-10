# Full audit: code base, model folder, quant coverage: 20261211-0340

Scope: the whole tree, not one model. Every GGUF in the local model folder
was inspected, every quant type in `types.h` was matched against the kernel
layers, and the claims in `docs/` and in the PrismML format docs were checked
against the code. Files were not loaded for inference in this pass.
`--inspect` reads the header and the tensor table only.

Machine: AMD Ryzen 9 5900XT (Zen3, 16C/32T), AVX2 + FMA3 + F16C + BMI2.
No AVX-512, no AVX-VNNI. Build `build-cmake`, Release.

## 1. Model folder

69 files: 49 supported, 18 refused, 2 with no architecture tag.

| file | arch | verdict | missing block |
|---|---|---|---|
| `Bitnet-SmolLM-135M.Q3_K_M.gguf` | llama | supported |  |
| `Bitnet-SmolLM-135M.Q8_0.gguf` | llama | supported |  |
| `Bonsai-27B-Q1_0.gguf` | qwen35 | supported |  |
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` | deepseek2 | supported |  |
| `DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` | deepseek4 | unsupported | the DeepSeek V4 sparse-attention block layout |
| `DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf` | deepseek4-dspark | unsupported | the DeepSeek V4 sparse-attention block layout |
| `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | (none) | unlisted |  |
| `GLM-4.7-Flash-Q4_K_M.gguf` | deepseek2 | supported |  |
| `LFM2.5-24B-A2B-DSpark-F16.gguf` | dflash | unsupported | the DFlash block layout |
| `LFM2.5-24B-A2B-QAD-Q4_0.gguf` | lfm2moe | unsupported | the LFM2 MoE block layout |
| `Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf` | mellum | unsupported | the Mellum block layout (no verified GGUF mapping yet |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-noMTP.gguf` | nemotron_h_moe | unsupported | the Nemotron-H MoE block layout (gate-less routed experts |
| `Opus4.7-GODs.Ghost.Codex.Distill.4B-Q8_0.gguf` | qwen35 | supported |  |
| `Ornith-1.0-9b-ROCmFPX-STRIX_LEAN.gguf` | qwen35 | supported |  |
| `Ornith-1.5-122B-DFlash2-Q2_0.gguf` | dflash | unsupported | the DFlash block layout |
| `Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` | dflash | unsupported | the DFlash block layout |
| `Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf` | qwen35moe | supported |  |
| `Phi-3.5-mini-instruct-python_coding_assistanQ4_K_M.gguf` | llama | supported |  |
| `Qwen2.5-Coder-32B-Instruct-3MPER0RR-abliterated.Q4_K_M.gguf` | qwen2 | supported |  |
| `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` | qwen2 | supported |  |
| `Qwen3-30B-A3B-Q4_K_M.gguf` | qwen3moe | supported |  |
| `Qwen3-30B-A3B-abliterated-erotic.i1-Q2_K.gguf` | qwen3moe | supported |  |
| `Qwen3-4B-Q8_0.gguf` | qwen3 | supported |  |
| `Qwen3-8B-Q4_K_M.gguf` | qwen3 | supported |  |
| `Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf` | qwen3moe | supported |  |
| `Qwen3.5-0.8B-Q8_0.gguf` | qwen35 | supported |  |
| `Qwen3.5-9B-DeepSeek-V4-Flash-MTP-Q3_K_M.gguf` | qwen35 | supported |  |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` | qwen35 | supported |  |
| `Qwen3.8-27B-WebGGUF-Q4_0.gguf` | qwen35 | supported |  |
| `Qwen3.8-9B-Q6_K.gguf` | qwen35 | supported |  |
| `Qwen3.8-Distill-35B-A3B-Coder-Abliterated-Q2KXL_ROCMFPX.gguf` | qwen35moe | supported |  |
| `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf` | (none) | unlisted |  |
| `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` | qwen4exp | unsupported | Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding |
| `Samastam-2.5B-Q8_0.gguf` | llama | supported |  |
| `Spark-X2.5-4B-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | spark2_5 | unsupported | the Spark 2.5 block layout |
| `Spark-X2.5-4B-Q8_0.gguf` | spark2_5 | unsupported | the Spark 2.5 block layout |
| `Spark_one.Q6_K - Copy.gguf` | qwen2 | supported |  |
| `Spark_one.Q6_K.gguf` | qwen2 | supported |  |
| `Ternary-Bonsai-2-27B-PQ2_0.gguf` | qwen35 | supported |  |
| `Ternary-Bonsai-27B-dspark-Q4_1.gguf` | dspark | unsupported | the DSpark block layout |
| `ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf` | qwen35 | supported |  |
| `Tiel-Coder-35B-A3B-MTP-APEX.gguf` | qwen35moe | supported |  |
| `Underdog-Saluki-27B-1.0-IQ2-mix-MTP-abliterated.gguf` | qwen35 | supported |  |
| `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` | qwen35moe | supported |  |
| `VibeThinker-3B.Q8_0.gguf` | qwen2 | supported |  |
| `bitnet-2b-tq1_0.gguf` | bitnet | supported |  |
| `bitnet-b1.58-2B-4T-TQ2_0.gguf` | bitnet | supported |  |
| `draft-slice4b-16L.gguf` | qwen35 | supported |  |
| `draft-slice4b-8L.gguf` | qwen35 | supported |  |
| `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` | gemma4 | supported |  |
| `gemma-4-E4B-it-Q4_K_M.gguf` | gemma4 | supported |  |
| `gemma4-coding-Q6_K.gguf` | gemma4 | supported |  |
| `lacuna-v1-Q4_K_M.gguf` | llama | supported |  |
| `laguna-s-2.1-DFlash-Q4_K_M.gguf` | dflash | unsupported | the DFlash block layout |
| `laguna-xs2-Q4_K_M.gguf` | laguna | unsupported | the Laguna block layout |
| `laguna-xs21-dflash-q8.gguf` | qwen35-dflash-draft | unsupported | the Qwen3.5 DFlash draft-head layout |
| `limite-1b-violetto-Q8_0.gguf` | limite | unsupported | the Limite block layout |
| `mtp-Ornith-1.0-9B-head-Q8_0.gguf` | qwen35 | supported |  |
| `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | gemma4-assistant | unsupported | the Gemma 4 assistant block layout |
| `mythos-9b-unhinged-heretic.i1-Q4_K_M.gguf` | qwen3 | supported |  |
| `nemotron-3-nano-4b-NVFP4.gguf` | nemotron_h | supported |  |
| `omnicoder-9b-q6_k.gguf` | qwen35 | supported |  |
| `qwable-v1-mxfp4_moe.gguf` | qwen35moe | supported |  |
| `qwen2.5-coder-3b-instruct-q8_0.gguf` | qwen2 | supported |  |
| `qwen3.5-flash-Q4.gguf` | qwen35 | supported |  |
| `qwen35-9b-instruct-nvfp4.gguf` | qwen35 | supported |  |
| `qwen3vl-4b-q4_k_m.gguf` | qwen3vl | unsupported | the Qwen3-VL vision-language layout |
| `smolcode-coder-cpp-1.5b-q4_k_m.gguf` | qwen2 | supported |  |
| `smolcode-coder-cpp-3b-q4_k_m.gguf` | qwen2 | supported |  |

Note: after the guard added with A5, `Ternary-Bonsai-2-27B-PQ2_0.gguf` refuses at load with a named reason instead of loading and answering with garbage.

## 2. Refusals by cause

- 4x the DFlash block layout
- 2x the DeepSeek V4 sparse-attention block layout
- 2x the Spark 2.5 block layout
- 1x the LFM2 MoE block layout
- 1x the Mellum block layout (no verified GGUF mapping yet
- 1x the Nemotron-H MoE block layout (gate-less routed experts
- 1x Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding
- 1x the DSpark block layout
- 1x the Laguna block layout
- 1x the Qwen3.5 DFlash draft-head layout
- 1x the Limite block layout
- 1x the Gemma 4 assistant block layout
- 1x the Qwen3-VL vision-language layout

## 3. Quant coverage

| type | id | loader accepts | decode | scalar GEMV | AVX2 GEMV | batched GEMM |
|---|---|---|---|---|---|---|
| F32 | 0 | Y | Y | Y | Y | - |
| F16 | 1 | Y | Y | Y | Y | - |
| BF16 | 30 | Y | Y | Y | Y | - |
| Q4_0 | 2 | Y | Y | Y | Y | - |
| Q4_1 | 3 | Y | Y | - | Y | - |
| Q5_0 | 6 | Y | Y | Y | Y | - |
| Q5_1 | 7 | Y | Y | Y | Y | - |
| Q8_0 | 8 | Y | Y | Y | Y | Y |
| Q2_K | 10 | Y | Y | Y | Y | - |
| Q3_K | 11 | Y | Y | Y | Y | - |
| Q4_K | 12 | Y | Y | Y | Y | Y |
| Q5_K | 13 | Y | Y | Y | Y | - |
| Q6_K | 14 | Y | Y | Y | Y | - |
| IQ2_XXS | 16 | Y | Y | - | Y | - |
| IQ2_XS | 17 | Y | Y | - | Y | - |
| IQ2_S | 22 | Y | Y | - | Y | - |
| IQ3_XXS | 18 | Y | Y | - | - | - |
| IQ3_S | 21 | Y | Y | - | - | - |
| IQ1_S | 19 | Y | Y | Y | Y | - |
| IQ1_M | 29 | Y | Y | Y | - | - |
| IQ4_NL | 20 | Y | Y | Y | Y | - |
| IQ4_XS | 23 | Y | Y | - | Y | - |
| TQ1_0 | 34 | Y | Y | - | - | - |
| TQ2_0 | 35 | Y | Y | - | - | - |
| MXFP4 | 39 | Y | Y | - | Y | - |
| NVFP4 | 40 | Y | Y | - | Y | - |
| ROCMFP4 | 100 | Y | Y | - | Y | - |
| ROCMFP4_FAST | 101 | Y | Y | - | Y | - |
| ROCMFP6 | 102 | Y | Y | - | - | - |
| ROCMFP2 | 107 | Y | Y | - | - | - |
| Q1_0 | 41 | Y | Y | - | Y | Y |
| Q2_0 | 42 | Y | Y | - | Y | - |
| PQ2_0 | 142 | Y | Y | Y | Y | - |
| PTQ1_0 | 143 | Y | Y | Y | Y | - |

### Types used in this folder with no vector kernel

- `TQ1_0`: 210 tensors, scalar dequant and dot only.
- `TQ2_0`: 210 tensors, scalar dequant and dot only.
- `IQ3_S`: 188 tensors, scalar dequant and dot only.
- `IQ3_XXS`: 108 tensors, scalar dequant and dot only.
- `ROCMFP6`: 229 tensors, scalar dequant and dot only.
- `ROCMFP2`: 214 tensors, scalar dequant and dot only.

There are 12 types with no scalar GEMV entry either, so a build without AVX2
cannot run a file it accepts: Q4_1, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_XS, MXFP4,
NVFP4, ROCMFP4, ROCMFP4_FAST, Q1_0, Q2_0, TQ1_0, TQ2_0.

Census over all 69 files: F32 x13056, Q4_K x5101, Q8_0 x4498, Q6_K x2406, Q4_0 x1022, Q1_0 x498, F16 x454, PQ2_0 x402, Q5_K x396, NVFP4 x393, ROCMFP4_FAST x389, Q3_K x302, Q2_K x296, BF16 x294, ROCMFP6 x229, ROCMFP2 x214, IQ2_XXS x212, TQ1_0 x210, TQ2_0 x210, IQ3_S x188, MXFP4 x123, IQ3_XXS x108, IQ4_XS x103, ROCMFP4 x76, Q5_0 x63, IQ2_S x63, Q2_0 x59, IQ2_XS x48, Q4_1 x46, IQ1_S x36, IQ1_M x32, UNKNOWN x4, IQ4_NL x1.

## 4. Findings

| id | sev | finding | evidence |
|---|---|---|---|
| A1 | P1 | Two files have no `general.architecture`; the loader binds them with
llama names instead of refusing. | `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`,
`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf` |
| A2 | P1 | 18 of 69 files refuse on architecture: dflash (5), deepseek4 (2),
and one each for lfm2moe, mellum, nemotron_h_moe, laguna, limite, spark2_5,
qwen4exp, qwen3vl, gemma4-assistant, qwen35-dflash-draft. | section 1 |
| A3 | P1 | Six quant types in use have no vector kernel: TQ1_0 (210 tensors),
TQ2_0 (210), IQ3_S (188), IQ3_XXS (108), ROCMFP6 (229), ROCMFP2 (214). |
section 3 |
| A4 | P2 | The loader accepts 32 types but 12 have no scalar path, so the
non-AVX2 story in the docs is not true. | `dispatch.cpp` types[] |
| A5 | P1 | Bonsai 2 declares its fold in `prism.hadamard.*` (version 1, block 1024, 401 named weights, explicit signs) and the engine already applies it to attention, SSM, FFN and the tied LM head. The declared `gdn_v_grouped = 1` value-head permutation is **not** implemented, so the model ran with permuted SSM inputs and emitted garbage. It now refuses at load with that reason. | `tools/gguf_keys.py` dump of the file; `The capital of France is` + 16 glyphs |
| A6 | P2 | Legacy group-128 Q2_0 files (type 42) decode as group 64 with no
refusal. | Prism issue #167; our Q2_0 is 18 B/64 |
| A7 | P2 | No MTP head: a `*-mtp.gguf` file loads as a plain qwen35 and the
draft head is ignored; load now prints one warning that it is not read.
DSpark drafters need `--drafter`, and their files
refuse (dflash). | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, `laguna-xs21-dflash-q8.gguf` |
| A8 | P2 | Engram is a plan, not code. The 103 GiB V4.1 file has no arch tag,
so it also hits A1. | `docs/deepseek4_support_plan.md` section 9 |
| A9 | P2 | Four tensors in the folder report type `UNKNOWN`. | census |
| A10 | P3 | `--inspect` prints `supported` from the arch alone and does not
check that every tensor type has a kernel. | section 3 |

## 5. Docs claims against code

- Prism MODEL-FORMATS: PQ2_0 is type 142, 34 B per 128 weights. Implemented
  this session, and the row size matches the file (322.07 MiB for 5120 x 248320).
- Prism: legacy `*-Q2_0.gguf` must be refused with a named error. Not done (A6).
- Prism README: Bonsai 2 needs the Hadamard and sign-flip integration. The rotation and the explicit signs are implemented; the `gdn_v_grouped` permutation is not (A5).
- Prism README: every Bonsai 2.5 GGUF carries an MTP draft head. We have DSpark
  drafters, not MTP (A7).
- Our `docs/ARCHITECTURE_PLAN.md` promises pshufb LUT kernels and an integer
  dot for Q2/Q3/IQ/ternary. The K-quants and Q2_0 have them; TQ1_0 and TQ2_0
  have neither (A3).
- Our README support table lists families the registry refuses. Regenerate it
  from section 1.

## 6. Verification status

| check | status | evidence |
|---|---|---|
| `test_q1_0` (new) | PASS | 5 x 512 against a double reference, plus an all-negative block |
| Q1_0 logits after the rewrite | PASS | fp `20ee4b6ee6d1951f`, tokens `13477 37550 33075 888` |
| PQ2_0 loads | PASS | `execution: supported`, sizes match 34 B/128 |
| PQ2_0 output | FAIL | garbage text on the Bonsai 2 file (A5) |
| full `ctest` on this tree | PASS | 28/28, 146.43 s, includes the new `test_q1_0` |
| load sweep, every file | PASS | this run, 69 files |
| generation on the 49 supported files | NOT RUN | four models were generated this session |

## 7. Order of work

1. Refuse an unknown arch (A1) and the group-128 Q2_0 layout (A6). Both stop
   silent garbage and are load-gate work.
2. Finish the Bonsai 2 fold (A5): attention, SSM and LM head, with the
   manifest read from the file. This is the default Prism file working.
3. Vector kernels for TQ1_0 and TQ2_0 (420 tensors here), then IQ3_S and
   IQ3_XXS, then ROCMFP6 and ROCMFP2.
4. MTP head support, or an explicit refusal of `*-mtp.gguf` (A7).
5. Regenerate the README support table from section 1 and drop the engram
   claim (A8).
6. Full `ctest`, then one generated prompt per supported family, recorded
   with fingerprints.

## 8. Not covered

- Inference ran on four models, not on all 49 supported files.
- No llama.cpp comparison and no perplexity numbers for any file.
- Server, streaming, vision and tool-call paths were not exercised.
- The 18 refused files were not measured for how close each binding is.
