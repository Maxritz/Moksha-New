# Model folders audit: C:/GGUF, H:/OLLAMA-Models/GGUF, G:/More-models: 20261211-0349

Every GGUF in the three folders was inspected with `moksha_cli --inspect`
(153 files). The tool reads the header and the tensor table and prints the
architecture, the data size and whether this build can execute it.
`tools/scan_models.sh` reruns the sweep.

## 1. Totals

| folder | files | supported | refused | unlisted |
|---|---|---|---|---|
| `C:/GGUF` | 9 | 7 | 2 | 0 |
| `H:/OLLAMA-Models/GGUF` | 75 | 51 | 24 | 0 |
| `G:/More-models` | 69 | 49 | 18 | 2 |
| **all** | **153** | **107** | **44** | **2** |

## 2. Refused families

| family | files |
|---|---|
| `dflash` | 7 |
| `laguna` | 3 |
| `modern-bert` | 3 |
| `nemotron_h_moe` | 3 |
| `qwen4exp` | 3 |
| `spark2_5` | 3 |
| `dspark` | 2 |
| `granite` | 2 |
| `phi3` | 2 |
| `clip` | 1 |
| `deepseek4` | 1 |
| `deepseek4-dspark` | 1 |
| `dflash-draft` | 1 |
| `flint` | 1 |
| `gemma3` | 1 |
| `gemma4-assistant` | 1 |
| `k2-horizon` | 1 |
| `lfm2moe` | 1 |
| `limite` | 1 |
| `llada-moe` | 1 |
| `mellum` | 1 |
| `muse-glimmer` | 1 |
| `qwen35-dflash-draft` | 1 |
| `qwen3vl` | 1 |
| `starcoder2` | 1 |

Refused files, with the block the registry says is missing:

| folder | file | arch | needs |
|---|---|---|---|
| G: | `DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf` | deepseek4 | the DeepSeek V4 sparse-attention block layout |
| G: | `DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf` | deepseek4-dspark | the DeepSeek V4 sparse-attention block layout |
| H: | `dspark-Inkling-2-Mini-BF16.gguf` | dflash | the DFlash block layout |
| H: | `dspark-Inkling-2-Mini-Q8_0.gguf` | dflash | the DFlash block layout |
| H: | `dspark-MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` | dflash | the DFlash block layout |
| H: | `dspark_gemma4_12b_q4pure.gguf` | dspark | the DSpark block layout |
| H: | `flint-q4_1.gguf` | flint | the Flint MoE block layout |
| H: | `granite-4.1-3b-Q4_0_ROCMFP4_COHERENT.gguf` | granite | the Granite block layout |
| H: | `Grok-3-reasoning-gemma3-12B-distilled-HF.Q4_K_M.gguf` | gemma3 | the Gemma 3 block layout |
| C: | `Huihui-granite-4.1-3b-abliterated.Q8_0.gguf` | granite | the Granite block layout |
| H: | `K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` | k2-horizon | the K2-Horizon block layout |
| G: | `laguna-s-2.1-DFlash-Q4_K_M.gguf` | dflash | the DFlash block layout |
| H: | `Laguna-S-2.1-PS-IQ2_XXS.gguf` | laguna | the Laguna block layout |
| H: | `Laguna-XS-2.1-DFlash-ik_llama-Q8_0.gguf` | dflash-draft | the DFlash draft-head layout |
| H: | `Laguna-XS.2-IQ4_XS.gguf` | laguna | the Laguna block layout |
| G: | `laguna-xs2-Q4_K_M.gguf` | laguna | the Laguna block layout |
| G: | `laguna-xs21-dflash-q8.gguf` | qwen35-dflash-draft | the Qwen3.5 DFlash draft-head layout |
| H: | `laya-multilingual-Q8_0.gguf` | modern-bert | the ModernBERT encoder layout |
| H: | `laya-Q8_0.gguf` | modern-bert | the ModernBERT encoder layout |
| H: | `laya-typed-decisions-Q8_0.gguf` | modern-bert | the ModernBERT encoder layout |
| G: | `LFM2.5-24B-A2B-DSpark-F16.gguf` | dflash | the DFlash block layout |
| G: | `LFM2.5-24B-A2B-QAD-Q4_0.gguf` | lfm2moe | the LFM2 MoE block layout |
| G: | `limite-1b-violetto-Q8_0.gguf` | limite | the Limite block layout |
| H: | `llada-moe-7b-a1b-instruct-td-q4_k_m.gguf` | llada-moe | the LLaDA MoE diffusion layout |
| G: | `Mellum2.1-12B-A2.5B-Thinking-Q8_0.gguf` | mellum | the Mellum block layout (no verified GGUF mapping yet |
| H: | `mmproj-qwen35-9b-f16.gguf` | clip | the CLIP vision tower (mmproj, not a text decoder |
| G: | `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | gemma4-assistant | the Gemma 4 assistant block layout |
| H: | `mtp-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf` | nemotron_h_moe | the Nemotron-H MoE block layout (gate-less routed experts |
| H: | `Muse-Glimmer-30B-UD-Q8_K_XL.gguf` | muse-glimmer | the Muse-Glimmer block layout |
| H: | `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB_QAT_IQ2_S.gguf` | nemotron_h_moe | the Nemotron-H MoE block layout (gate-less routed experts |
| G: | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-noMTP.gguf` | nemotron_h_moe | the Nemotron-H MoE block layout (gate-less routed experts |
| G: | `Ornith-1.5-122B-DFlash2-Q2_0.gguf` | dflash | the DFlash block layout |
| G: | `Ornith-1.5-122B-DFlash2-Q4_K_M.gguf` | dflash | the DFlash block layout |
| H: | `Phi-4-reasoning-plus-Q3_K_M.gguf` | phi3 | the Phi-3 block layout ( |
| H: | `phi4-vk.gguf` | phi3 | the Phi-3 block layout ( |
| H: | `Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` | qwen4exp | Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding |
| G: | `qwen3vl-4b-q4_k_m.gguf` | qwen3vl | the Qwen3-VL vision-language layout |
| G: | `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` | qwen4exp | Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding |
| G: | `Spark-X2.5-4B-Q4_0_ROCMFP4_STRIX_LEAN.gguf` | spark2_5 | the Spark 2.5 block layout |
| H: | `Spark-X2.5-4B-Q4_K_M.gguf` | spark2_5 | the Spark 2.5 block layout |
| G: | `Spark-X2.5-4B-Q8_0.gguf` | spark2_5 | the Spark 2.5 block layout |
| H: | `starcoder2-15b-instruct.i1-Q4_K_M.gguf` | starcoder2 | the StarCoder2 block layout |
| G: | `Ternary-Bonsai-27B-dspark-Q4_1.gguf` | dspark | the DSpark block layout |
| C: | `Whittle-Next-27B-A3B-v4.4-Q5_K_M.gguf` | qwen4exp | Gated DeltaNet + Qwen Sparse Attention + gated residual + n-gram embedding |

## 3. Quant census over all 153 files

| type | tensors | vector kernel |
|---|---|---|
| F32 | 30562 | yes |
| Q4_K | 11274 | yes |
| Q8_0 | 9059 | yes |
| Q6_K | 5061 | yes |
| Q5_K | 2053 | yes |
| Q4_0 | 1323 | yes |
| IQ4_XS | 1243 | yes |
| BF16 | 992 | yes |
| NVFP4 | 956 | yes |
| PTQ1_0 | 955 | yes |
| F16 | 954 | yes |
| PQ2_0 | 804 | yes |
| Q4_1 | 645 | yes |
| IQ2_XXS | 594 | yes |
| MXFP4 | 507 | yes |
| Q1_0 | 498 | yes |
| Q2_K | 444 | yes |
| Q3_K | 428 | yes |
| ROCMFP4_FAST | 389 | yes |
| ROCMFP4 | 356 | yes |
| Q5_1 | 296 | yes |
| IQ3_S | 239 | **no** |
| ROCMFP6 | 229 | **no** |
| Q2_0 | 225 | yes |
| ROCMFP2 | 214 | **no** |
| TQ2_0 | 210 | **no** |
| TQ1_0 | 210 | **no** |
| Q5_0 | 200 | yes |
| IQ2_XS | 169 | yes |
| IQ3_XXS | 162 | **no** |
| IQ4_NL | 139 | yes |
| IQ2_S | 137 | yes |
| IQ1_S | 81 | yes |
| IQ1_M | 63 | yes |
| UNKNOWN | 52 | yes |

35 distinct tensor types appear. Six of them have no vector kernel in this
build: TQ1_0, TQ2_0, IQ3_S, IQ3_XXS, ROCMFP6 and ROCMFP2.

## 4. Findings

| id | sev | finding |
|---|---|---|
| B1 | P1 | `phi3` (2 files), `starcoder2` (1), `granite` (2) and `gemma3` (1) are ordinary
dense decoders but the registry refuses them. **Tested, not assumed:** adding all
three to the binding table gives `missing attn_q` (phi3, fused `attn_qkv`),
`missing dense FFN tensors` (starcoder2, non-gated MLP) and a *load* plus fluent
garbage at 9.76 tok/s (granite). Granite then got its four scales
(`attention.scale` 0.015625, `embedding_scale` 12, `residual_scale` 0.22,
`logit_scale` 10), a scaled residual add and NEOX-to-NORM RoPE: the glyph soup
became mostly ASCII and EOS on some prompts, but the text is still not coherent
at 9.9 tok/s. Three differences are ruled out, one remains; the file refuses
again, and the scales stay in the tree for the next attempt. All three stayed
refused: a named refusal beats wrong text. |
| B2 | P1 | The largest refused classes are draft heads: dflash 7, dspark 2,
dflash-draft 1, qwen35-dflash-draft 1, deepseek4-dspark 1. They are companions to
a base model, so the base model matters more than the drafter. |
| B3 | P1 | PTQ1_0 appears 955 times and PQ2_0 804 times across the three folders;
PTQ1_0 has AVX2 and AVX-512 kernels, PQ2_0 gained one this session. Both work
only where the file's fold matches what the engine implements. |
| B4 | P2 | ModernBERT (3 files), CLIP mmproj (1) and LLaDA MoE diffusion (1) are not
text decoders; refusing them is correct, and the reason string already says so. |
| B5 | P2 | 44 of 153 files refuse; 107 load. That ratio is the honest support
statement for this build on this machine. |
| B6 | P3 | Two files have no architecture tag at all (both under G:/More-models);
they are broken or truncated containers, not models. |
| B7 | P2 | Measured on Bonsai-27B-Q1_0 at 16 threads, 160-token prompt: chunked prefill with one token per chunk 6.07 tok/s, with 128-token chunks 5.35 tok/s. The logits fingerprint is `9582dd7441bedf55` for both, so the batched path is bit-identical, and here it is *slower*: the model is bound by the weight stream, so a wider chunk reads the same bytes with no saving. The empty `batch gemm` profile bucket was a counter that the qwen35 batch path does not use, not a missing branch. |

## 5. Against the PrismML docs

- `MODEL-FORMATS.md`: PQ2_0 is type 142 at 34 B/128, and the legacy `*_Q2_0`
  files must be refused by name. The first is implemented; the second is not.
- `README.md`: the default Bonsai 2.5 GGUF is PTQ1_0 or PQ2_0 with an MTP draft
  head, and the fold is baked into the weights. We read PTQ1_0 and PQ2_0; we
  warn that an MTP head is ignored; we refuse a fold that needs
  `gdn_v_grouped` instead of running it wrong.
- `SPECULATIVE.md` is about the MTP head on CUDA and Metal. This build has no
  MTP drafting, so a `-mtp` file decodes exactly like the plain one.

## 6. Order of work

1. `granite` first: four scalars (12, 0.22, 0.015625, 10) and one scaled residual
   add; the file already binds and runs at 9.76 tok/s, so the work is the scale
   arithmetic, and coherence is the gate. Then `phi3` (fused `attn_qkv` + bias),
   then `starcoder2` (non-gated GELU MLP), then `gemma3` (per-layer sliding
   window + softcap).
2. Vector kernels for TQ1_0 and TQ2_0 (the BitNet files in G:/More-models use
   them), then IQ3_S and IQ3_XXS.
3. The `gdn_v_grouped` permutation, so Bonsai 2 runs rather than refuses.
4. The legacy type-42 Q2_0 guard.
5. Refuse or support the `-mtp` heads explicitly in the support table.

## 7. Not covered

- Loading was checked, not generation: 107 files load and 5 have been run.
- No perplexity or llama.cpp comparison for any file.
- Files under nested subfolders deeper than two levels were not scanned.

## 8. Files deeper than two levels, found after the first sweep

The first sweep stopped at depth two and missed these:

| file | arch | size | state |
|---|---|---|---|
| `H:/OLLAMA-Models/GGUF/Llama-3.2-1B-Instruct-Q8_0_vk.gguf` | `llama` | 1.2 GiB | **refused by name** since this session: `vulkan_native.layout = tiled` (32x8 tiles, 1 block column), i.e. tile-swizzled bytes, not row-major |
| `H:/OLLAMA-Models/GGUF/phi4-vk.gguf` | `phi3` | 7.0 GiB | same Vulkan marker plus the Phi-3 fused `attn_qkv` |
| `G:/More-models/ds41/IQ2_XXS/DeepSeek-V4.1-...-00001-of-00006.gguf` | `deepseek41` | 5.5 MiB | shard 1 of 6: metadata only, 77 keys, 0 tensors, block_count 40, kv heads 1, YaRN factor 16, label `192x212B`; refused as an unlisted family |
| `.../00002..00005-of-00006.gguf` | `deepseek41` | 19.8, 19.9, 19.7, 12.7 GB | tensor shards; **shard 00006 is absent**, so the set is incomplete |
| `.../DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | none | 69.5 MiB | not a GGUF: magic `0x00384A30`, version 1, then a name field `DeepSeek`; a custom engram container |
| `G:/More-models/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` | `qwen4exp` | 36.8 GB | refused: Gated DeltaNet + sparse attention + gated residual + n-gram embedding |

Two corrections to the earlier reading:

1. **The `_vk` files were never a fast path that the engine ignored.**
   `relayout.py` and `native_relayout.py` pad every matrix to whole tiles
   (zero padding) and store it tile-major, and the writer records that in
   `vulkan_native.*`. Read as row-major, the weights are permuted: the file
   loads and answers `aignaignaign...` at 27 tok/s. The engine now refuses it
   and names the tile geometry. Measured side by side:

   | file | output | decode |
   |---|---|---|
   | `Llama-3.2-1B-Instruct-q4_0.gguf` | `Paris. Paris is a city located in the country of France` | 47.5 tok/s |
   | `Llama-3.2-1B-Instruct-Q8_0_vk.gguf` | `aignaignaign...` (before the guard) | 27.1 tok/s |

   Reading the tiled file needs either an un-tile pass at load (doubles the
   bytes for the tensor) or tiled GEMV kernels that consume the swizzle
   directly. The second is the speed-up the files were made for; it is a
   kernel job, not a loader flag.

2. **The Engram files are not GGUF** and the DeepSeek 4.1 set is incomplete
   (5 of 6 shards). Neither can be checked in this build yet.
