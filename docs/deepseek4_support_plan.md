# DeepSeek V4 / V4.1 support plan

Status: not implemented. `deepseek4` and `deepseek4-dspark` sit on the refused
list in `src/gguf/arch_registry.cpp` with the reason "needs the DeepSeek V4
sparse-attention block layout". This document records what a forward pass must
do, so the work has a concrete spec.

Everything below was measured on 2026-12-10 from the files on disk, by reading
their GGUF headers and tensor tables, and from the ds4 runtime source
(`Baekpica/ds4-dfm-rs`, file `ds41_vq_fmt.h`). Anything inferred rather than
measured is marked **inferred**.

## 1. The files

| file | arch | size | experts | engram | loads today |
| --- | --- | --- | --- | --- | --- |
| `DeepSeek-V4-Flash-0731-K160-IQ2XXS-...-imatrix.gguf` | `deepseek4` | 53.5 GiB | 160 kept of 256, top 6 | none | refused at the arch gate |
| `DeepSeek-V4-Flash-0731-K160-REAP-MTP-...-ROCm.gguf` | `deepseek4-dspark` | 1.2 GiB | 160, top 6, one layer | none | refused at the arch gate |
| `DeepSeek-V4.1-Flash-1017-...-vq11cal.gguf` | `deepseek4` | 96.3 GiB | 384, top 6, in a vq blob | layers 1 and 14, tables external | refused in the tensor table |

V4 Flash is the target. Its experts are ordinary per-expert tensors, its tensor
types are all ones this build reads (F32, F16, Q8_0, Q2_K, IQ2_XXS, I32), and it
has no engram. V4.1 needs the vq decoder and 203 GB of engram tables on top.

## 2. V4 Flash shape, from its metadata

| key | value |
| --- | --- |
| `block_count` | 43 |
| `embedding_length` | 4096 |
| `attention.head_count` | 64 |
| `attention.head_count_kv` | 1 |
| `attention.key_length` / `value_length` | 512 / 512 |
| `attention.q_lora_rank` | 1024 |
| `attention.output_lora_rank` | 1024 |
| `attention.output_group_count` | 8 |
| `attention.sliding_window` | 128 |
| `attention.indexer.head_count` | 64 |
| `attention.indexer.key_length` | 128 |
| `attention.indexer.top_k` | 512 |
| `attention.compress_ratios` | 43 values: `0, 0, 4, 128, 4, 128, ... , 4, 0` |
| `attention.compress_rope_freq_base` | 160000 |
| `expert_count` | 256 |
| `expert_used_count` | 6 |
| `expert_feed_forward_length` | 2048 |
| `expert_shared_count` | 1 |
| `expert_gating_func` | 4 |
| `expert_weights_scale` / `expert_weights_norm` | 1.5 / true |
| `swiglu_clamp_exp` | 10.0 on every layer |
| `hash_layer_count` | 3 |
| `hyper_connection.count` | 4 |
| `hyper_connection.sinkhorn_iterations` | 20 |
| `hyper_connection.epsilon` | 1e-6 |
| `attention.layer_norm_rms_epsilon` | 1e-6 |
| `rope.scaling` | yarn, factor 16, original context 65536, beta fast 32, beta slow 1 |
| `rope.dimension_count` / `rope.freq_base` | 64 / 10000 |
| `nextn_predict_layers` | 1 |
| `reap.layer.keep_count` | 160 on every layer |

## 3. V4 Flash: the tensors of `blk.0`

`blk.0` is a plain layer: no compressor, no indexer. It is one of the three hash
layers, so it routes by token id and carries no router bias.

| tensor | shape | type | role |
| --- | --- | --- | --- |
| `attn_norm.weight` | [4096] | F32 | RMS norm before attention |
| `attn_q_a.weight` | [4096, 1024] | Q8_0 | 4096 -> 1024 query down-projection |
| `attn_q_a_norm.weight` | [1024] | F32 | RMS norm on the query latent |
| `attn_q_b.weight` | [1024, 32768] | Q8_0 | 1024 -> 32768 = 64 heads x 512 |
| `attn_kv.weight` | [4096, 512] | Q8_0 | 4096 -> 512 shared key/value latent |
| `attn_kv_a_norm.weight` | [512] | F32 | RMS norm on the kv latent |
| `attn_sinks.weight` | [64] | F32 | one attention sink logit per head |
| `attn_output_a.weight` | [4096, 8192] | Q8_0 | 4096 -> 8192 = 8 groups x 1024 |
| `attn_output_b.weight` | [8192, 4096] | Q8_0 | 8192 -> 4096 output |
| `hc_attn_fn.weight` | [16384, 24] | F16 | hyper-connection mixer for attention |
| `hc_attn_base.weight` | [24] | F32 | mixer bias |
| `hc_attn_scale.weight` | [3] | F32 | mixer scale |
| `ffn_norm.weight` | [4096] | F32 | RMS norm before the FFN |
| `hc_ffn_fn.weight` | [16384, 24] | F16 | hyper-connection mixer for the FFN |
| `hc_ffn_base.weight` | [24] | F32 | mixer bias |
| `hc_ffn_scale.weight` | [3] | F32 | mixer scale |
| `ffn_gate_inp.weight` | [4096, 160] | F16 | router, 4096 -> 160 kept experts |
| `ffn_gate_tid2eid.weight` | [6, 129280] | I32 | token id -> 6 expert ids, hash layers only |
| `ffn_gate_exps.weight` | [4096, 2048, 160] | IQ2_XXS | per-expert gate, 4096 -> 2048 |
| `ffn_up_exps.weight` | [4096, 2048, 160] | IQ2_XXS | per-expert up, 4096 -> 2048 |
| `ffn_down_exps.weight` | [2048, 4096, 160] | Q2_K | per-expert down, 2048 -> 4096 |
| `ffn_gate_shexp.weight` | [4096, 2048] | Q8_0 | shared expert gate |
| `ffn_up_shexp.weight` | [4096, 2048] | Q8_0 | shared expert up |
| `ffn_down_shexp.weight` | [2048, 4096] | Q8_0 | shared expert down |

## 4. V4 Flash: the tensors of `blk.2`

`blk.2` is the first layer with a compressor, and it is an indexer source layer.
It carries the 24 tensors of `blk.0` plus these 10, 34 in all:

| tensor | shape | type | role |
| --- | --- | --- | --- |
| `attn_compressor_kv.weight` | [4096, 1024] | F16 | 4096 -> 1024 compressed kv |
| `attn_compressor_gate.weight` | [4096, 1024] | F16 | 4096 -> 1024 compressor gate |
| `attn_compressor_norm.weight` | [512] | F32 | norm on the compressed kv |
| `attn_compressor_ape.weight` | [1024, 4] | F16 | 4 absolute position rows of 1024 |
| `indexer_compressor_kv.weight` | [4096, 256] | F16 | 4096 -> 256 indexer key |
| `indexer_compressor_gate.weight` | [4096, 256] | F16 | 4096 -> 256 indexer gate |
| `indexer_compressor_norm.weight` | [128] | F32 | norm on the indexer key |
| `indexer_compressor_ape.weight` | [256, 4] | F16 | 4 position rows of 256 |
| `indexer.proj.weight` | [4096, 64] | F16 | 4096 -> 64 indexer query |
| `indexer.attn_q_b.weight` | [1024, 8192] | F16 | 1024 -> 8192 = 64 heads x 128 |

## 5. V4 Flash: which layer has what

Counts over the 43 layers, and the exact layer lists:

| tensor | layers | list |
| --- | --- | --- |
| the 23 tensors every layer has (all of `blk.0` except `ffn_gate_tid2eid`) | 43 | 0 to 42 |
| `ffn_gate_tid2eid.weight` | 3 | 0, 1, 2 |
| `exp_probs_b.bias` | 40 | 3 to 42 |
| `attn_compressor_*` (4 tensors) | 41 | 2 to 42 |
| `indexer_compressor_*`, `indexer.proj`, `indexer.attn_q_b` (6 tensors) | 21 | 2, 4, 6, ... 42 |

Non-block tensors: `token_embd.weight` [4096, 129280] F16, `output_norm.weight`
[4096] F32, `output.weight` [4096, 129280] Q8_0, and the head's own
hyper-connection triple `output_hc_fn.weight` [16384, 4] F16,
`output_hc_base.weight` [4] F32, `output_hc_scale.weight` [1] F32.

## 6. What the shapes say the block does

**Attention is MLA with a compressed KV.** The query goes 4096 -> 1024, is
normed, then 1024 -> 32768, which is 64 heads of 512. The key and value share
one 512-wide latent from `attn_kv`. The output is 4096 -> 8192 (8 groups of
1024) -> 4096. `attn_sinks` adds one sink logit per head, as in the existing MLA
path.

**Hyper-connections replace the plain residual.** Four streams of 4096 are
carried, so the mixer input is 16384 wide. `hc_*_fn` maps 16384 -> 24, then
`hc_*_base` is added and `hc_*_scale` applied, and 20 sinkhorn iterations turn
the 24 numbers into the mixing weights. 24 = 4 streams x 6 is **inferred**; the
exact split is in the runtime's `core_v41_*.c`. The head has the same mixer with
4 outputs instead of 24.

**Routing has two modes.** Layers 0 to 2 are hash layers: `ffn_gate_tid2eid`
maps the token id to 6 expert ids directly, and there is no router bias. Layers
3 to 42 use the router `ffn_gate_inp` plus the `exp_probs_b` bias, take the top
6, apply `sqrtsoftplus` (gating func 4), normalise, and scale by 1.5.

**The expert FFN is SwiGLU with a clamp.** Gate and up are 4096 -> 2048, the
activation is clamped at exp 10, and down is 2048 -> 4096. One shared expert of
the same width runs beside the routed ones.

**Sparse attention has two compressors.** `attn_compressor_*` builds a
compressed KV of 1024 per position group, with a gate, a norm and 4 absolute
position rows. `indexer_*` builds a 128-wide key and a 64-wide query, and picks
the top 512 positions. `compress_ratios` says how many positions each layer
folds into one: 4 or 128, with 0 meaning no compression. The sliding window is
128.

## 7. Open questions the runtime source must answer

1. The hyper-connection arithmetic: how the 24 numbers split into the 4x4
   mixing matrix, what the 3 scales multiply, and where the sinkhorn iterations
   sit.
2. The compressor arithmetic: what the gate multiplies, how the 4 `ape` rows are
   used, and how a ratio of 4 or 128 folds positions.
3. The indexer arithmetic: how `indexer.proj` (64 wide) and `indexer.attn_q_b`
   (8192 = 64 x 128) combine, and how top 512 is taken over compressed blocks.
4. Layer 42 carries a compressor but `compress_ratios[42]` is 0. Either the
   array is off by one or the last layer's compressor is unused.
5. `exp_probs_b.bias` is missing on the three hash layers. Confirm that the hash
   path has no bias at all.
6. The `swiglu_clamp_exp` value is 10.0 on every layer, so the clamp is uniform,
   but confirm whether it applies to the gate, the up, or both.

## 8. V4.1: the vq expert blob

V4.1 replaces the three per-expert tensors with one `blk.L.ffn_exps_vq.blob` per
layer, 2.22 GiB each, tensor type 42. The container is defined in the runtime's
`ds41_vq_fmt.h`:

```
layer blob:
  [u32 'DQVL'][u32 ver][u32 layer][u32 nexp]
  [nexp * 3 u64 payload offsets, 0 = absent]      <- slot table at byte 16
  [payloads ...]
slot 0 = gate (w1), slot 1 = up (w3), slot 2 = down (w2)
```

Version 2 payload:

```
[u32 'DQVQ'][u16 dim][u16 nc][u32 rows][u32 cols]
[codebook: nc * dim f16][gains: rows f16][index stream]
value = codebook[index][d] * gain[row]
index width = ceil(log2(nc)) bits, little-endian bit packing
```

Version 3 payload, which the V4.1 file carries:

```
[u32 'DQV3'][u16 dim][u16 nc][u32 rows][u32 cols]
[u32 flags][u32 mnb][u32 cb_off]
```

In v3 the codebook is hoisted to one per layer, placed right after the blob
header, and its entries are E4M3 rather than f16. The index is split into a
fixed 12-bit main stream plus a 1-bit plane. The runtime's measured example is
`dim 8, nc 8192, rows 2304, cols 5120, flags 3, mnb 12, cb_off 9232`, which is
the 13-bit build. This file is the 11-bit build, so its real values must be read
from the blob header before a decoder is written.

A decoder must therefore do four things: check the `DQVL` magic and the version
(2 or 3), read `nexp` and the slot table, read each payload header, and expand
`dim`-wide codebook rows with a per-row gain. The blob count in this file,
2,380,959,760 elements, is not a multiple of 256, which is why the GGUF reader
stops with "tensor element count not block aligned" before any of this runs.

## 9. V4.1: engram

Layers 1 and 14 carry `engram_wkv` (fp8, tensor type 44), `engram_q` and
`engram_k` [5120, 4], plus the global index tensors `engram.token_map` [129280]
I32, `engram.multipliers` [4, 2], `engram.primes` [8, 3, 2] and
`engram.offsets` [24, 2] I64.

The tables themselves are not in the file. The metadata points at two
safetensors shards, 101.5 GB each, read in place:

```
deepseek4.engram.0.table_path = /root/base/model-00047-of-00048.safetensors
deepseek4.engram.1.table_path = /root/base/model-00048-of-00048.safetensors
```

A row is 264 bytes: 256 bytes of fp8 plus an 8-byte scale, found by a rolling
4-gram hash. The runtime has `--v41-no-engram`, a diagnostic that drops the
contribution; its own docs say results from it do not represent the model.

## 10. Work order

1. This document. Done.
2. `src/gguf/arch_registry.cpp`: a `deepseek4` config branch that reads the keys
   in section 2, and a `deepseek4-dspark` branch for the draft head. Move the
   arch from `kNeeds` to `kSupported` only when the forward pass exists, because
   `tests/test_arch_registry.cpp` keeps the two tables disjoint.
3. `src/vm/engine.cpp`: `forward_deepseek4`, in this order: hyper-connection
   mixer, MLA attention with the sink, the two compressors and the indexer, the
   hash or router selection, the routed and shared expert FFN, then the head
   mixer. Sections 6 and 7 are the spec and its gaps.
4. Expert store: map `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` into the
   existing index and slot store. V4 needs no new reader.
5. V4.1 only: the vq decoder from section 8, then engram from section 9.
6. Gates: a synthetic GGUF case for the arch registry, a Python reference for
   the block (llama.cpp does not support `deepseek4`), and logits fingerprints
   in the style of `tests/test_logits_minicpm.cpp`.
