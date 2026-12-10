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
| `attention.compress_ratios` | 44 values for 43 layers: `0, 0, 4, 128, 4, 128, ... , 4, 0`, the last one the MTP block (7.4) |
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

`blk.0` is a plain layer: no compressor and no indexer appear in its list
(measured). It is one of the three hash layers, so it routes by token id
(**inferred** from the `ffn_gate_tid2eid` tensor) and carries no router bias
(measured: the list has no `exp_probs_b.bias`).

The name, shape and type of every row below are measured from the file. The role
column is inferred from those names and shapes, not read from the runtime source.

| tensor | shape | type | role (inferred) |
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
It has 34 tensors: the same 24 as `blk.0` plus 10 for the compressor and the
indexer. They are listed below in file order, which puts the expert tensors
first. As in section 3, the name, shape and type are measured and the role
column is inferred.

| tensor | shape | type | role (inferred) |
| --- | --- | --- | --- |
| `ffn_gate_tid2eid.weight` | [6, 129280] | I32 | token id -> 6 expert ids, hash layers only |
| `ffn_gate_exps.weight` | [4096, 2048, 160] | IQ2_XXS | per-expert gate, 4096 -> 2048 |
| `ffn_down_exps.weight` | [2048, 4096, 160] | Q2_K | per-expert down, 2048 -> 4096 |
| `ffn_up_exps.weight` | [4096, 2048, 160] | IQ2_XXS | per-expert up, 4096 -> 2048 |
| `attn_sinks.weight` | [64] | F32 | one attention sink logit per head |
| `attn_compressor_ape.weight` | [1024, 4] | F16 | slot bias on the gate scores: 4 slots x 1024 |
| `attn_compressor_norm.weight` | [512] | F32 | norm on the 512-wide pooled entry |
| `attn_compressor_gate.weight` | [4096, 1024] | F16 | 4096 -> 1024, gate scores for two series |
| `attn_compressor_kv.weight` | [4096, 1024] | F16 | 4096 -> 1024, two series of 512 (previous, current) |
| `indexer_compressor_ape.weight` | [256, 4] | F16 | slot bias on the gate scores: 4 slots x 256 |
| `indexer_compressor_norm.weight` | [128] | F32 | norm on the 128-wide index key |
| `indexer_compressor_gate.weight` | [4096, 256] | F16 | 4096 -> 256, gate scores for two series |
| `indexer_compressor_kv.weight` | [4096, 256] | F16 | 4096 -> 256, two series of 128 |
| `indexer.proj.weight` | [4096, 64] | F16 | 4096 -> 64 per-head score weights |
| `indexer.attn_q_b.weight` | [1024, 8192] | F16 | 1024 -> 8192 = 64 heads x 128 |
| `attn_kv_a_norm.weight` | [512] | F32 | RMS norm on the kv latent |
| `attn_q_a_norm.weight` | [1024] | F32 | RMS norm on the query latent |
| `attn_kv.weight` | [4096, 512] | Q8_0 | 4096 -> 512 shared key/value latent |
| `attn_output_a.weight` | [4096, 8192] | Q8_0 | 4096 -> 8192 = 8 groups x 1024 |
| `attn_output_b.weight` | [8192, 4096] | Q8_0 | 8192 -> 4096 output |
| `attn_q_a.weight` | [4096, 1024] | Q8_0 | 4096 -> 1024 query down-projection |
| `attn_q_b.weight` | [1024, 32768] | Q8_0 | 1024 -> 32768 = 64 heads x 512 |
| `attn_norm.weight` | [4096] | F32 | RMS norm before attention |
| `ffn_gate_inp.weight` | [4096, 160] | F16 | router, 4096 -> 160 kept experts |
| `ffn_gate_shexp.weight` | [4096, 2048] | Q8_0 | shared expert gate |
| `ffn_down_shexp.weight` | [2048, 4096] | Q8_0 | shared expert down |
| `ffn_up_shexp.weight` | [4096, 2048] | Q8_0 | shared expert up |
| `ffn_norm.weight` | [4096] | F32 | RMS norm before the FFN |
| `hc_attn_base.weight` | [24] | F32 | hyper-connection mixer bias |
| `hc_attn_fn.weight` | [16384, 24] | F16 | hyper-connection mixer for attention |
| `hc_attn_scale.weight` | [3] | F32 | hyper-connection mixer scale |
| `hc_ffn_base.weight` | [24] | F32 | hyper-connection mixer bias |
| `hc_ffn_fn.weight` | [16384, 24] | F16 | hyper-connection mixer for the FFN |
| `hc_ffn_scale.weight` | [3] | F32 | hyper-connection mixer scale |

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
carried, so the mixer input is 16384 wide. A weightless RMS factor scales that
row, `hc_*_fn` maps 16384 -> 24, and each of the three groups then gets its own
`hc_*_scale` and `hc_*_base`. Measured from the runtime: 24 = 2 x 4 + 4 x 4,
which is four `pre` values, four `post` values and a 4 x 4 `comb` matrix, and a
sinkhorn pass makes `comb` doubly stochastic (7.1). The head has only the 4
`pre` outputs.

**Routing has two modes.** Layers 0 to 2 are hash layers: `ffn_gate_tid2eid`
maps the token id to 6 expert ids directly, and the layer stores no router bias.
Its weights still come from the router, read at those six ids (7.5). Layers 3 to
42 use the router `ffn_gate_inp` plus the `exp_probs_b` bias, take the top 6,
apply `sqrtsoftplus` (gating func 4), normalise, and scale by 1.5.

**The expert FFN is SwiGLU with a clamp.** Gate and up are 4096 -> 2048. The
gate is clamped above at 10 and the up is clamped to plus and minus 10, then
`silu(gate) * up` forms the product (7.6). Down is 2048 -> 4096. One shared
expert of the same width runs beside the routed ones and clamps the same way.

**Sparse attention alternates two layer types.** Every layer keeps a 128-token
window. Even layers 2 to 42 are CSA: the compressor projects each token to two
512-wide series, one for the previous block and one for the current block, and
pools four positions into a single 512-wide entry, so its projection is 1024
wide but what it stores is 512. `indexer_*` then picks the best 512 of those
entries with a 64-head, 128-wide score. Odd layers 3 to 41 are HCA: their
compressor projects one series, folds 128 tokens into one 512-wide entry, and the
layer reads every entry, so it carries no indexer tensors at all.
`compress_ratios` gives the ratio per layer, and 0 (layers 0 and 1) means window
only. Sections 7.2 and 7.3 give the arithmetic and the full layer map.

## 7. The six questions, answered from the runtime source

The source is the `ds4` engine at `github.com/Baekpica/ds4-dfm-rs`: the forward
driver `ds4_ds41_forward.inc`, the kernels under `cuda/` and the V4 code in
`ds4.c`. That engine builds one model at a time and the build I read is V4.1
(40 layers, 5120 wide), so every answer below is for V4.1 unless a line says
otherwise. Where the V4 file's shapes differ, the difference is stated and the
part that stays open is marked.

### 7.1 Hyper-connection arithmetic  (answered)

Measured from `cuda/ds41_hc.cuh`, whose header names the official
`hc_mixes` / `hc_split_sinkhorn` / `hc_pre` / `hc_post` as the ground truth.

Take the four residual lanes as `hc[4][4096]`, so `flat` is 16384 wide, and
`mix_hc = 2*hc + hc*hc = 24`.

1. Weightless RMS over the whole row: `inv = 1 / sqrt(mean(flat^2) + rms_eps)`.
   No weight tensor is used.
2. `mix = (flat @ hc_fn.T) * inv`. `hc_fn` is [16384, 24]. The RMS factor is
   applied after the product, and it is a multiply, not a divide per element.
3. Split with `scale` [3] and `base` [24], indices j and k from 0 to 3:
   ```
   pre[k]       = sigmoid(mix[k]     * scale[0] + base[k])   + hc_eps
   post[k]      = 2 * sigmoid(mix[4+k] * scale[1] + base[4+k])
   comb[j][k]   = mix[8 + 4j + k] * scale[2] + base[8 + 4j + k]
   ```
   So the 24 numbers are 4 `pre`, 4 `post` and 16 `comb`. The guess "4 streams
   x 6" was wrong.
4. `comb` starts as a softmax over each row, plus `hc_eps`. Then it is divided by
   (sum over j + `hc_eps`). Then 19 rounds of (divide by row sum + eps, divide by
   column sum + eps). With 20 iterations in the file that is 20 column passes
   and 19 row passes, and every divide carries its own epsilon.
5. Mix down: `x[d] = bf16(sum_k pre[k] * hc[k][d])`, then the layer norm:
   `xn[d] = bf16(norm_w[d] * x[d] * inv2)`, where `inv2` is the RMS of `x`.
6. Mix up: `out[k][d] = bf16(post[k] * y[d] + sum_j comb[j][k] * hc[j][d])`.

The order is measured and is easy to get wrong: the `pre` that mixes down is the
**previous** hyper-connection's, never the one just computed. A half block
computes its own `pre`, `post` and `comb`, mixes down with the incoming `pre`,
runs attention or the MoE, then mixes up. It passes its own `pre` to the next
half, and the last layer's `ffn` half passes its `pre` to the head. The engine
warns that using the fresh `pre` instead does not fail, it only shifts every
layer's coefficients by one and still looks plausible.

The head uses `hc_head_fn` [16384, 4], `hc_head_base` [4] and a one-value
`hc_head_scale`: only `pre`, with no `post` and no `comb`.

### 7.2 The compressed KV  (answered)

Measured from the `Compressor` step in `ds4_ds41_forward.inc` and from
`cuda/ds41_attn.cuh`. The input is the layer input `xn`, not the attention
output.

- ratio 0: no compressor runs. The layer attends to its 128-token window only.
- ratio 1: `latent = rms_norm(kv_proj(x))`. No gate and no pooling.
- ratio r above 1: keep tokens until a group of r is complete. For each channel
  d, `w[t] = softmax over the r tokens of sc[t][d]`, and
  `pooled[d] = bf16(sum_t w[t] * kv[t][d])`. The softmax runs over the group and
  per channel; it is not one weight per token. Then
  `latent = rms_norm(pooled)` with `attn_compressor_norm`.
- The group takes the position of its first token. RoPE runs on the latent at
  that position with `scale = ratio`. The whole compressing layer, its window
  keys included, uses `compress_rope_freq_base` (160000) with the YaRN settings;
  only the window-only layers use the 10000 base.
- A layer that is also an index source builds the index key from the same
  latent: `k = rms_norm(indexer.wk @ latent)` (512 -> 128), RoPE at the same
  position and scale, then fp4.

The V4 file adds one twist: at ratio 4 the pooling reads two blocks. Three
published implementations settle both of this section's questions, and the file's
shapes match them tensor for tensor: HuggingFace `DeepseekV4Compressor` in
`modular_deepseek_v4.py`, vLLM `models/deepseek_v4/compressor.py`, and llama.cpp
`src/models/deepseek4.cpp`.

**The two halves are a series pair, not key and value.** The projection is
`(1 + overlap) * head_dim` wide, and `overlap` is 1 only at ratio 4. Its first
half is series `a`, its second half is series `b`:

| layer kind | ratio | kv / gate | `ape` | norm |
| --- | --- | --- | --- | --- |
| CSA, even 2 to 42 | 4 | 4096 -> 1024 | [1024, 4] | 512 |
| HCA, odd 3 to 41 | 128 | 4096 -> 512 | [512, 128] | 512 |
| indexer compressor, even only | 4 | 4096 -> 256 | [256, 4] | 128 |

At ratio 4 an entry pools eight slots: slots 0 to 3 take series `a`, which is dims
0 to 511, of the **previous** block; slots 4 to 7 take series `b`, dims 512 to
1023, of the **current** block. The pooled entry is 512 wide, and that is the
whole reason the norm is 512: it normalises the entry after the pooling, and 512
is the model's `head_dim`. It does not sit on half of the projection, and there is
no separate key and value series anywhere here.

The order is fixed, not guessed. HuggingFace reads it as
`kv.chunk(2, dim=-1)` and keeps `kv_a` for the earlier slots and `kv_b` for the
later ones. llama.cpp builds the same [1024] width from `coff = ratio == 4 ? 2 : 1`
and creates `attn_comp_wkv` as `{n_embd, coff * n_embd_head}`. The V4 file's
[4096, 1024] matches that shape, so the converted rows are in this order.

**How `ape` is used.** It is a learned bias on the **gate scores**, never on the
values: the score gets `+ ape[slot]` before the split, and only then does the
softmax run. At ratio 4 each row of the table is 1024 wide because the same row
biases both sides: its first half goes to that slot of the previous block, its
second half to that slot of the current block. At ratio 128 the table is
[128, 512] and each row applies as it is. A block with no predecessor has its `a`
slots masked to minus infinity, so they take no weight. llama.cpp's loader asks
for `{coff * n_embd_head, ratio}`, which is the file's [1024, 4] in its own order.

The order after the pooling is measurably the same in both references: pool, then
`RMSNorm(512)`, then RoPE on the 64 rotary dims at the block's first position.

### 7.3 The indexer  (answered)

Measured from the index source step in `ds4_ds41_forward.inc` and
`cuda/ds41_indexer.cuh`.

- `q = indexer.attn_q_b @ q_lora_norm(x)`, which is 64 heads of 128 (8192 wide,
  the same in V4), then RoPE, then a fake fp4 quantisation with block 32.
- `w = round_bf16(indexer.proj @ x)`, 64 values, scaled by
  `1/sqrt(128) / sqrt(64)`, one weight per head.
- The score of a compressed group for one query is the sum over heads of
  `w[h] * max(q[h] . k[h], 0)`. The clamp at zero is applied before the sum, and
  the two 1/sqrt factors are folded into `w`.
- A query sees only the groups that end at or before it, and takes the
  `min(512, visible groups)` best. That is `indexer.top_k` = 512.
- V4.1 only: the candidate-source layer first keeps 2048 blocks of 8 groups, and
  later index sources score only that list. The V4 file has no
  `candidate_*` metadata key, so V4 has no block stage (**inferred** from the
  absence).
- In V4.1 the keys are not always this layer's: a Reindex or Reuse layer reads
  the cache of its source layer. V4 does not do this (7.3.1).

#### 7.3.1 The V4 layer-to-source map

V4 has no `*_source_layers` metadata key (68 keys, none match), so the map comes
from the tensor presence and the layer schedule. Both agree, and the answer is
that **no V4 layer reads another layer's compressed KV or index keys**:

| layers | ratio | type | compressed KV | index keys | what it reads |
| --- | --- | --- | --- | --- | --- |
| 0, 1 | 0 | window only | none | none | the 128-token window |
| 2, 4, ..., 42 (21) | 4 | CSA | its own, 4:1, overlapping | its own, 128 wide | window + its own top 512 |
| 3, 5, ..., 41 (20) | 128 | HCA | its own, 128:1 | none | window + every own entry |

So the source of layer L is L for all 41 compressing layers, and there is no
source for layers 0 and 1.

**Measured, from the tensors:** all 41 layers 2 to 42 carry `attn_compressor_kv`,
`_gate`, `_norm` and `_ape`. Only the 21 even ones carry `indexer.proj`,
`indexer.attn_q_b` and `indexer_compressor_*`, and the odd ones carry none of
them, so an HCA layer cannot score or store index keys and reads every entry of
its own cache.

**Published, from the V4 config and code:** `config.json` has no source lists at
all; those keys arrive with V4.1. `compress_ratios` alternates 4 and 128 from
layer 2, which fixes the type per layer, and the reference code builds a
`Compressor` of that ratio in every compressing layer, with `indexer = None` on
the HCA ones.

The MTP block is not in this file and has ratio 0, so it would be window-only too.

V4.1 is where sharing starts, with its two source lists. A port must not carry
that machinery into V4: here every compressing layer owns both caches.

### 7.4 Layer 42  (answered)

`compress_ratios` in the V4 file has **44** entries for 43 layers:
`[0, 0, 4, 128, 4, 128, ... , 4, 128, 4, 0]`. The ratio of layer `il` is
`ratios[il]`, so layer 42 is 4 and it compresses. The 44th entry is not a spare:
it is the MTP block's ratio, and it is 0, so that block is window-only. That
matches the V4 config, whose `num_nextn_predict_layers` is 1, and which also
gives the MTP block ratio 0.

The runtime reads the same way: `ds4_layer_compress_ratio(il)` returns
`ratios[il]`, and it treats a KV source layer with ratio 0 as an error, so ratio
0 means "window only" and never "no ratio".

### 7.5 The hash layers have no bias  (answered)

Measured in `ds4.c` (`layer_hash_selected_experts`,
`layer_hash_router_weights_one`) and in the V4 file.

- The ids come straight from the table: `sel[i] = ffn_gate_tid2eid[token][i]`,
  six entries, I32.
- The weights still come from the router:
  `probs = sqrt(softplus(ffn_gate_inp @ x))`, read at the six selected ids,
  divided by their sum (with a 6.1e-5 floor) and multiplied by
  `expert_weights_scale`, which is 1.5 in the V4 file. The softplus uses the
  torch threshold 20: `z` above 20 is returned as `z`.
- The bias only moves the score used to **select** experts: the router takes
  `topk(probs + bias)`, and the weight is `probs` alone. A hash layer does not
  select, so it needs no bias. Its absence on layers 0 to 2 is correct and not a
  missing tensor.

### 7.6 The SwiGLU clamp hits both inputs, differently  (answered)

Measured in the SwiGLU kernel header and entry in `cuda/ds41_router.cuh`, and
the same in the reference `DeepseekV41SwiGLU`:

```
up   = clamp(up, -limit, +limit)   # both directions
gate = min(gate, limit)            # upper side only
h    = bf16(silu(gate) * up)
```

The limit is `deepseek4.swiglu_clamp_exp`, a per-layer float array. In the V4
file it has 43 entries and all of them are 10.0. The runtime refuses an array
shorter than the layer count and compares every entry with one constant, so a
port may treat the clamp as uniform for this file, but it must still read the
array. The clamp applies to the routed experts and to the shared expert both.

## 8. V4.1: the vq expert blob

V4.1 replaces the three per-expert tensors with one `blk.L.ffn_exps_vq.blob` per
layer, 2.22 GiB each, tensor type 42. The container is defined in the runtime's
`ds41_vq_fmt.h`. Every value below was read from this file, not copied from the
runtime's example.

**This file has no `flags`, `mnb` or `cb_off` field.** They belong to the version
3 payload. A reader that looks for them in version 2 gets codebook bytes as
numbers (see 8.2), so do not read them at all.

### 8.1 Container

```
layer blob:
  [u32 'DQVL'][u32 ver][u32 layer][u32 nexp]
  [nexp * 3 u64 payload offsets, 0 = absent]      <- slot table at byte 16
  [payloads ...]
slot 0 = gate (w1), slot 1 = up (w3), slot 2 = down (w2)
```

Measured on `blk.0` and on `blk.14`: magic `DQVL`, **version 2**, layer 0 and
14, `nexp` 384. The slot table is 384 x 3 u64 = 9,216 bytes, so it ends at byte
9,232 and the first payload starts there. The first six offsets are 9,232,
2,074,152, 4,139,072, 6,209,624, 8,274,544 and 10,339,464.

### 8.2 Payload, version 2 (`DQVQ`)

```
[u32 'DQVQ'][u16 dim][u16 nc][u32 rows][u32 cols]
[codebook: nc * dim f16]
[gains: rows f16]
[index stream: rows * cols / dim indices, ceil(log2(nc)) bits each, LE]
value = codebook[index][d] * gain[row]
```

Measured on `blk.0` and on `blk.14`. Both carry the same geometry, so one
table covers both.

| field | gate (slot 0) | up (slot 1) | down (slot 2) |
| --- | --- | --- | --- |
| magic | `DQVQ` | `DQVQ` | `DQVQ` |
| dim | 8 | 8 | 8 |
| nc | 2048 | 2048 | 2048 |
| rows | 2304 | 2304 | 5120 |
| cols | 5120 | 5120 | 2304 |
| codebook bytes | 32,768 | 32,768 | 32,768 |
| gain bytes | 4,608 | 4,608 | 10,240 |
| indices | 1,474,560 | 1,474,560 | 1,474,560 |
| index bytes at 11 bits | 2,027,520 | 2,027,520 | 2,027,520 |
| payload bytes | 2,064,920 | 2,064,920 | 2,070,552 |

In hex, the payload header of both layers reads `dim` 0x0008, `nc` 0x0800,
`rows` 0x0900 (gate, up) or 0x1400 (down), and `cols` 0x1400 (gate, up) or
0x0900 (down).

**This file has no `flags`, `mnb` or `cb_off` field.** Those three belong to the
version 3 payload. A version 2 header is 16 bytes, so the codebook starts at
byte 16. Reading a version 3 header anyway yields codebook bytes as integers:

| layer | bytes 16 to 28 read as flags, mnb, cb_off |
| --- | --- |
| `blk.0` | 3048879208, 3007493436, 3180772235 |
| `blk.14` | 3146955047, 2922165714, 1016281312 |

Those numbers are not usable. They are the first 12 bytes of the codebook: for
`blk.0` the six f16 values 0.2754, -0.3579, -0.3271, -0.2268, -0.9429, -1.3965,
and for `blk.14` -0.6440, -0.9463, -0.3638, -0.0964, 0.6094, 1.1436. A decoder
for this file must stop the header at 16 bytes.

The codebook holds 2048 vectors of 8 f16 values. The first four gains of
`blk.0` slot 0 are 0.0206, 0.0253, 0.0216 and 0.0207.

Each payload is 8 bytes longer than its fields: 16 + 32,768 + 4,608 + 2,027,520
= 2,064,912, and the stride is 2,064,920. The last 8 bytes are zero. Treat them
as padding.

### 8.3 Index packing

`nc` is 2048, so one index is 11 bits. The stream is little-endian bit packing
with no per-row reset: index `i` starts at bit `i * 11`, and a 3-byte window
read at byte `i * 11 / 8`, shifted right by `i * 11 % 8` and masked to 11 bits,
gives the value. The runtime's reference decoder does exactly this, and it takes
the width from `nc` rather than from a constant. 1,474,560 indices x 11 bits =
2,027,520 bytes.

### 8.4 The whole blob

`blk.0` is 2,380,959,776 bytes: 9,232 of header and slot table, then 384
experts x (2 x 2,064,920 + 2,070,552) = 2,380,950,528, then 16 bytes of tail
padding to a 32-byte boundary. 11 bits per weight is 1.375, which matches the
1.39 bits per weight the model card claims.

### 8.5 Version 3

The format also has a version 3 (`DQV3`), which the 13-bit build uses: the
codebook moves to one per layer in E4M3 right after the blob header, and the
index splits into a 12-bit main stream plus a 1-bit plane. This file does not
use it. A decoder must still check the version and refuse an unknown one,
because a wrong version decodes to fake weights with no error.

### 8.6 What a decoder must do

1. Check `DQVL` and the version, 2 or 3.
2. Read `nexp` and the slot table at byte 16.
3. For each of the three slots, read the payload header, the codebook and the
   gains.
4. Expand each row as `codebook[index][d] * gain[row]`.
5. Refuse a blob whose `nexp` is not 384 or whose `dim` is not 8, instead of
   reading past the end.

The blob's element count, 2,380,959,760, is not a multiple of 256, which is why
the GGUF reader stops with "tensor element count not block aligned" before any
of this runs.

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

Two phases. V4 comes first, because it needs no new container and no engram.
V4.1 reuses the same block and adds the vq decoder and engram.

### Phase A: V4 Flash

A1. This document. Done.
A2. `src/gguf/arch_registry.cpp`: a `deepseek4` config branch that reads the keys
    in section 2. Leave the arch in `kNeeds` until A5 lands, because
    `tests/test_arch_registry.cpp` keeps the two tables disjoint.
A3. `src/vm/engine.cpp`: `forward_deepseek4`, in this order: hyper-connection
    mixer, MLA attention with the sink, the two compressors and the indexer, the
    hash or router selection, the routed and shared expert FFN, then the head
    mixer. Sections 6 and 7 are the spec and its gaps.
A4. Expert store: map `ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps` into the
    existing index and slot store. V4 needs no new reader.
A5. Gates: a synthetic GGUF case for the arch registry, a Python reference for
    the block (llama.cpp does not support `deepseek4`), and logits fingerprints
    in the style of `tests/test_logits_minicpm.cpp`.
A6. Move `deepseek4` from `kNeeds` to `kSupported`.

### Phase B: V4.1 Flash

B1. The vq decoder from section 8, with its own test that decodes one payload
    and compares it against the runtime's oracle.
B2. Bind `blk.L.ffn_exps_vq.blob` as the expert source for the same block.
B3. Engram from section 9, or a no-engram diagnostic first, as the runtime does.
B4. The `deepseek4-dspark` draft head, after the main model runs.
