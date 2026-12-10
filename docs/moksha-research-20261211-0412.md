# Research notes: ternary formats, family graphs, CPU reference numbers

Collected 2026-12-11 for the MOKSHA engine. Every claim has a source. Items the
sources do not settle are marked **unconfirmed**.

## 1. PrismML ternary (Bonsai 2 / 2.5)

### 1.1 Fold metadata

`prism.hadamard.*` in the GGUF: `version`, `block_size` (1024),
`transform = normalized-sylvester-walsh-hadamard`, `axis = input-last-dimension`,
`sign_mode = explicit`, `weight_names` (401 names), `sign_widths`
(`[5120, 6144, 17408]`), `sign_values` (28672 entries of +-1),
`inverse_weight_names` (`token_embd.weight`), `gdn_v_grouped`.

Order of operations in the reference graph (`build_hadamard_input`):
**permute (if gdn_v_grouped), then signs, then Hadamard**, then the matmul.
So the effective function is `y = W' * (H * (s * P * x))`.

### 1.2 `gdn_v_grouped` (the Bonsai 2 blocker)

It is a layout flag, not an op. It applies to `.ssm_out.` tensors only.

- Geometry: `n_v = ssm_dt_rank` (48), `n_k = ssm_n_group` (16),
  `hd = ne[0] / n_v` (6144/48 = 128), `rep = n_v / n_k` (3).
- The activation is reshaped `[hd, n_k, rep]` and permuted to `[hd, rep, n_k]`.
- Index form: output `j = h + hd*(r + rep*k)` reads input `h + hd*(k + nk*r)`.
- Head form: grouped head `t = k*rep + r` reads tiled head `r*nk + k`.
- 6144 = 6 blocks of 1024, so the permutation never straddles a Hadamard block.

Sources: llama.cpp issue #29058 (quotes the fork code and the converter),
`src/llama-graph.cpp` `build_hadamard_input`, RustingStrata `config.rs`
(with a unit test: `ssm_out_perm(8, 2, 4) == [0,1,4,5,2,3,6,7]`),
colibri `cuda_hadamard.cuh`, openbonsai `docs/formats.md`, PR #29600.

### 1.3 PQ2_0, ggml type 142

- 128 values per block, 34 bytes: `fp16 d` + `qs[32]` (2 bits per weight).
- Dequant: `q = (qs[j/4] >> ((j%4)*2)) & 3`, `y = (q - 1) * d`.
  Codes: 0 = -1, 1 = 0, 2 = +1, 3 = +2 (the +2 code is dead for ternary).
- `LLAMA_FTYPE_MOSTLY_PQ2_0 = 141`; `PTQ1_0 = 143` (28 B, base-3 packing).
- Upstream ships only a reference kernel: ~0.4 tok/s for the 27B on 16 threads.

Sources: PR #29077, issue #29058, `ggml-common.h` / `ggml-quants.c` in the fork.

### 1.4 MTP / NextN draft head

- One extra block after the trunk: `qwen35.block_count = 65`,
  `nextn_predict_layers = 1`, stored **plain** (Q4_0 beside the ternary trunk).
- 15 tensors: `blk.N.nextn.eh_proj.weight` `{2*n_embd, n_embd}`,
  `enorm`, `hnorm`, optional `embed_tokens`, optional `shared_head_head`,
  optional `shared_head_norm`, plus the ordinary block tensors.
- Inert without drafting: the `-mtp` file behaves like the plain file.
- Defaults: CUDA/ROCm on (`n_max 3`, `p_min 0.1`, 1.5-1.8x), Metal on (1.1x),
  Vulkan/CPU off.

Sources: `SPECULATIVE.md`, `src/models/qwen35.cpp` `load_block_mtp`,
HF `leok7v/Ternary-Bonsai-2.5-27B-gguf`, docs.prismml.com.

### 1.5 Engram / per-layer embedding (DeepSeek 4.1, Qwen4)

- GGUF form: one fused tensor `per_layer_token_embd.weight` (all engram layers
  back to back) plus `{arch}.ple.*` keys: `layers`, `ngram_size`,
  `heads_per_ngram`, `conv_kernel`, `layer_multipliers`, `head_offsets`,
  `head_vocab_sizes`, `eos_token_id`, `image_token_id`, and
  `{arch}.engram.pad_token_id`, `{arch}.engram.token_map`.
- Lookup: n-gram hash with one set of constants per engram layer; a token map
  compresses token ids; `head_offsets` is the running sum of `head_vocab_sizes`.
  An n-gram at position p needs the token ids at p-1..p-3.
- `head_offsets` / `head_vocab_sizes` must have exactly
  `(ngram_size - 1) * heads_per_ngram` entries.
- The standalone table can be swapped with `--ple` in llama.cpp b12233+.
- **Unconfirmed:** no PrismML prose spec for "engram". Three incompatible
  third-party layouts exist (`engram.*`, `ple.*`, a `.v41rows` sidecar with
  magic `V41ENGR1`). The local `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` is a
  custom container (magic `0x00384A30`, version 1, name field `DeepSeek`), not
  any of the documented forms.

Sources: `gguf-py/gguf/constants.py`, `conversion/deepseek41.py`,
`src/models/deepseek41.cpp`, unsloth Qwen4 engram README, vLLM engram docs.

## 2. Family graph requirements (to lift the refusals)

### granite (Granite 4.1 3B)

- Tensors: `token_embd`, `output_norm`, optional `output` (tied 3B), per layer
  `attn_norm`, separate `attn_q/k/v`, `attn_output`, `ffn_norm`,
  `ffn_gate/up/down`. No QK-norm, no attention bias.
- Scales: `h = E[token] * 12`; attention score scale `0.015625` (replaces
  `1/sqrt(64)`); `h = r + 0.22 * branch` for both sub-layers;
  `logits = logits / 10` **after** the head.
- RoPE: `LLAMA_ROPE_TYPE_NORM` (consecutive pairs), and the converter permutes
  q/k rows (`LlamaModel.undo_permute`), so the GGUF rows are interleaved.
- Diagnostic: position 0 is RoPE-invariant. A match at pos 0 and divergence
  later points at the pairing; a mismatch at pos 0 points at the scales.

### phi3 / Phi-4

- `blk.N.attn_qkv.weight` `{n_embd, n_embd_q + n_embd_k + n_embd_v}` and
  `attn_qkv.bias`; rows are `[Q | K | V]` contiguous blocks.
- `ffn_up` holds gate and up fused (`{n_embd, 2*n_ff}`), SwiGLU.
- Q is scaled by `1/sqrt(head_dim)` and the attention call uses `kq_scale = 1`.
- RoPE: NEOX (half-offset pairs), partial rotary
  (`rope.dimension_count = int(partial_rotary_factor * n_embd) / n_head`),
  LongRoPE factors for the 128k variants.

### starcoder2

- Non-gated MLP: `down(gelu_tanh(up(x)))`, `LLM_FFN_GELU` + `LLM_FFN_SEQ`.
- **LayerNorm**, not RMSNorm, on attn/ffn/final.
- Biases on every projection and norm; `output.weight` optional (tied).
- RoPE: NEOX, full rotary.

### gemma3

- Per-head `attn_q_norm` / `attn_k_norm` (RMSNorm before RoPE).
- Sandwich norms: `post_attention_norm`, `post_ffw_norm`.
- Sliding window: `gemma3.attention.sliding_window` and
  `...sliding_window_pattern`; default period 6 = 5 local + 1 global;
  `rope.freq_base_swa` for the local layers.
- `final_logit_softcapping`: `tanh(logits / c) * c`.
- Embedding is multiplied by `sqrt(n_embd)`; the converter bakes the Gemma
  `(1 + w)` norm convention into the GGUF, so the runtime uses plain `x * w`.
- RoPE: NEOX.

## 3. CPU reference numbers (llama.cpp class engines)

| model | quant | CPU | threads | decode tok/s | prefill tok/s | source |
|---|---|---|---|---|---|---|
| Bonsai-27B 1-bit | Q1_0 | Ryzen 5 5600 | 6 | 6.25 | 7.91 | bigiron.cc |
| Bonsai-27B, Prism fork | Q1_0 | Ryzen 5 5600 | 6 | 6.71 | 13.19 | bigiron.cc |
| Ternary Bonsai-2 27B | PQ2_0 | i7-13620H | 16 | 4.2 | 16 | Prism issue #196 |
| Ternary-Bonsai-2 27B | PQ2_0 | Xeon 2.2 GHz | 2 | 0.92 | 2.13 | HF discussion #51 |
| Bonsai 2 27B | PQ2_0 | 4-core NAS | 4 | 1.5 | - | masteryoda007 |
| Hy-MT2-1.8B | Q4_K_M | Ryzen 7 5800X | 8 | 31.6 | 246 | HyMT2Sharp |
| Hy-MT2-1.8B | Q8_0 | Ryzen 7 5800X | 8 | 19.1 | 131 | HyMT2Sharp |
| Llama-3.2-3B | Q4_K_M | Ryzen 9 3900X | 12 | 13.4 | 173 | frink |
| Qwen3-4B | Q4_K_M | Ryzen 5 5600 | 6 | 13.2 | 71.5 | bigiron.cc |
| Llama-3.1-8B | Q4_K_M | Ryzen 9 5950X | 16 | 10.5 | 100 | llamafile #450 |
| Qwen3-8B | Q4_K_M | Ryzen 9 5950X | 16 | 9.74 | 91.5 | NoLlama |
| Llama-3.1-8B | Q8_0 | Ryzen 9 5950X | 16 | 6.23 | 70.4 | llamafile #450 |
| Qwen2.5-14B | Q4_K_M | Ryzen 7 5800X | 8 | 5.5 | 65 | specpicks (secondary) |
| Codestral-22B | Q4_K_M | Ryzen 9 5950X | 16 | 3.75 | 32.5 | llamafile #450 |
| Qwen3.8-27B | Q4_K_M | Ryzen 9 5950X | 16 | 2.4 | 27 | NoLlama |
| Qwen2.5-32B | Q4_K_M | Ryzen 7 5800X | 8 | 2.2 | 28 | specpicks (secondary) |
| Qwen2.5-Coder-32B | Q8_0 | Ryzen 5 5600X | 6 | 1.31 | 7.97 | llamafile #450 |
| Mixtral-8x7B (12.9B active) | Q4_K_M | Ryzen 9 5950X | 16 | 6.23 | 58.3 | llamafile #450 |

Bandwidth rule: `tok/s ceiling = effective_read_GB/s / bytes_per_token`.
Zen 3 dual-channel DDR4 effective read bandwidth is 40-47 GB/s (two
independent 5950X sources land at 43-47). Prefill does not follow this rule;
it is compute-bound.

## 4. What this means for MOKSHA

- Bonsai Q1_0 decode at 5.4 tok/s is inside the published 4.2-6.7 band.
- Bonsai prefill at 6.07 tok/s is below the published 7.91 and 16, so prefill
  is the measured gap, not decode.
- Llama-3.2-1B q4_0 at 47.5 / 42.5 tok/s is at or above the 1-3B reference band.
- The `_vk` files are a tile-swizzled layout, not a GGUF variant; reading them
  needs tiled GEMV kernels.
