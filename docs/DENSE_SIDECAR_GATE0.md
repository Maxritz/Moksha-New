# Dense sidecar Gate 0 probe

This is an opt-in, no-model-change diagnostic for the **dense SwiGLU FFN down projection**. It samples the actual input vector after the FFN activation and optional FFN sub-norm/Hadamard transform, compares magnitude-threshold masks against the ordinary dense projection output, and estimates how many complete 256-input panels could be omitted by a Q4_K column-panel layout.

It does not change ordinary inference when the probe flag is absent. The probe deliberately re-runs each sampled down projection five times with 10%, 20%, 30%, 40%, and 50% magnitude thresholds. The resulting run is diagnostic and its throughput numbers are invalid. It currently measures per-projection output error, not cumulative model-output drift, task quality, or activation inputs to attention/QKV/up/gate projections.

## Build and run

```sh
make -j2 moksha_bench
mkdir -p runs
./moksha_bench --model /path/to/dense-model.gguf \
  --prompt 'Write a short Python function that reverses a list.' \
  --steps 8 --threads 2 \
  --dense-probe runs/code.csv --dense-probe-every 1
```

Repeat with distinct prompts and output paths for instruction, code, math, long-context, and early-generation cases. `--ctx-tokens N` repeats the encoded prompt to make a long prefill probe; it is a synthetic repeated-token context, not a natural long-context evaluation. `--dense-probe-every N` limits sampled token positions (position 0 is included).

## CSV fields

- `position`, `phase`, `layer`, `weight_type`, `ffn_width`: sample identity.
- `exact_zero_fraction`, `mean_abs`, `p50_abs`, `p90_abs`, `p99_abs`: activation distribution before added masking.
- `target_sparsity`, `threshold`, `measured_sparsity`: requested magnitude cutoff and observed zeros (existing zeros plus newly masked values; ties can make observed sparsity differ from the target).
- `retained_l1_fraction`: fraction of input L1 mass retained after thresholding.
- `active_256_panel_fraction`: fraction of contiguous 256-coordinate input panels with any active value.
- `estimated_q4k_weight_skip_fraction`: `1 - active_256_panel_fraction` for Q4_K, otherwise zero. This is an optimistic payload estimate, not observed I/O; the existing row-major layout still reads those blocks.
- `masked_output_relative_l2`: L2 difference of the masked down-projection output divided by the dense output L2 norm, computed with the same runtime kernel and weights.

## Interpretation

A nonzero `estimated_q4k_weight_skip_fraction` is only a layout-feasibility hint: ordinary GGUF Q4_K cannot skip these input panels without a panel-aligned payload and matching kernel. Small per-layer output error is not a model-quality guarantee. Use multiple prompts, compare threshold budgets, then perform sequence-level logit/generation and task evaluation before considering any approximate inference mode.
