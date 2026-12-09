#!/usr/bin/env python3
"""Compare a MOKSHA_LAYER_DUMP against a llama-eval-callback log, layer by layer.

The engine's probe writes one line per node:

    pos 0 L 3 l_out   n 2048 mean -0.000178 std 0.034110 min -0.323094 max 0.455117 | ...
         | +0.026232 -0.015914 +0.023334 ... +0.069351 -0.027207 -0.011946

llama.cpp's llama-eval-callback prints, per graph node, a name, the shape and
`sum =`, plus the first and last three values at six decimals (four for some
builds, which clamps the resolution of the edge columns here). This script joins
the two on `l_out-<layer>` and prints, per layer, the relative difference of the
sum and the edge deltas, so the first layer that leaves quantisation noise is
visible instead of inferred.

Why the sum alone is not enough: every one of these vectors is heavily cancelled
(a sum near zero from elements of magnitude 1e-2), so a permuted vector sums the
same and a 7% element error can move the sum by 2.5x. The edge columns catch a
wrong element order; the sum catches a gross scale error.

Usage:
    MOKSHA_LAYER_DUMP=dump.txt MOKSHA_LAYER_DUMP_N=40 MOKSHA_LAYER_DUMP_POS=1 \\
        ./build-cmake/moksha_cli --model M.gguf --prompt "Hello" --tokens 1
    llama-eval-callback -m M.gguf -p "Hello" -n 1 -c 512 -t 16 > lec.txt 2>&1
    python tools/layer_diff.py lec.txt dump.txt

Both sides must run the same prompt with the same tokenizer, and the llama log
must come from a build whose qwen35moe graph is the one under test: the layer-0
column is only meaningful if the engine and llama.cpp agree on the metadata
fixes (for example the qwen35moe expert-weight normalisation).
"""
import re
import sys


def read_llama(path):
    """name -> (sum, [(first three), (last three)]) from a callback log."""
    sums, edges, cur, vals = {}, {}, None, []
    for line in open(path, "r", errors="replace"):
        if line.startswith("common_debug_cb_eval:"):
            cur = line.split(":", 1)[1].strip().split(" = ")[0].strip()
            vals = []
        elif line.startswith("    sum = ") and cur:
            sums[cur] = float(line.split("=", 1)[1])
            if vals:
                edges[cur] = vals
            cur = None
        elif cur and "[ " in line:
            nums = [float(x) for x in re.findall(r"-?\d+\.\d+", line)]
            if len(nums) >= 6:
                vals = [nums[:3], nums[-3:]]
    return sums, edges


def read_probe(path):
    """(layer, node) -> (sum, first three, last three) from an engine dump."""
    out = {}
    for raw in open(path, "r", errors="replace"):
        t = raw.replace("|", " ").replace("...", " ... ").split()
        if len(t) < 22 or t[0] != "pos":
            continue
        layer, node, n, mean = int(t[3]), t[4], int(t[6]), float(t[8])
        out[(layer, node)] = (mean * n, [float(x) for x in t[15:18]],
                              [float(x) for x in t[19:22]])
    return out


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-1])
        return 2
    sums, edges = read_llama(argv[1])
    probe = read_probe(argv[2])
    print(f"{'layer':>5} {'ours sum':>10} {'llama sum':>10} {'rel':>6}  "
          f"first3 deltas / last3 deltas | edge max")
    worst = (0.0, None)
    rows = 0
    for layer in range(200):
        key = f"l_out-{layer}"
        if (layer, "l_out") not in probe:
            break
        if key not in sums:
            print(f"{layer:5d}  missing on the llama side")
            continue
        s_ours, f_ours, l_ours = probe[(layer, "l_out")]
        f_ll, l_ll = edges.get(key, ([0.0] * 3, [0.0] * 3))
        f_ll = f_ll if isinstance(f_ll, list) else list(f_ll)
        l_ll = l_ll if isinstance(l_ll, list) else list(l_ll)
        f_ll = (f_ll + [0.0] * 3)[:3]
        l_ll = (l_ll + [0.0] * 3)[:3]
        rel = abs(s_ours - sums[key]) / max(1e-9, abs(sums[key]))
        emax = max([abs(a - b) for a, b in zip(f_ours, f_ll)] +
                   [abs(a - b) for a, b in zip(l_ours, l_ll)])
        if emax > worst[0]:
            worst = (emax, layer)
        rows += 1
        print(f"{layer:5d} {s_ours:10.5f} {sums[key]:10.5f} {rel:6.3f}  "
              f"{f_ours[0]-f_ll[0]:+.5f} {f_ours[1]-f_ll[1]:+.5f} {f_ours[2]-f_ll[2]:+.5f} / "
              f"{l_ours[0]-l_ll[0]:+.5f} {l_ours[1]-l_ll[1]:+.5f} {l_ours[2]-l_ll[2]:+.5f}"
              f" | {emax:.5f}")
    if (-1, "out_norm") in probe and "result_norm" in sums:
        s_ours, f_ours, _ = probe[(-1, "out_norm")]
        print(f"\nresult_norm: ours sum {s_ours:.5f}  llama {sums['result_norm']:.5f}")
        print(f"  first3 {f_ours} vs {edges.get('result_norm', [[0.0] * 3])[0]}")
    if not rows:
        print("NOTHING COMPARED: no l_out-N line on both sides.")
        return 1
    print(f"worst l_out edge delta: layer {worst[1]} at {worst[0]:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
