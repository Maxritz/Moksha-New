#!/usr/bin/env python3
"""Independent reference for the qwen4exp hyper-connection slice.

Writes the expected hc_mix / hc_combine results for a tiny configuration, which
tests/test_qwen4_hc.cpp compares against. Two implementations of one formula are
not an oracle: this catches indexing and stream-order mistakes (the thing that
actually breaks these mixes), not a misread of the spec. The spec itself is the
GGUF-side description of qwen4_exp (llama.cpp build_hc_mix / build_hc_combine).

Run:  python tools/qwen4_hc_ref.py
"""

HC = 2
N_EMBD = 4
LOW_RANK = 3
EPS = 1e-6


def lcg(seed, n):
    out = []
    s = seed
    for _ in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(((s >> 8) / 0x800000) - 1.0)  # [-1, 1)
    return out


def sigmoid(v):
    import math
    return 1.0 / (1.0 + math.exp(-v))


def main():
    n_hc = HC * N_EMBD
    x = lcg(1, n_hc)
    gamma = [1.0 + v for v in lcg(2, n_hc)]  # converter folds (1 + w)
    wdi = lcg(3, (LOW_RANK + HC) * n_hc)      # [low_rank + hc][hc_dim]
    wu = lcg(4, n_hc * LOW_RANK)              # [hc_dim][low_rank]

    # grouped RMSNorm, one stream at a time
    xn = [0.0] * n_hc
    for s in range(HC):
        base = s * N_EMBD
        acc = sum(x[base + i] * x[base + i] for i in range(N_EMBD))
        rms = 1.0 / ((acc / N_EMBD + EPS) ** 0.5)
        for i in range(N_EMBD):
            xn[base + i] = x[base + i] * rms * gamma[base + i]

    # merged down|inject, scaled 1/hc before the split
    lo_inj = []
    for r in range(LOW_RANK + HC):
        acc = sum(wdi[r * n_hc + c] * xn[c] for c in range(n_hc))
        lo_inj.append(acc / HC)

    lo = [lo_inj[j] / (1.0 + pow(2.718281828459045, -lo_inj[j])) for j in range(LOW_RANK)]
    inject = [lo_inj[LOW_RANK + s] for s in range(HC)]

    gate = []
    for r in range(n_hc):
        gate.append(sum(wu[r * LOW_RANK + c] * lo[c] for c in range(LOW_RANK)))

    mixed = []
    for i in range(N_EMBD):
        acc = 0.0
        for s in range(HC):
            idx = s * N_EMBD + i
            acc += xn[idx] * sigmoid(gate[idx])
        mixed.append(acc / HC)

    block = lcg(5, N_EMBD)
    residual = [0.0] * n_hc
    for s in range(HC):
        for i in range(N_EMBD):
            residual[s * N_EMBD + i] = x[s * N_EMBD + i] + block[i] * 2.0 * sigmoid(inject[s])

    def emit(name, vals):
        print(f"    static const f32 {name}[{len(vals)}] = {{")
        for j in range(0, len(vals), 4):
            row = ", ".join(f"{v:.6f}f" for v in vals[j:j + 4])
            print(f"        {row},")
        print("    };")

    print(f"// hc={HC} n_embd={N_EMBD} low_rank={LOW_RANK} eps={EPS:g}")
    emit("kX", x)
    emit("kGamma", gamma)
    emit("kWdi", wdi)
    emit("kWu", wu)
    emit("kBlock", block)
    emit("kWantMixed", mixed)
    emit("kWantInject", inject)
    emit("kWantResidual", residual)


if __name__ == "__main__":
    main()
