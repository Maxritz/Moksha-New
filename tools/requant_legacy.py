#!/usr/bin/env python3
"""Re-quantize a GGUF to a legacy 4-bit type (Q4_0 / Q4_1).

Purpose: bench-check's q4_0/q4_1 kernel-path coverage. The only Q4_0 model on
hand loads at 1.17 tok/s (27B), which is useless as a drift gate, so this builds
a fast fixture from a small model instead.

This is a test-fixture generator, not a quality tool: every 2-D weight is
dequantized and re-encoded at 4 bits, with no imatrix or mixed precision, so the
result is dumber than the source. What matters is that the weights are genuinely
Q4_0/Q4_1 blocks, so the legacy GEMV path (and its block-scale handling) is what
the benchmark executes.

Block layouts copied from src/core/types.h and ref_scalar.cpp:
  block_q4_0: u16 d; u8 qs[16]   (18 B)  value = q*d,      q in [0,15], q-8 signed
  block_q4_1: u16 d; u16 m; u8 qs[16] (20 B) value = q*d + m
  qs[j] holds element j in the low nibble and element j+16 in the high nibble.

Usage:
  python tools/requant_legacy.py <src.gguf> <dst.gguf> q4_0|q4_1
"""

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ternary_convert as tc  # noqa: E402  (repo's own GGUF reader/writer)

QK = 32
# Bytes per block for pass-through types we may encounter in a source file.
BLOCK = {
    tc.F32: (1, 4), tc.F16: (1, 2), tc.BF16: (1, 2),
    tc.Q4_0: (QK, 18), tc.Q4_1: (QK, 20), tc.Q5_0: (QK, 22), tc.Q5_1: (QK, 24),
    tc.Q8_0: (QK, 34),
    tc.Q2_K: (256, 84), tc.Q3_K: (256, 110), tc.Q4_K: (256, 144),
    tc.Q5_K: (256, 176), tc.Q6_K: (256, 210),
}
DEQUANTABLE = (tc.F32, tc.F16, tc.BF16, tc.Q8_0, tc.Q4_K)


def nbytes(ttype, n):
    blk, size = BLOCK[ttype]
    if n % blk:
        raise ValueError(f"type {ttype}: {n} elements not a multiple of {blk}")
    return (n // blk) * size


def quant_q4_0(W):
    """(rows, cols) f32 -> contiguous block_q4_0 payload."""
    rows, cols = W.shape
    nb = cols // QK
    x = W.reshape(rows, nb, QK)
    amax = np.abs(x).max(axis=2)
    d = (amax / 7.0).astype(np.float32)
    safe = np.where(d != 0.0, d, 1.0)
    inv = np.where(d != 0.0, 1.0 / safe, 0.0).astype(np.float32)
    q = np.rint(x * inv[:, :, None]).astype(np.int32) + 8
    np.clip(q, 0, 15, out=q)
    out = np.empty((rows, nb, 18), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:] = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    return out.tobytes()


def quant_q4_1(W):
    """(rows, cols) f32 -> contiguous block_q4_1 payload (value = q*d + m)."""
    rows, cols = W.shape
    nb = cols // QK
    x = W.reshape(rows, nb, QK)
    mx = x.max(axis=2)
    mn = x.min(axis=2).astype(np.float32)
    d = ((mx - mn) / 15.0).astype(np.float32)
    safe = np.where(d != 0.0, d, 1.0)
    inv = np.where(d != 0.0, 1.0 / safe, 0.0).astype(np.float32)
    q = np.rint((x - mn[:, :, None]) * inv[:, :, None]).astype(np.int32)
    np.clip(q, 0, 15, out=q)
    out = np.empty((rows, nb, 20), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:4] = mn.astype("<f2").view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 4:] = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    return out.tobytes()


def read_header(path):
    """Re-parse the header keeping each key's value TYPE (the writer needs it)."""
    with open(path, "rb") as f:
        buf = f.read()
    c = tc.Cursor(buf)
    if c.u32() != tc.GGUF_MAGIC:
        raise ValueError("bad magic")
    c.u32()  # version
    n_tensors = c.u64()
    n_kv = c.u64()
    kv_items = []
    for _ in range(n_kv):
        key = c.string()
        vtype = c.u32()
        kv_items.append((key, vtype, tc.read_value(c, vtype)))
    tensors = []
    for _ in range(n_tensors):
        name = c.string()
        nd = c.u32()
        ne = [c.u64() for _ in range(nd)]
        ttype = c.u32()
        off = c.u64()
        tensors.append((name, ne, ttype, off))
    alignment = int(dict((k, v) for k, _, v in kv_items).get("general.alignment", 32))
    data_off = (c.p + alignment - 1) // alignment * alignment
    return kv_items, tensors, buf[data_off:], alignment


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in ("q4_0", "q4_1"):
        print(__doc__)
        return 2
    src, dst, kind = sys.argv[1], sys.argv[2], sys.argv[3]
    target = tc.Q4_0 if kind == "q4_0" else tc.Q4_1
    quant = quant_q4_0 if kind == "q4_0" else quant_q4_1

    kv_items, tensors, data, alignment = read_header(src)
    out_tensors, n_conv, n_keep = [], 0, 0
    for (name, ne, ttype, off) in tensors:
        n = int(np.prod(ne)) if ne else 1
        do_conv = (len(ne) == 2 and ne[0] % QK == 0 and ttype in DEQUANTABLE
                   and ttype != target)
        if not do_conv:
            payload = data[off:off + nbytes(ttype, n)]
            out_tensors.append((name, list(ne), ttype, payload))
            n_keep += 1
            continue
        rows, cols = int(ne[1]), int(ne[0])
        A = tc.dequant(ttype, data[off:off + nbytes(ttype, n)], tuple(ne))
        W = np.ascontiguousarray(A.reshape(rows, cols).astype(np.float32))
        out_tensors.append((name, list(ne), target, quant(W)))
        n_conv += 1
        if n_conv % 32 == 0:
            print(f"  ...{n_conv} tensors", flush=True)

    # Claim the right family in the header so --inspect does not lie.
    kv_items = [(k, vt, (2 if kind == "q4_0" else 3) if k == "general.file_type" else v)
                for (k, vt, v) in kv_items]
    tc.write_gguf(dst, kv_items, out_tensors, alignment)
    size = os.path.getsize(dst)
    print(f"{kind}: {n_conv} tensors quantized, {n_keep} kept -> {dst} "
          f"({size / (1 << 20):.0f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
