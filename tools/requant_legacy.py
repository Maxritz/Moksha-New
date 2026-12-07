#!/usr/bin/env python3
"""Re-quantize a GGUF to a legacy 4/5-bit type (Q4_0 / Q4_1 / Q5_0 / Q5_1).

Purpose: bench-check's kernel-path coverage for the legacy block types. The only
Q4_0 model on hand loads at 1.17 tok/s (27B), which is useless as a drift gate,
so this builds fast fixtures from a small model instead.

All four are gated on purpose: the original block-scale bug hit every legacy type
(Q4_0/Q4_1/Q5_0/Q5_1 share the fp16 scale handling and the low-nibble packing;
the Q5 pair adds the 5th-bit plane on top), so Q4_0/Q4_1 alone would leave half
of the affected kernels uncovered.

This is a test-fixture generator, not a quality tool: every 2-D weight is
dequantized and re-encoded, with no imatrix or mixed precision, so the result is
dumber than the source. What matters is that the weights are genuinely Q4_0 /
Q4_1 / Q5_0 / Q5_1 blocks, so the legacy GEMV path (and its block-scale
handling) is what the benchmark executes.

Block layouts copied from src/core/types.h and ref_scalar.cpp:
  block_q4_0: u16 d;              u8 qs[16]            (18 B) (q-8)*d, q in [0,15]
  block_q4_1: u16 d; u16 m;       u8 qs[16]            (20 B) q*d + m
  block_q5_0: u16 d;              u8 qh[4]; u8 qs[16]  (22 B) (q-16)*d, q in [0,31]
  block_q5_1: u16 d; u16 m;       u8 qh[4]; u8 qs[16]  (24 B) q*d + m
  qs[j] holds element j in the low nibble and element j+16 in the high nibble;
  qh bit j is element j's 5th bit and bit j+16 is element j+16's.

Usage:
  python tools/requant_legacy.py <src.gguf> <dst.gguf> q4_0|q4_1|q5_0|q5_1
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


def _pack(q, nbytes_block, header, with_high):
    """Assemble a block payload from (rows, nb, 32) integer quants.

    header is (rows, nb, k) uint8 holding d, plus m for the _1 variants. Only the
    Q5 pair carries the 4-byte qh plane of 5th bits; Q4_0/Q4_1 are header then
    nibbles, so with_high must stay False for them or the layout shifts by 4
    bytes and every block after the first decodes as garbage.
    """
    rows, nb, _ = q.shape
    out = np.empty((rows, nb, nbytes_block), dtype=np.uint8)
    off = header.shape[2]
    out[:, :, :off] = header
    if with_high:
        hi = (q >> 4).astype(np.uint32)
        qh = np.zeros((rows, nb), dtype=np.uint32)
        for j in range(QK // 2):
            qh |= (hi[:, :, j] & 1) << j
            qh |= (hi[:, :, j + QK // 2] & 1) << (j + QK // 2)
        out[:, :, off:off + 4] = qh.astype("<u4").view(np.uint8).reshape(rows, nb, 4)
        off += 4
    out[:, :, off:] = (((q[:, :, :QK // 2] & 0xF) | ((q[:, :, QK // 2:] & 0xF) << 4))
                       .astype(np.uint8))
    return out.tobytes()


def _f16(a):
    """(rows, nb) f32 -> little-endian fp16 bytes in block order."""
    rows, nb = a.shape
    return a.astype("<f2").view(np.uint8).reshape(rows, nb, 2)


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
    return _pack(q, 18, _f16(d), False)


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
    hdr = np.concatenate([_f16(d), _f16(mn)], axis=2)
    return _pack(q, 20, hdr, False)


def quant_q5_0(W):
    """(rows, cols) f32 -> contiguous block_q5_0 payload (value = (q-16)*d).

    Matches the reference encoder: d = max / -16 (so d is negative and the
    quantized range runs 0..31 around it), q = clamp(floor(x/d + 16.5), 0, 31).
    """
    rows, cols = W.shape
    nb = cols // QK
    x = W.reshape(rows, nb, QK)
    amax = np.abs(x).max(axis=2)
    d = (amax / -16.0).astype(np.float32)
    safe = np.where(d != 0.0, d, -1.0)
    inv = np.where(d != 0.0, 1.0 / safe, 0.0).astype(np.float32)
    q = np.floor(x * inv[:, :, None] + 16.5).astype(np.int32)
    np.clip(q, 0, 31, out=q)
    return _pack(q, 22, _f16(d), True)


def quant_q5_1(W):
    """(rows, cols) f32 -> contiguous block_q5_1 payload (value = q*d + m)."""
    rows, cols = W.shape
    nb = cols // QK
    x = W.reshape(rows, nb, QK)
    mx = x.max(axis=2)
    mn = x.min(axis=2).astype(np.float32)
    d = ((mx - mn) / 31.0).astype(np.float32)
    safe = np.where(d != 0.0, d, 1.0)
    inv = np.where(d != 0.0, 1.0 / safe, 0.0).astype(np.float32)
    q = np.floor((x - mn[:, :, None]) * inv[:, :, None] + 0.5).astype(np.int32)
    np.clip(q, 0, 31, out=q)
    hdr = np.concatenate([_f16(d), _f16(mn)], axis=2)
    return _pack(q, 24, hdr, True)


# kind -> (tensor type, encoder, general.file_type)
KINDS = {
    "q4_0": (tc.Q4_0, quant_q4_0, 2),
    "q4_1": (tc.Q4_1, quant_q4_1, 3),
    "q5_0": (tc.Q5_0, quant_q5_0, 8),
    "q5_1": (tc.Q5_1, quant_q5_1, 9),
}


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
    if len(sys.argv) != 4 or sys.argv[3] not in KINDS:
        print(__doc__)
        return 2
    src, dst, kind = sys.argv[1], sys.argv[2], sys.argv[3]
    target, quant, ftype = KINDS[kind]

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
    kv_items = [(k, vt, ftype if k == "general.file_type" else v)
                for (k, vt, v) in kv_items]
    tc.write_gguf(dst, kv_items, out_tensors, alignment)
    size = os.path.getsize(dst)
    print(f"{kind}: {n_conv} tensors quantized, {n_keep} kept -> {dst} "
          f"({size / (1 << 20):.0f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
