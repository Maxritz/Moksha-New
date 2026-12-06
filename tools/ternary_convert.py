#!/usr/bin/env python3
"""Moksha offline ternary translator (ExTernD / PTQTP post-training factorization).

Reads a GGUF, factorizes each linear weight matrix A ~= B diag(D) C with
TERNARY B in {-1,0,+1}^{m x k}, C in {-1,0,+1}^{k x n}, real D in R^k, using
greedy sequential ALS with deflation (arXiv:2607.13511 ExTernD). The inner rank
k = mu * min(m,n) is expanded past full rank (mu > 1) so later components fit
the residual of earlier ones; residual is monotone in k and -> 0 as k grows.

Strictly post-training: one weight matrix at a time, never a gradient.

This file currently implements: GGUF reader, dequant (F32/F16/BF16/Q8_0/Q4_K),
the ExTernD factorizer, and a `validate` mode that factorizes a real weight and
reports preserved energy. The GGUF writer and fused runtime GEMV come next.
"""
import struct
import sys
import numpy as np

GGUF_MAGIC = 0x46554747

# tensor type ids (match src/core/types.h)
F32, F16, Q4_0, Q4_1 = 0, 1, 2, 3
Q5_0, Q5_1, Q8_0 = 6, 7, 8
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 10, 11, 12, 13, 14
BF16, TQ1_0, TQ2_0 = 30, 34, 35

# value type ids
U8, I8, U16, I16, U32, I32, F32v, BOOL, STR, ARR, U64, I64, F64 = range(13)


class Cursor:
    def __init__(self, buf, pos=0):
        self.b = buf
        self.p = pos

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.b, self.p)[0]
        self.p += 8
        return v

    def i64(self):
        v = struct.unpack_from("<q", self.b, self.p)[0]
        self.p += 8
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.b, self.p)[0]
        self.p += 4
        return v

    def f64(self):
        v = struct.unpack_from("<d", self.b, self.p)[0]
        self.p += 8
        return v

    def string(self):
        n = self.u64()
        s = self.b[self.p:self.p + n]
        self.p += n
        return s.decode("utf-8", "replace")


def read_value(c: Cursor, vtype):
    if vtype == U8:
        v = c.b[c.p]; c.p += 1; return v
    if vtype == I8:
        v = struct.unpack_from("<b", c.b, c.p)[0]; c.p += 1; return v
    if vtype == U16:
        v = struct.unpack_from("<H", c.b, c.p)[0]; c.p += 2; return v
    if vtype == I16:
        v = struct.unpack_from("<h", c.b, c.p)[0]; c.p += 2; return v
    if vtype == U32:
        return c.u32()
    if vtype == I32:
        v = struct.unpack_from("<i", c.b, c.p)[0]; c.p += 4; return v
    if vtype == F32v:
        return c.f32()
    if vtype == BOOL:
        v = c.b[c.p]; c.p += 1; return bool(v)
    if vtype == STR:
        return c.string()
    if vtype == U64:
        return c.u64()
    if vtype == I64:
        return c.i64()
    if vtype == F64:
        return c.f64()
    if vtype == ARR:
        et = c.u32()
        n = c.u64()
        if et == STR:
            return [c.string() for _ in range(n)]
        # numeric: read raw little-endian
        sz = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32v: 4,
              U64: 8, I64: 8, F64: 8, BOOL: 1}[et]
        raw = c.b[c.p:c.p + n * sz]
        c.p += n * sz
        dt = {U8: "u1", I8: "i1", U16: "<u2", I16: "<i2", U32: "<u4",
              I32: "<i4", F32v: "<f4", U64: "<u8", I64: "<i8", F64: "<f8",
              BOOL: "u1"}[et]
        return np.frombuffer(raw, dtype=dt)
    raise ValueError(f"bad value type {vtype}")


class GGUF:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.buf = f.read()
        c = Cursor(self.buf)
        magic = c.u32()
        if magic != GGUF_MAGIC:
            raise ValueError("bad magic")
        self.version = c.u32()
        self.n_tensors = c.u64()
        self.n_kv = c.u64()
        self.kv = {}
        for _ in range(self.n_kv):
            key = c.string()
            vt = c.u32()
            self.kv[key] = read_value(c, vt)
        self.tensors = []
        for _ in range(self.n_tensors):
            name = c.string()
            nd = c.u32()
            ne = [c.u64() for _ in range(nd)]
            ttype = c.u32()
            off = c.u64()
            self.tensors.append((name, ne, ttype, off))
        self.alignment = int(self.kv.get("general.alignment", 32))
        raw = c.p
        self.data_off = (raw + self.alignment - 1) // self.alignment * self.alignment
        self.data = self.buf[self.data_off:]

    def tensor(self, name):
        for (n, ne, t, off) in self.tensors:
            if n == name:
                return ne, t, off
        return None


def fp16_to_f32(h):
    return np.frombuffer(struct.pack("<H", h), dtype="<f2").astype(np.float32)[0]


def dequant(ttype, raw, ne):
    """Dequantize a 1-D tensor payload (ne[0] elements per row, rows = prod(ne[1:]))."""
    n = int(np.prod(ne))
    if ttype == F32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(ne)
    if ttype == F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(ne)
    if ttype == BF16:
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(ne)
    if ttype == Q8_0:
        nb = n // 32
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
        q = b[:, 2:34].view(np.int8).astype(np.float32)
        return (q * d[:, None]).reshape(ne)
    if ttype == Q4_K:
        nb = n // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32).reshape(-1)
        scales = b[:, 4:16]
        qs = b[:, 16:144]
        out = np.zeros((nb, 256), dtype=np.float32)
        for j in range(nb):
            sc = np.zeros(8, dtype=np.int32)
            mn = np.zeros(8, dtype=np.int32)
            for i in range(4):
                sc[i] = scales[j, i] & 63
                mn[i] = scales[j, i + 4] & 63
            for i in range(4, 8):
                sc[i] = (scales[j, i + 4] & 0x0F) | ((scales[j, i - 4] >> 6) << 4)
                mn[i] = (scales[j, i + 4] >> 4) | ((scales[j, i] >> 6) << 4)
            q = qs[j]
            for chunk in range(4):
                lo = q[chunk * 32:chunk * 32 + 32] & 0x0F
                hi = q[chunk * 32:chunk * 32 + 32] >> 4
                out[j, chunk * 64:chunk * 64 + 32] = d[j] * sc[2 * chunk] * lo - dmin[j] * mn[2 * chunk]
                out[j, chunk * 64 + 32:chunk * 64 + 64] = d[j] * sc[2 * chunk + 1] * hi - dmin[j] * mn[2 * chunk + 1]
        return out.reshape(ne)
    raise ValueError(f"dequant not implemented for type {ttype}")


def ternarize(u, tau):
    """Adaptive mean-threshold ternarization (ExTernD eq. 2)."""
    thr = tau * np.mean(np.abs(u))
    t = np.sign(u) * (np.abs(u) > thr)
    if not np.any(t):
        t[np.argmax(np.abs(u))] = np.sign(u[np.argmax(np.abs(u))]) or 1.0
    return t


def ext_end_factor(A, mu=3.0, tau=1.0, iters=8, block=256, eps=1e-6, seed=0):
    """ExTernD batched block-ALS (arXiv:2607.13511 sec 2.4).

    A ~= B diag(D) C, ternary B (m,k), C (k,n). Components are extracted in
    blocks of `block` using a decorrelated joint least-squares target (implicit
    within-block deflation); deflation ACROSS blocks stays sequential. ~16x
    faster than per-component ALS. Returns B, D, C, energy.
    """
    A = np.asarray(A, dtype=np.float32)
    m, n = A.shape
    k = int(round(mu * min(m, n)))
    b = min(block, max(1, min(m, n) // 8))
    R = A.copy()
    Bs, Cs, Ds = [], [], []
    rng = np.random.default_rng(seed)
    nb = (k + b - 1) // b
    for blk in range(nb):
        bc = min(b, k - blk * b)
        U = np.sign(rng.standard_normal((m, bc))).astype(np.float32)
        V = np.sign(rng.standard_normal((n, bc))).astype(np.float32)
        I = np.eye(bc, dtype=np.float32) * eps
        for _ in range(iters):
            # V <- T( [(U^T U + eI)^-1 U^T R]^T )   (n x bc)
            UtU = U.T @ U + I
            UtR = U.T @ R
            V = ternarize(np.linalg.solve(UtU, UtR).T, tau)
            # U <- T( R V (V^T V + eI)^-1 )          (m x bc)
            VtV = V.T @ V + I
            U = ternarize(R @ V @ np.linalg.inv(VtV), tau)
        # joint exact scales: [(U^T U) o (V^T V)] d = diag(U^T R V)
        Amat = (U.T @ U) * (V.T @ V)
        rhs = np.diag(U.T @ R @ V)
        try:
            d = np.linalg.solve(Amat + np.eye(bc, dtype=np.float32) * 1e-4, rhs)
        except np.linalg.LinAlgError:
            d = rhs / (np.diag(Amat) + 1e-4)
        R -= (U * d[None, :]) @ V.T
        Bs.append(U)
        Cs.append(V.T)
        Ds.append(d)
    B = np.concatenate(Bs, axis=1) if Bs else np.zeros((m, 0), np.float32)
    C = np.concatenate(Cs, axis=0) if Cs else np.zeros((0, n), np.float32)
    D = np.concatenate(Ds) if Ds else np.zeros(0, np.float32)
    Ahat = (B * D[None, :]) @ C
    energy = 1.0 - float(np.sum((A - Ahat) ** 2)) / float(np.sum(A ** 2))
    return B, D, C, energy


def _load_weight(gg, name):
    info = gg.tensor(name)
    if info is None:
        return None
    ne, ttype, off = info
    n = int(np.prod(ne))
    be = {F32: 1, F16: 2, BF16: 2, Q8_0: 34, Q4_K: 144}[ttype]
    blk = {F32: 1, F16: 1, BF16: 1, Q8_0: 32, Q4_K: 256}[ttype]
    nbytes = (n // blk) * be
    raw = gg.data[off:off + nbytes]
    return dequant(ttype, raw, ne)


def validate(path, tensor, mus=(2.0, 2.5, 3.0)):
    gg = GGUF(path)
    A = _load_weight(gg, tensor)
    if A is None:
        print(f"tensor {tensor} not found; have e.g.:")
        for (n, ne, t, off) in gg.tensors[:20]:
            print(" ", n, ne, "type", t)
        return
    A2 = A.reshape(A.shape[0], -1) if A.ndim > 2 else A
    print(f"{tensor}: shape {A.shape} dtype {A.dtype} |A|_F={np.linalg.norm(A2):.4g}")
    for mu in mus:
        B, D, C, e = ext_end_factor(A2, mu=mu)
        nzB = np.mean(B != 0)
        print(f"  mu={mu:<4} k={B.shape[1]:<5} energy={e*100:.3f}%  B-sparsity={nzB*100:.1f}%")
    return A2


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "validate":
        print("usage: ternary_convert.py validate <model.gguf> [tensor_name]")
        sys.exit(1)
    path = sys.argv[2]
    tensor = sys.argv[3] if len(sys.argv) > 3 else "blk.0.ffn_down.weight"
    validate(path, tensor)