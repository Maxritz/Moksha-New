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
            return (et, [c.string() for _ in range(n)])
        # numeric: read raw little-endian
        sz = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32v: 4,
              U64: 8, I64: 8, F64: 8, BOOL: 1}[et]
        raw = c.b[c.p:c.p + n * sz]
        c.p += n * sz
        dt = {U8: "u1", I8: "i1", U16: "<u2", I16: "<i2", U32: "<u4",
              I32: "<i4", F32v: "<f4", U64: "<u8", I64: "<i8", F64: "<f8",
              BOOL: "u1"}[et]
        return (et, np.frombuffer(raw, dtype=dt))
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


# ---- TQ2_0 encode (must match src/kernels/ref_scalar.cpp dequant) ----------
# block: 64 bytes qs + fp16 d. element idx -> (stage j, plane l, lane m):
#   j = 0 if idx<128 else 32 ; within = idx%128 ; l = within//32 ; m = within%32
#   byte = j+m ; shift = l*2 ; code = value+1  (value in {-1,0,+1} -> code 0,1,2)
def tq2_0_encode(A):
    """A (m,n) ternary in {-1,0,+1} -> TQ2_0 payload bytes (n must be 256-aligned)."""
    A = np.asarray(A, dtype=np.int32)
    m, n = A.shape
    assert n % 256 == 0, "n must be 256-aligned for TQ2_0"
    nb = n // 256
    out = np.zeros((m, nb, 66), dtype=np.uint8)
    for b in range(nb):
        blk = A[:, b * 256:(b + 1) * 256]  # (m,256) values in {-1,0,1}
        code = (blk + 1).astype(np.uint8)   # 0,1,2
        for j in (0, 32):
            for l in range(4):
                for lane in range(32):
                    idx = (j // 32) * 128 + l * 32 + lane
                    c = code[:, idx]           # (m,)
                    out[:, b, j + lane] |= (c << (l * 2)).astype(np.uint8)
        # d = 1.0 (fp16) at byte 64..65
        out[:, b, 64] = 0x00
        out[:, b, 65] = 0x3C  # fp16 1.0
    return out.reshape(m * nb, 66).tobytes()


def tq2_0_decode(raw, m, n):
    """Inverse of tq2_0_encode, for self-test only."""
    nb = n // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(m, nb, 66)
    A = np.zeros((m, n), dtype=np.int32)
    for bi in range(nb):
        for j in (0, 32):
            for l in range(4):
                for lane in range(32):
                    idx = (j // 32) * 128 + l * 32 + lane
                    q = (b[:, bi, j + lane].astype(np.int32) >> (l * 2)) & 3
                    A[:, bi * 256 + idx] = q - 1
    return A


def _pack_tq2_0_codes(codes, scales):
    """codes (m,n) in {0,1,2}, scales (m,nb) f32 -> TQ2_0 payload bytes."""
    codes = np.asarray(codes, dtype=np.uint8)
    m, n = codes.shape
    nb = n // 256
    scales = np.asarray(scales, dtype=np.float32).reshape(m, nb)
    out = np.zeros((m, nb, 66), dtype=np.uint8)
    for b in range(nb):
        code = codes[:, b * 256:(b + 1) * 256]
        for j in (0, 32):
            for l in range(4):
                for lane in range(32):
                    idx = (j // 32) * 128 + l * 32 + lane
                    out[:, b, j + lane] |= (code[:, idx] << (l * 2)).astype(np.uint8)
        out[:, b, 64:66] = scales[:, b].astype("<f2").view(np.uint8).reshape(m, 2)
    return out.reshape(m * nb, 66).tobytes()


def naive_tq2_0(W):
    """Standard BitNet absmean ternary: d=mean(|w|) per 256-block, q=clip(round(w/d))."""
    W = np.asarray(W, dtype=np.float32)
    m, n = W.shape
    nb = n // 256
    codes = np.zeros((m, n), dtype=np.uint8)
    scales = np.zeros((m, nb), dtype=np.float32)
    for b in range(nb):
        blk = W[:, b * 256:(b + 1) * 256]
        d = np.mean(np.abs(blk), axis=1)
        d = np.where(d == 0, 1.0, d)
        q = np.clip(np.round(blk / d[:, None]), -1, 1)
        codes[:, b * 256:(b + 1) * 256] = (q + 1).astype(np.uint8)
        scales[:, b] = d
    return _pack_tq2_0_codes(codes, scales)


def self_test_tq2_0():
    rng = np.random.default_rng(1)
    A = rng.choice([-1, 0, 1], size=(4, 256)).astype(np.int32)
    raw = tq2_0_encode(A)
    B = tq2_0_decode(raw, 4, 256)
    ok = np.array_equal(A, B)
    print(f"TQ2_0 round-trip: {'OK' if ok else 'FAIL'}")
    return ok


# ---- GGUF writer ----------------------------------------------------------
def _w_string(buf, s):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def _w_kv(buf, key, vtype, val):
    _w_string(buf, key)
    buf += struct.pack("<I", vtype)
    if vtype == U32:
        buf += struct.pack("<I", val)
    elif vtype == U64:
        buf += struct.pack("<Q", val)
    elif vtype == F32v:
        buf += struct.pack("<f", val)
    elif vtype == BOOL:
        buf += struct.pack("<B", 1 if val else 0)
    elif vtype == U8:
        buf += struct.pack("<B", val)
    elif vtype == I8:
        buf += struct.pack("<b", val)
    elif vtype == U16:
        buf += struct.pack("<H", val)
    elif vtype == I16:
        buf += struct.pack("<h", val)
    elif vtype == I32:
        buf += struct.pack("<i", val)
    elif vtype == I64:
        buf += struct.pack("<q", val)
    elif vtype == F64:
        buf += struct.pack("<d", val)
    elif vtype == STR:
        _w_string(buf, val)
    elif vtype == ARR:
        et, arr = val
        buf += struct.pack("<I", et) + struct.pack("<Q", len(arr))
        if et == STR:
            for s in arr:
                _w_string(buf, s)
        else:
            dt = {U8: "u1", I8: "i1", U16: "<u2", I16: "<i2", U32: "<u4",
                  I32: "<i4", F32v: "<f4", U64: "<u8", I64: "<i8", F64: "<f8",
                  BOOL: "u1"}[et]
            buf += np.asarray(arr, dtype=dt).tobytes()
    else:
        raise ValueError(f"writer kv type {vtype} not handled")


def write_gguf(path, kv_items, tensors, alignment=32):
    """kv_items: list of (key, vtype, val). tensors: list of (name, ne, type, payload)."""
    buf = bytearray()
    buf += struct.pack("<I", GGUF_MAGIC)
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(kv_items))
    for (k, vt, v) in kv_items:
        _w_kv(buf, k, vt, v)
    # tensor infos
    for (name, ne, ttype, payload) in tensors:
        _w_string(buf, name)
        buf += struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ttype)
        buf += struct.pack("<Q", 0)  # offset patched below
    # pad to alignment
    while len(buf) % alignment != 0:
        buf += b"\x00"
    data_start = len(buf)
    # assign offsets
    infos = []
    off = 0
    for (name, ne, ttype, payload) in tensors:
        infos.append((name, ne, ttype, off))
        off += len(payload)
        while off % alignment != 0:
            off += 1
    # patch offsets: re-find tensor-info region and rewrite
    # (simpler: rebuild header with correct offsets)
    buf = bytearray()
    buf += struct.pack("<I", GGUF_MAGIC)
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(kv_items))
    for (k, vt, v) in kv_items:
        _w_kv(buf, k, vt, v)
    for (name, ne, ttype, o) in infos:
        _w_string(buf, name)
        buf += struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ttype)
        buf += struct.pack("<Q", o)
    while len(buf) % alignment != 0:
        buf += b"\x00"
    assert len(buf) == data_start
    for (name, ne, ttype, payload) in tensors:
        buf += payload
        while len(buf) % alignment != 0:
            buf += b"\x00"
    with open(path, "wb") as f:
        f.write(buf)
    return data_start


# suffixes to factor (default: ffn_down only, the vertical slice)
DEFAULT_SUFFIXES = ("ffn_down.weight",)


def convert(src, dst, suffixes=DEFAULT_SUFFIXES, mu=3.0, tau=1.0, only=None, method="ext"):
    gg = GGUF(src)
    out_tensors = []
    n_conv = 0
    for (name, ne, ttype, off) in gg.tensors:
        do_conv = ttype in (Q8_0, F16, F32, BF16, Q4_K) and ne and len(ne) == 2 and (
            (only is not None and name == only) or
            (only is None and any(name.endswith(sfx) for sfx in suffixes)))
        if not do_conv:
            n = int(np.prod(ne)) if ne else 1
            be = {F32: 4, F16: 2, BF16: 2, Q8_0: 34, Q4_K: 144}.get(ttype, 1)
            blk = {F32: 1, F16: 1, BF16: 1, Q8_0: 32, Q4_K: 256}.get(ttype, 1)
            nbytes = (n // blk) * be if ttype in (F32, F16, BF16, Q8_0, Q4_K) else n
            payload = gg.data[off:off + nbytes]
            out_tensors.append((name, ne, ttype, payload))
            continue
        A = _load_weight(gg, name)            # (ne[0], ne[1]) = (cols, rows)
        rows, cols = A.shape[1], A.shape[0]   # W is (rows, cols) row-major
        W = A.T.copy()                        # (rows, cols)
        if method == "naive":
            if cols % 256 != 0:
                n = int(np.prod(ne))
                be = {Q8_0: 34, Q4_K: 144, F16: 2, BF16: 2, F32: 4}[ttype]
                blk = {Q8_0: 32, Q4_K: 256, F16: 1, BF16: 1, F32: 1}[ttype]
                out_tensors.append((name, ne, ttype, gg.data[off:off + (n // blk) * be]))
                continue
            payload = naive_tq2_0(W)
            out_tensors.append((name, list(ne), TQ2_0, payload))
            n_conv += 1
            print(f"  {name}: {W.shape} -> TQ2_0 (naive)")
            continue
        B, D, C, e = ext_end_factor(W, mu=mu, tau=tau)
        # pad k to 256 for TQ2_0 B rows
        k = B.shape[1]
        kpad = (k + 255) // 256 * 256
        if kpad != k:
            B = np.pad(B, ((0, 0), (0, kpad - k)))
            C = np.pad(C, ((0, kpad - k), (0, 0)))
            D = np.pad(D, (0, kpad - k))
        Bp = tq2_0_encode(B.astype(np.int32))
        Cp = tq2_0_encode(C.astype(np.int32))
        Dp = np.asarray(D, dtype="<f4").tobytes()
        out_tensors.append((name + ".B", [kpad, rows], TQ2_0, Bp))
        out_tensors.append((name + ".C", [cols, kpad], TQ2_0, Cp))
        out_tensors.append((name + ".D", [kpad], F32, Dp))
        n_conv += 1
        print(f"  {name}: {W.shape} -> k={k} (pad {kpad}) energy={e*100:.2f}%")
    # KV: re-serialize from parsed items (arrays preserved as (elem_type, data))
    kv_items = []
    c2 = Cursor(gg.buf); c2.p = 24
    for _ in range(gg.n_kv):
        k = c2.string(); vt = c2.u32(); v = read_value(c2, vt)
        kv_items.append((k, vt, v))
    write_gguf(dst, kv_items, out_tensors, alignment=gg.alignment)
    print(f"converted {n_conv} tensors -> {dst}")


def verify(src, converted, layer="blk.0.ffn_down.weight"):
    """Read back converted B/C/D, reconstruct, compare to original energy."""
    g0 = GGUF(src)
    A0 = _load_weight(g0, layer)
    rows, cols = A0.shape[1], A0.shape[0]
    W = A0.T.copy()
    gg = GGUF(converted)
    neB, tB, offB = gg.tensor(layer + ".B")
    neC, tC, offC = gg.tensor(layer + ".C")
    neD, tD, offD = gg.tensor(layer + ".D")
    m, k = neB[1], neB[0]
    n = neC[0]
    rawB = gg.data[offB:offB + (m * k // 256) * 66]
    rawC = gg.data[offC:offC + (k * n // 256) * 66]
    B = tq2_0_decode(rawB, m, k).astype(np.float32)
    C = tq2_0_decode(rawC, k, n).astype(np.float32)
    D = np.frombuffer(gg.data[offD:offD + k * 4], dtype="<f4").astype(np.float32)
    What = (B * D[None, :]) @ C
    e = 1.0 - float(np.sum((W - What) ** 2)) / float(np.sum(W ** 2))
    print(f"verify {layer}: read-back energy={e*100:.3f}% (orig {W.shape})")
    return e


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
    be = {F32: 4, F16: 2, BF16: 2, Q8_0: 34, Q4_K: 144}[ttype]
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
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        self_test_tq2_0()
    elif cmd == "validate":
        path = sys.argv[2]
        tensor = sys.argv[3] if len(sys.argv) > 3 else "blk.0.ffn_down.weight"
        validate(path, tensor)
    elif cmd == "convert":
        src, dst = sys.argv[2], sys.argv[3]
        sfx = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] != "-" else DEFAULT_SUFFIXES
        only = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
        method = sys.argv[6] if len(sys.argv) > 6 else "ext"
        convert(src, dst, sfx, only=only, method=method)
    elif cmd == "verify":
        src, conv = sys.argv[2], sys.argv[3]
        layer = sys.argv[4] if len(sys.argv) > 4 else "blk.0.ffn_down.weight"
        verify(src, conv, layer)
    else:
        print("usage: ternary_convert.py [selftest|validate|convert|verify] ...")
        sys.exit(1)