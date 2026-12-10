"""List GGUF metadata keys (and simple values) from a file header."""
import struct
import sys

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SZ = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4, T_BOOL: 1,
      T_U64: 8, T_I64: 8, T_F64: 8}
FMT = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i",
       T_F32: "<f", T_BOOL: "<B", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


def rd(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError
    return b


def s(f):
    (n,) = struct.unpack("<Q", rd(f, 8))
    return rd(f, n).decode("utf-8", "replace")


def val(f, t):
    if t == T_STR:
        return s(f)
    if t == T_ARR:
        (it,) = struct.unpack("<I", rd(f, 4))
        (n,) = struct.unpack("<Q", rd(f, 8))
        if it == T_STR:
            vals = [s(f) for _ in range(n)]
            return "[%d strings] %s" % (n, ",".join(vals[:8]))
        if it in SZ:
            rd(f, n * SZ[it])  # skip the payload
            return "[%d x %d bytes]" % (n, SZ[it])
        raise ValueError("array item type %d" % it)
    if t in SZ:
        return struct.unpack(FMT[t], rd(f, SZ[t]))[0]
    raise ValueError("type %d" % t)


for path in sys.argv[1:]:
    print("==", path)
    with open(path, "rb") as f:
        magic = rd(f, 4)
        if magic != b"GGUF":
            print("  not a GGUF"); continue
        (ver,) = struct.unpack("<I", rd(f, 4))
        (nt,) = struct.unpack("<Q", rd(f, 8))
        (nkv,) = struct.unpack("<Q", rd(f, 8))
        print("  version %d, %d tensors, %d kv" % (ver, nt, nkv))
        for _ in range(nkv):
            k = s(f)
            (t,) = struct.unpack("<I", rd(f, 4))
            v = val(f, t)
            if len(str(v)) > 90:
                v = str(v)[:90] + "..."
            print("  %-48s = %s" % (k, v))
