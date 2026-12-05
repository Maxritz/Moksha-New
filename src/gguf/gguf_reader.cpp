// MOKSHA — GGUF v2/v3 parser (zero-copy metadata + tensor table).
#include "gguf/gguf_reader.h"

#include <cstdio>
#include <cstring>

#include "pal/pal.h"

namespace moksha {
namespace {

constexpr u32 kGgufMagic = 0x46554747u;  // "GGUF" little endian
constexpr u64 kMaxEntries = 1u << 20;

u64 scalar_size(u32 t) {
    switch (t) {
        case GGUF_UINT8:
        case GGUF_INT8:
        case GGUF_BOOL: return 1;
        case GGUF_UINT16:
        case GGUF_INT16: return 2;
        case GGUF_UINT32:
        case GGUF_INT32:
        case GGUF_FLOAT32: return 4;
        case GGUF_UINT64:
        case GGUF_INT64:
        case GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

struct Cursor {
    const u8* p = nullptr;
    const u8* end = nullptr;
    bool ok = true;

    template <typename T>
    T read() {
        T v{};
        if (!ok || p + sizeof(T) > end) {
            ok = false;
            return v;
        }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    GgufString str() {
        const u64 n = read<u64>();
        if (!ok || p + n > end || n > (1ull << 32)) {
            ok = false;
            return {};
        }
        GgufString s{reinterpret_cast<const char*>(p), n};
        p += n;
        return s;
    }

    bool skip(u64 n) {
        if (!ok || n > static_cast<u64>(end - p)) {
            ok = false;
            return false;
        }
        p += n;
        return true;
    }
};

bool parse_value(Cursor& c, Arena& a, GgufValue& v, u32 depth) {
    if (depth > 4) return false;
    v.type = c.read<u32>();
    switch (v.type) {
        case GGUF_UINT8: v.u = c.read<u8>(); break;
        case GGUF_INT8: v.i = c.read<i8>(); break;
        case GGUF_UINT16: v.u = c.read<u16>(); break;
        case GGUF_INT16: v.i = c.read<i16>(); break;
        case GGUF_UINT32: v.u = c.read<u32>(); break;
        case GGUF_INT32: v.i = c.read<i32>(); break;
        case GGUF_FLOAT32: v.f = c.read<f32>(); break;
        case GGUF_UINT64: v.u = c.read<u64>(); break;
        case GGUF_INT64: v.i = c.read<i64>(); break;
        case GGUF_FLOAT64: v.f = c.read<f64>(); break;
        case GGUF_BOOL: v.b = c.read<u8>() != 0; break;
        case GGUF_STRING: v.s = c.str(); break;
        case GGUF_ARRAY: {
            v.arr_type = c.read<u32>();
            v.arr_count = c.read<u64>();
            if (!c.ok || v.arr_count > (1ull << 32)) return false;
            if (v.arr_type == GGUF_STRING) {
                GgufString* arr = a.alloc_array<GgufString>(v.arr_count ? v.arr_count : 1);
                if (!arr && v.arr_count) return false;
                for (u64 i = 0; i < v.arr_count; ++i) {
                    arr[i] = c.str();
                    if (!c.ok) return false;
                }
                v.arr_strs = arr;
            } else if (v.arr_type == GGUF_ARRAY) {
                return false;  // nested arrays are not used by GGUF models
            } else {
                const u64 es = scalar_size(v.arr_type);
                if (es == 0) return false;
                const u64 bytes = es * v.arr_count;
                if (!c.skip(bytes)) return false;
                v.arr_data = c.p - bytes;
            }
            break;
        }
        default: return false;
    }
    return c.ok;
}

bool value_as_u64(const GgufValue& v, u64* out) {
    switch (v.type) {
        case GGUF_UINT8:
        case GGUF_UINT16:
        case GGUF_UINT32:
        case GGUF_UINT64: *out = v.u; return true;
        case GGUF_INT8:
        case GGUF_INT16:
        case GGUF_INT32:
        case GGUF_INT64: *out = static_cast<u64>(v.i); return true;
        case GGUF_BOOL: *out = v.b ? 1 : 0; return true;
        default: return false;
    }
}

}  // namespace

const char* gguf_type_name(u32 t) {
    switch (t) {
        case GGUF_UINT8: return "u8";
        case GGUF_INT8: return "i8";
        case GGUF_UINT16: return "u16";
        case GGUF_INT16: return "i16";
        case GGUF_UINT32: return "u32";
        case GGUF_INT32: return "i32";
        case GGUF_FLOAT32: return "f32";
        case GGUF_BOOL: return "bool";
        case GGUF_STRING: return "str";
        case GGUF_ARRAY: return "arr";
        case GGUF_UINT64: return "u64";
        case GGUF_INT64: return "i64";
        case GGUF_FLOAT64: return "f64";
        default: return "?";
    }
}

bool GgufFile::open(const char* path, Arena& arena, char* err, u64 err_len) {
    close();
    arena_ = &arena;
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "gguf: %s", msg);
        close();
        return false;
    };

    std::snprintf(path_, sizeof(path_), "%s", path ? path : "");
    fd_ = pal::open_ro(path_);
    if (fd_ < 0) return fail("cannot open file");
    map_size_ = pal::file_size(fd_);
    if (map_size_ < 32) return fail("file too small");
    map_ = pal::file_map_ro(fd_, map_size_);
    if (!map_) return fail("mmap failed");

    const u8* base = static_cast<const u8*>(map_);
    Cursor c{base, base + map_size_};
    const u32 magic = c.read<u32>();
    version_ = c.read<u32>();
    if (magic != kGgufMagic) return fail("bad magic");
    if (version_ != 2 && version_ != 3) return fail("unsupported GGUF version");
    n_tensors_ = c.read<u64>();
    n_kv_ = c.read<u64>();
    if (!c.ok) return fail("truncated header");
    if (n_kv_ > kMaxEntries || n_tensors_ > kMaxEntries) return fail("implausible table size");

    kvs_ = arena.alloc_array<GgufKv>(n_kv_ ? n_kv_ : 1);
    if (!kvs_ && n_kv_) return fail("out of arena for metadata");
    for (u64 i = 0; i < n_kv_; ++i) {
        kvs_[i].key = c.str();
        if (!c.ok) return fail("truncated key");
        if (!parse_value(c, arena, kvs_[i].value, 0)) return fail("bad metadata value");
    }

    // Alignment must be known before the tensor data pointer can be computed.
    if (const GgufKv* a = kv("general.alignment")) {
        u64 al = 0;
        if (value_as_u64(a->value, &al) && al >= 1 && al <= 4096 && (al & (al - 1)) == 0) {
            alignment_ = al;
        }
    }

    tensors_ = arena.alloc_array<GgufTensor>(n_tensors_ ? n_tensors_ : 1);
    tensor_offsets_ = arena.alloc_array<u64>(n_tensors_ ? n_tensors_ : 1);
    if ((!tensors_ || !tensor_offsets_) && n_tensors_) return fail("out of arena for tensors");

    for (u64 i = 0; i < n_tensors_; ++i) {
        GgufTensor& t = tensors_[i];
        t.name = c.str();
        t.n_dims = c.read<u32>();
        if (!c.ok || t.n_dims == 0 || t.n_dims > 4) return fail("bad tensor rank");
        for (u32 d = 0; d < 4; ++d) t.ne[d] = 1;
        for (u32 d = 0; d < t.n_dims; ++d) t.ne[d] = c.read<u64>();
        const u32 type = c.read<u32>();
        t.type = static_cast<TensorType>(type);
        t.offset = c.read<u64>();
        if (!c.ok) return fail("truncated tensor info");
    }

    const u64 raw = static_cast<u64>(c.p - base);
    u64 data_off = (raw + alignment_ - 1) / alignment_ * alignment_;
    if (data_off > map_size_) return fail("tensor data past end of file");
    data_ = base + data_off;
    data_size_ = map_size_ - data_off;

    for (u64 i = 0; i < n_tensors_; ++i) {
        GgufTensor& t = tensors_[i];
        u64 elems = 1;
        for (u32 d = 0; d < t.n_dims; ++d) elems *= t.ne[d];
        t.n_elements = elems;
        const u32 be = type_block_elems(t.type);
        if (be == 0) {
            // Unknown quantisation (or one with no element geometry here): keep
            // the tensor listed for inspection, but never claim a payload size
            // we cannot verify, and record it for the loader to reject.
            t.nbytes = 0;
            t.row_bytes = 0;
            t.expert_stride = 0;
            t.supported = false;
            if (!n_unsupported_) first_unsupported_ = &t;
            ++n_unsupported_;
            continue;
        }
        if (elems % be != 0) return fail("tensor element count not block aligned");
        t.nbytes = (elems / be) * u64(type_block_bytes(t.type));
        t.supported = type_supported(t.type);
        if (!t.supported) {
            if (!n_unsupported_) first_unsupported_ = &t;
            ++n_unsupported_;
        }
        // A row that does not end on a block boundary has no valid stride; the
        // index/engine reject it rather than reading across rows.
        t.row_bytes = (t.ne[0] % be == 0) ? type_row_bytes(t.type, t.ne[0]) : 0;
        t.expert_stride = (t.n_dims == 3) ? t.ne[1] * t.row_bytes : 0;
        if (t.offset > data_size_ || t.nbytes > data_size_ - t.offset) {
            return fail("tensor payload out of bounds");
        }
        t.data = data_ + t.offset;
        tensor_offsets_[i] = data_off + t.offset;
    }
    return true;
}

void GgufFile::close() {
    if (map_) pal::file_unmap(map_, map_size_);
    map_ = nullptr;
    if (fd_ >= 0) pal::close_fd(fd_);
    fd_ = -1;
    map_size_ = 0;
    kvs_ = nullptr;
    tensors_ = nullptr;
    tensor_offsets_ = nullptr;
    n_kv_ = n_tensors_ = 0;
    n_unsupported_ = 0;
    first_unsupported_ = nullptr;
    data_ = nullptr;
    data_size_ = 0;
    version_ = 0;
    alignment_ = 32;
    arena_ = nullptr;
}

const GgufKv* GgufFile::kv(const char* key) const {
    if (!key || !kvs_) return nullptr;
    for (u64 i = 0; i < n_kv_; ++i) {
        if (kvs_[i].key.view() == key) return &kvs_[i];
    }
    return nullptr;
}

const GgufTensor* GgufFile::tensor(const char* name) const {
    if (!name || !tensors_) return nullptr;
    for (u64 i = 0; i < n_tensors_; ++i) {
        if (tensors_[i].name.view() == name) return &tensors_[i];
    }
    return hf_alias(name);
}

// gptoss_moe (and some superexpert GGUFs) keep HF tensor names. Map the standard
// GGUF `blk.N.<suffix>` / top-level names to their HF equivalents.
const GgufTensor* GgufFile::hf_alias(const char* name) const {
    if (!name || !tensors_) return nullptr;
    char hf[200];
    int N = -1;
    char suf[80] = {0};
    if (std::sscanf(name, "blk.%d.%79s", &N, suf) == 2) {
        struct Map { const char* g; const char* h; };
        static const Map m[] = {
            {"attn_q.weight", "self_attn.q_proj.weight"},
            {"attn_k.weight", "self_attn.k_proj.weight"},
            {"attn_v.weight", "self_attn.v_proj.weight"},
            {"attn_output.weight", "self_attn.o_proj.weight"},
            {"attn_sinks.weight", "self_attn.sinks.weight"},
            {"attn_norm.weight", "input_layernorm.weight"},
            {"ffn_norm.weight", "post_attention_layernorm.weight"},
            {"ffn_gate.weight", "mlp.gate_proj.weight"},
            {"ffn_up.weight", "mlp.up_proj.weight"},
            {"ffn_down.weight", "mlp.down_proj.weight"},
        };
        for (const Map& e : m) {
            if (std::strcmp(suf, e.g) == 0) {
                std::snprintf(hf, sizeof(hf), "model.layers.%d.%s", N, e.h);
                for (u64 i = 0; i < n_tensors_; ++i)
                    if (tensors_[i].name.view() == hf) return &tensors_[i];
                return nullptr;
            }
        }
        return nullptr;
    }
    if (std::strcmp(name, "token_embd.weight") == 0) std::snprintf(hf, sizeof(hf), "model.embed_tokens.weight");
    else if (std::strcmp(name, "output_norm.weight") == 0) std::snprintf(hf, sizeof(hf), "model.norm.weight");
    else if (std::strcmp(name, "output.weight") == 0) std::snprintf(hf, sizeof(hf), "lm_head.weight");
    else return nullptr;
    for (u64 i = 0; i < n_tensors_; ++i)
        if (tensors_[i].name.view() == hf) return &tensors_[i];
    return nullptr;
}

bool GgufFile::get_u32(const char* key, u32* out) const {
    const GgufKv* e = kv(key);
    if (!e) return false;
    u64 v = 0;
    if (!value_as_u64(e->value, &v)) return false;
    if (out) *out = static_cast<u32>(v);
    return true;
}

bool GgufFile::get_u64(const char* key, u64* out) const {
    const GgufKv* e = kv(key);
    if (!e) return false;
    u64 v = 0;
    if (!value_as_u64(e->value, &v)) return false;
    if (out) *out = v;
    return true;
}

bool GgufFile::get_f32(const char* key, f32* out) const {
    const GgufKv* e = kv(key);
    if (!e) return false;
    f64 v = 0;
    if (e->value.type == GGUF_FLOAT32 || e->value.type == GGUF_FLOAT64) {
        v = e->value.f;
    } else {
        u64 u = 0;
        if (!value_as_u64(e->value, &u)) return false;
        v = static_cast<f64>(u);
    }
    if (out) *out = static_cast<f32>(v);
    return true;
}

bool GgufFile::get_bool(const char* key, bool* out) const {
    const GgufKv* e = kv(key);
    if (!e) return false;
    u64 v = 0;
    if (!value_as_u64(e->value, &v)) return false;
    if (out) *out = v != 0;
    return true;
}

bool GgufFile::get_str(const char* key, GgufString* out) const {
    const GgufKv* e = kv(key);
    if (!e || e->value.type != GGUF_STRING) return false;
    if (out) *out = e->value.s;
    return true;
}

bool GgufFile::token_array(const GgufString** arr, u64* count) const {
    const GgufKv* e = kv("tokenizer.ggml.tokens");
    if (!e || e->value.type != GGUF_ARRAY || e->value.arr_type != GGUF_STRING) return false;
    if (arr) *arr = e->value.arr_strs;
    if (count) *count = e->value.arr_count;
    return true;
}

}  // namespace moksha
