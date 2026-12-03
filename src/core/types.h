// MOKSHA — core scalar types, quant block layouts and GGML type helpers.
//
// Everything here is header-only and freestanding enough to be used by the
// scalar oracle kernels, the AVX2 kernels and the GGUF parser alike.
#ifndef MOKSHA_CORE_TYPES_H
#define MOKSHA_CORE_TYPES_H

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace moksha {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

constexpr u32 QK = 32;      // elements per classic quant block
constexpr u32 QK_K = 256;   // elements per K-quant super-block
constexpr u64 kCacheLine = 64;
constexpr u64 kSector = 4096;  // expert extent alignment (page / NVMe sector)

// ---------------------------------------------------------------------------
// IEEE-754 binary16 <-> binary32 (no F16C dependency; F16C used when available)
// ---------------------------------------------------------------------------
inline f32 half_to_float(u16 h) {
    const u32 sign = static_cast<u32>(h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1Fu;
    u32 man = h & 0x3FFu;
    u32 bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // Subnormal half -> normal float.
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    f32 out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline u16 float_to_half(f32 f) {
    u32 x;
    std::memcpy(&x, &f, sizeof(x));
    const u32 sign = (x >> 16) & 0x8000u;
    const u32 biased = (x >> 23) & 0xFFu;
    const u32 man = x & 0x7FFFFFu;
    if (biased == 0xFFu) {
        return static_cast<u16>(sign | 0x7C00u | (man ? 0x200u : 0u));
    }
    i32 exp = static_cast<i32>(biased) - 127 + 15;
    if (exp >= 0x1F) return static_cast<u16>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<u16>(sign);
        u32 m = man | 0x800000u;
        const u32 shift = static_cast<u32>(14 - exp);
        u32 hman = m >> shift;
        const u32 rem = m & ((1u << shift) - 1u);
        const u32 halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hman & 1u))) ++hman;
        return static_cast<u16>(sign | hman);
    }
    const u32 hman = man >> 13;
    const u32 rem = man & 0x1FFFu;
    u16 out = static_cast<u16>(sign | (static_cast<u32>(exp) << 10) | hman);
    if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u))) ++out;
    return out;
}

inline f32 bf16_to_float(u16 b) {
    const u32 bits = static_cast<u32>(b) << 16;
    f32 out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline u16 float_to_bf16(f32 f) {
    u32 bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const u32 lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;  // round to nearest even
    return static_cast<u16>(bits >> 16);
}

// ---------------------------------------------------------------------------
// Quantized block layouts — byte-exact copies of the GGML on-disk formats.
// ---------------------------------------------------------------------------
struct block_q8_0 {
    u16 d;      // fp16 scale
    i8 qs[QK];  // 32 signed bytes
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 layout");

struct block_q4_0 {
    u16 d;
    u8 qs[QK / 2];  // 32 nibbles, low half first
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 layout");

struct block_q5_0 {
    u16 d;        // fp16 scale
    u8 qh[4];     // 32 high bits (bit j = element j, bit j+16 = element j+16)
    u8 qs[16];    // 32 low nibbles
};
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 layout");

struct block_q5_1 {
    u16 d;        // fp16 scale
    u16 m;        // fp16 minimum
    u8 qh[4];
    u8 qs[16];
};
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 layout");

struct block_q2_K {
    u8 scales[16];   // 4-bit scale / 4-bit min pairs
    u8 qs[64];       // 256 x 2-bit quants
    u16 d;
    u16 dmin;
};
static_assert(sizeof(block_q2_K) == 84, "block_q2_K layout");

struct block_q3_K {
    u8 hmask[32];    // high bits
    u8 qs[64];       // 256 x 2-bit low parts
    u8 scales[12];   // 16 x 6-bit signed scales
    u16 d;
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K layout");

struct block_iq4_nl {
    u16 d;        // fp16 scale
    u8 qs[16];    // 32 nibbles
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl layout");

// Non-linear 4-bit codebook used by IQ4_NL (ggml kvalues_iq4nl).
constexpr i8 kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                 1,    13,   25,  38,  53,  69,  89,  113};

struct block_q4_K {
    u16 d;             // super-block scale for quants
    u16 dmin;          // super-block scale for mins
    u8 scales[12];     // 8 x 6-bit scales followed by 8 x 6-bit mins
    u8 qs[QK_K / 2];   // 128 bytes -> 256 nibbles
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K layout");

struct block_q5_K {
    u16 d;             // super-block scale for quants
    u16 dmin;          // super-block scale for mins
    u8 scales[12];     // 8 x 6-bit scales followed by 8 x 6-bit mins
    u8 qh[QK_K / 8];   // 32 bytes; byte l carries the high bit of element 64k+l
                       // (mask 1<<2k) and of element 64k+32+l (mask 2<<2k)
    u8 qs[QK_K / 2];   // 128 bytes -> 256 low nibbles
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K layout");

struct block_q6_K {
    u8 ql[QK_K / 2];      // lower 4 bits, 128 bytes
    u8 qh[QK_K / 4];      // upper 2 bits, 64 bytes
    i8 scales[QK_K / 16]; // 16 signed 8-bit scales
    u16 d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K layout");

// ---------------------------------------------------------------------------
// GGML tensor types supported by this engine.
// ---------------------------------------------------------------------------
enum class TensorType : u32 {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ4_NL = 20,
    BF16 = 30,
    Unknown = 0xFFFFFFFFu,
};

inline const char* type_name(TensorType t) {
    switch (t) {
        case TensorType::F32: return "F32";
        case TensorType::F16: return "F16";
        case TensorType::Q4_0: return "Q4_0";
        case TensorType::Q4_1: return "Q4_1";
        case TensorType::Q5_0: return "Q5_0";
        case TensorType::Q5_1: return "Q5_1";
        case TensorType::Q8_0: return "Q8_0";
        case TensorType::Q2_K: return "Q2_K";
        case TensorType::Q3_K: return "Q3_K";
        case TensorType::Q4_K: return "Q4_K";
        case TensorType::Q5_K: return "Q5_K";
        case TensorType::Q6_K: return "Q6_K";
        case TensorType::Q8_K: return "Q8_K";
        case TensorType::IQ4_NL: return "IQ4_NL";
        case TensorType::BF16: return "BF16";
        default: return "UNKNOWN";
    }
}

inline u32 type_block_elems(TensorType t) {
    switch (t) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16: return 1;
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0: return QK;
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::Q8_K: return QK_K;
        case TensorType::IQ4_NL: return QK;
        default: return 0;
    }
}

inline u32 type_block_bytes(TensorType t) {
    switch (t) {
        case TensorType::F32: return 4;
        case TensorType::F16: return 2;
        case TensorType::BF16: return 2;
        case TensorType::Q4_0: return 18;
        case TensorType::Q4_1: return 20;
        case TensorType::Q5_0: return 22;
        case TensorType::Q5_1: return 24;
        case TensorType::Q8_0: return 34;
        case TensorType::Q2_K: return 84;
        case TensorType::Q3_K: return 110;
        case TensorType::Q4_K: return 144;
        case TensorType::Q5_K: return 176;
        case TensorType::Q6_K: return 210;
        case TensorType::Q8_K: return 292;
        case TensorType::IQ4_NL: return 18;
        default: return 0;
    }
}

// Bytes needed for `n` elements of type `t` (n must be a multiple of the block
// element count for block formats).
inline u64 type_row_bytes(TensorType t, u64 n) {
    const u32 be = type_block_elems(t);
    if (be == 0) return 0;
    return (n / be) * u64(type_block_bytes(t));
}

inline bool type_supported(TensorType t) {
    switch (t) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
        case TensorType::Q4_0:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::IQ4_NL: return true;
        default: return false;
    }
}

// get_scale_min_k4 helper from the GGML Q4_K format.
inline void q4k_scale_min(int j, const u8* q, u8* d, u8* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = static_cast<u8>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<u8>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

}  // namespace moksha

#endif  // MOKSHA_CORE_TYPES_H
