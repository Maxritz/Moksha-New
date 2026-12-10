// MOKSHA — core scalar types, quant block layouts and GGML type helpers.
//
// Everything here is header-only and freestanding enough to be used by the
// scalar oracle kernels, the AVX2 kernels and the GGUF parser alike.
#ifndef MOKSHA_CORE_TYPES_H
#define MOKSHA_CORE_TYPES_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>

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
constexpr u32 QK_NVFP4 = 64;  // elements per NVFP4 block
constexpr u32 QK1_0 = 128;    // elements per Q1_0 block
constexpr u32 QK2_0 = 64;     // elements per Q2_0 block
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

// Q4_1: 32 elements, 20 bytes. fp16 scale + min + 16 nibble bytes.
struct block_q4_1 {
    u16 d;
    u16 m;
    u8 qs[QK / 2];
};
static_assert(sizeof(block_q4_1) == 20, "block_q4_1 layout");

// Q2_0: 64 elements, 18 bytes. fp16 scale + 16 bytes (4 2-bit codes each).
struct block_q2_0 {
    u16 d;
    u8 qs[QK2_0 / 4];
};
static_assert(sizeof(block_q2_0) == 18, "block_q2_0 layout");

// PQ2_0: 128 elements, 34 bytes. The Q2_0 codec at group 128: one fp16 scale
// per 128 weights, four 2-bit codes per byte, value (q - 1) * d.
struct block_pq2_0 {
    u16 d;
    u8 qs[128 / 4];
};
static_assert(sizeof(block_pq2_0) == 34, "block_pq2_0 layout");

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

// IQ1_S: 256 elements, 50 bytes. fp16 scale + 32 qs bytes + 8 u16 qh (grid idx + scale + sign).
struct block_iq1_s {
    u16 d;
    u8 qs[QK_K / 8];    // 32 bytes: grid index low 8 bits
    u16 qh[QK_K / 32];  // 8 u16: bits 8-10 grid idx, 12-14 scale, 15 sign
};
static_assert(sizeof(block_iq1_s) == 2 + 32 + 16, "block_iq1_s layout");

// IQ1_M: 256 elements, 56 bytes. 32 qs + 16 qh + 8 scale bytes (4 u16).
struct block_iq1_m {
    u8 qs[QK_K / 8];       // 32 bytes: grid index low 8 bits
    u8 qh[QK_K / 16];      // 16 bytes: grid idx high bits + sign
    u8 scales[QK_K / 32];  // 8 bytes: 4 u16 packed super-block scale
};
static_assert(sizeof(block_iq1_m) == 32 + 16 + 8, "block_iq1_m layout");

// IQ2_XXS: 256 elements, 66 bytes. fp16 scale + 32 u16 grid/sign indices.
struct block_iq2_xxs {
    u16 d;
    u16 qs[QK_K / 8];  // 32 u16
};
static_assert(sizeof(block_iq2_xxs) == 2 + 64, "block_iq2_xxs layout");

// IQ2_XS: 256 elements, 74 bytes. fp16 scale + 32 u16 indices + 8 nibble scales.
struct block_iq2_xs {
    u16 d;
    u16 qs[QK_K / 8];
    u8 scales[QK_K / 32];  // 8 bytes
};
static_assert(sizeof(block_iq2_xs) == 2 + 64 + 8, "block_iq2_xs layout");

// IQ2_S: 256 elements, 82 bytes. fp16 scale + 64 qs + 8 qh + 8 nibble scales.
struct block_iq2_s {
    u16 d;
    u8 qs[QK_K / 4];    // 64 bytes: 32 grid indices + 32 sign bytes
    u8 qh[QK_K / 32];   // 8 bytes: 2 high bits per 32-elem sub-block
    u8 scales[QK_K / 32];  // 8 bytes
};
static_assert(sizeof(block_iq2_s) == 2 + 64 + 8 + 8, "block_iq2_s layout");

// IQ3_XXS: 256 elements, 98 bytes. fp16 scale + 96 qs (64 grid + 32 scale/sign).
struct block_iq3_xxs {
    u16 d;
    u8 qs[3 * QK_K / 8];  // 96 bytes
};
static_assert(sizeof(block_iq3_xxs) == 2 + 96, "block_iq3_xxs layout");

// IQ3_S: 256 elements, 110 bytes.
struct block_iq3_s {
    u16 d;
    u8 qs[QK_K / 4];    // 64
    u8 qh[QK_K / 32];   // 8
    u8 signs[QK_K / 8]; // 32
    u8 scales[QK_K / 64];  // 4
};
static_assert(sizeof(block_iq3_s) == 2 + 64 + 8 + 32 + 4, "block_iq3_s layout");

// IQ4_XS: 256 elements, 136 bytes. 8 sub-blocks of 32; 6-bit per-sub-block
// scales (4 in scales_l, 2 high bits per sub-block in scales_h) + iq4_nl codebook.
struct block_iq4_xs {
    u16 d;            // fp16 super-block scale
    u16 scales_h;     // 2 high scale bits per 32-elem sub-block (2 bits * 8)
    u8 scales_l[4];   // 4 low scale bits per sub-block (2 sub-blocks per byte)
    u8 qs[QK_K / 2];  // 128 bytes -> 256 nibbles
};
static_assert(sizeof(block_iq4_xs) == 2 + 2 + 4 + 128, "block_iq4_xs layout");

// MXFP4: 32 elements, 17 bytes. E8M0 shared exponent + 16 packed E2M1 nibbles.
struct block_mxfp4 {
    u8 e;         // E8M0 scale (bias 127)
    u8 qs[QK / 2];  // 16 bytes -> 32 nibbles
};
static_assert(sizeof(block_mxfp4) == 1 + 16, "block_mxfp4 layout");

// NVFP4: 64 elements, 36 bytes. 4 UE4M3 sub-block scales (one per 16 elems) + 32
// packed E2M1 nibbles. Sub-block s owns qs[s*8..s*8+8); byte j holds element s*16+j
// in the low nibble and element s*16+j+8 in the high nibble.
struct block_nvfp4 {
    u8 d[4];        // UE4M3 scale per 16-element sub-block
    u8 qs[QK_NVFP4 / 2];  // 32 bytes -> 64 nibbles
};
static_assert(sizeof(block_nvfp4) == 4 + 32, "block_nvfp4 layout");

// Q1_0: 128 elements, 18 bytes. fp16 scale + 1 sign bit per element.
struct block_q1_0 {
    u16 d;
    u8 qs[QK1_0 / 8];  // 16 bytes -> 128 sign bits
};
static_assert(sizeof(block_q1_0) == 2 + 16, "block_q1_0 layout");

// TQ2_0: 256 elements, 66 bytes. 2-bit ternary codes (0,1,2,3 -> -1,0,+1,+1... (q-1)).
struct block_tq2_0 {
    u8 qs[QK_K / 4];  // 64 bytes -> 256 2-bit codes
    u16 d;
};
static_assert(sizeof(block_tq2_0) == 64 + 2, "block_tq2_0 layout");

// TQ1_0: 256 elements, 54 bytes. base-3 packed trits (5/byte) + 4 high trits/byte.
struct block_tq1_0 {
    u8 qs[(QK_K - 4 * QK_K / 64) / 5];  // 48 bytes
    u8 qh[QK_K / 64];                   // 4 bytes
    u16 d;
};
static_assert(sizeof(block_tq1_0) == 48 + 4 + 2, "block_tq1_0 layout");

// PTQ1_0: 128 elements, 28 bytes. Prism/Bonsai ternary, group-128 TQ1_0 packing.
struct block_ptq1_0 {
    u8 qs[24];   // 120 weights, 5 base-3 digits per byte
    u8 qh[2];    // 8 weights, 4 digits per byte
    u16 d;       // fp16 block scale
};
static_assert(sizeof(block_ptq1_0) == 24 + 2 + 2, "block_ptq1_0 layout");

// ROCmFP4: 32 elements, 18 bytes. 16 packed Codebook10 nibbles + 2 UE4M3 half-scales.
struct block_rocmfp4 {
    u8 qs[QK / 2];  // 16 bytes -> 32 nibbles
    u8 e[2];        // UE4M3 scale per 16-weight half
};
static_assert(sizeof(block_rocmfp4) == 16 + 2, "block_rocmfp4 layout");

// ROCmFP4_FAST: 32 elements, 17 bytes. Single UE4M3 scale for the whole block.
struct block_rocmfp4_fast {
    u8 qs[QK / 2];
    u8 e;
};
static_assert(sizeof(block_rocmfp4_fast) == 16 + 1, "block_rocmfp4_fast layout");

// ROCmFP6: 32 elements, 26 bytes. 24 packed 6-bit codes (4/3 bytes) + 2 UE4M3 half-scales.
struct block_rocmfp6 {
    u8 qs[24];
    u8 e[2];
};
static_assert(sizeof(block_rocmfp6) == 24 + 2, "block_rocmfp6 layout");

// ROCmFP2: 32 elements, 10 bytes. 8 packed 2-bit S40 codes (4/byte) + 2 UE4M3 half-scales.
struct block_rocmfp2 {
    u8 qs[8];
    u8 e[2];
};
static_assert(sizeof(block_rocmfp2) == 8 + 2, "block_rocmfp2 layout");

// UE4M3 (bias 7, no sign) -> float, halved to fold the 2x-scaled kFp4Values LUT.
inline f32 ue4m3_to_fp32(u8 x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const i32 e = (x >> 3) & 0xF;
    const i32 m = x & 7;
    const f32 raw = (e == 0) ? (f32(m) * 0x1p-9f)
                             : (1.0f + f32(m) / 8.0f) * std::ldexp(1.0f, e - 7);
    return raw * 0.5f;
}

// Non-linear 4-bit codebook used by IQ4_NL (ggml kvalues_iq4nl).
constexpr i8 kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                 1,    13,   25,  38,  53,  69,  89,  113};

// E2M1 values (doubled), shared by MXFP4/NVFP4 (ggml kvalues_fp4).
constexpr i8 kFp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ROCmFP4 Codebook10 (AMD-tuned: top magnitude 10 instead of 12).
constexpr i8 kRocmFp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};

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
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16 = 30,
    IQ1_M = 29,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    ROCMFP4 = 100,
    ROCMFP4_FAST = 101,
    ROCMFP6 = 102,
    ROCMFP2 = 107,
    TQ1_0 = 34,
    TQ2_0 = 35,
    PTQ1_0 = 143,  // Prism/Bonsai ternary, group-128 (qs[24]+qh[2]+f16 d = 28 B)
    PQ2_0 = 142,   // Prism Q2_0 codec at group 128 (f16 d + 32 B of 2-bit codes = 34 B)
    Unknown = 0xFFFFFFFFu,
};

inline const char* type_name(TensorType t) {
    switch (t) {
        case TensorType::F32: return "F32";
        case TensorType::F16: return "F16";
        case TensorType::Q4_0: return "Q4_0";
        case TensorType::Q4_1: return "Q4_1";
        case TensorType::Q2_0: return "Q2_0";
        case TensorType::Q5_0: return "Q5_0";
        case TensorType::Q5_1: return "Q5_1";
        case TensorType::Q8_0: return "Q8_0";
        case TensorType::Q2_K: return "Q2_K";
        case TensorType::Q3_K: return "Q3_K";
        case TensorType::Q4_K: return "Q4_K";
        case TensorType::Q5_K: return "Q5_K";
        case TensorType::Q6_K: return "Q6_K";
        case TensorType::Q8_K: return "Q8_K";
        case TensorType::IQ2_XXS: return "IQ2_XXS";
        case TensorType::IQ2_XS: return "IQ2_XS";
        case TensorType::IQ3_XXS: return "IQ3_XXS";
        case TensorType::IQ1_S: return "IQ1_S";
        case TensorType::IQ1_M: return "IQ1_M";
        case TensorType::IQ3_S: return "IQ3_S";
        case TensorType::IQ2_S: return "IQ2_S";
        case TensorType::IQ4_NL: return "IQ4_NL";
        case TensorType::IQ4_XS: return "IQ4_XS";
        case TensorType::BF16: return "BF16";
        case TensorType::MXFP4: return "MXFP4";
        case TensorType::NVFP4: return "NVFP4";
        case TensorType::ROCMFP4: return "ROCMFP4";
        case TensorType::ROCMFP4_FAST: return "ROCMFP4_FAST";
        case TensorType::ROCMFP6: return "ROCMFP6";
        case TensorType::ROCMFP2: return "ROCMFP2";
        case TensorType::Q1_0: return "Q1_0";
        case TensorType::TQ1_0: return "TQ1_0";
        case TensorType::PTQ1_0: return "PTQ1_0";
        case TensorType::PQ2_0: return "PQ2_0";
        case TensorType::TQ2_0: return "TQ2_0";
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
        case TensorType::IQ2_XXS: return QK_K;
        case TensorType::IQ2_XS: return QK_K;
        case TensorType::IQ3_XXS: return QK_K;
        case TensorType::IQ3_S: return QK_K;
        case TensorType::IQ1_S: return QK_K;
        case TensorType::IQ1_M: return QK_K;
        case TensorType::IQ2_S: return QK_K;
        case TensorType::IQ4_NL: return QK;
        case TensorType::IQ4_XS: return QK_K;
        case TensorType::MXFP4: return QK;
        case TensorType::NVFP4: return QK_NVFP4;
        case TensorType::ROCMFP4: return QK;
        case TensorType::ROCMFP4_FAST: return QK;
        case TensorType::ROCMFP6: return QK;
        case TensorType::ROCMFP2: return QK;
        case TensorType::Q1_0: return QK1_0;
        case TensorType::TQ1_0: return QK_K;
        case TensorType::TQ2_0: return QK_K;
        case TensorType::PTQ1_0: return 128;
        case TensorType::PQ2_0: return 128;
        case TensorType::Q2_0: return QK2_0;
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
        case TensorType::IQ2_XXS: return 66;
        case TensorType::IQ2_XS: return 74;
        case TensorType::IQ3_XXS: return 98;
        case TensorType::IQ3_S: return 110;
        case TensorType::IQ1_S: return 50;
        case TensorType::IQ1_M: return 56;
        case TensorType::IQ2_S: return 82;
        case TensorType::IQ4_NL: return 18;
        case TensorType::IQ4_XS: return 136;
        case TensorType::MXFP4: return 17;
        case TensorType::NVFP4: return 36;
        case TensorType::ROCMFP4: return 18;
        case TensorType::ROCMFP4_FAST: return 17;
        case TensorType::ROCMFP6: return 26;
        case TensorType::ROCMFP2: return 10;
        case TensorType::Q1_0: return 18;
        case TensorType::TQ1_0: return 54;
        case TensorType::TQ2_0: return 66;
        case TensorType::PTQ1_0: return 28;
        case TensorType::PQ2_0: return 34;
        case TensorType::Q2_0: return 18;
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
        case TensorType::Q4_1:
        case TensorType::Q2_0:
        case TensorType::PQ2_0:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::IQ4_NL: return true;
        case TensorType::IQ2_XXS: return true;
        case TensorType::IQ2_XS: return true;
        case TensorType::IQ3_XXS: return true;
        case TensorType::IQ3_S: return true;
        case TensorType::IQ1_S: return true;
        case TensorType::IQ1_M: return true;
        case TensorType::IQ2_S: return true;
        case TensorType::IQ4_XS: return true;
        case TensorType::MXFP4: return true;
        case TensorType::NVFP4: return true;
        case TensorType::ROCMFP4: return true;
        case TensorType::ROCMFP4_FAST: return true;
        case TensorType::ROCMFP6: return true;
        case TensorType::ROCMFP2: return true;
        case TensorType::Q1_0: return true;
        case TensorType::PTQ1_0: return true;
        case TensorType::TQ1_0: return true;
        case TensorType::TQ2_0: return true;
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
