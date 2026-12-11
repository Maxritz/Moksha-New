// MOKSHA — portable scalar reference kernels (the Gate A/B oracle).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/topology.h"
#include "kernels/kernels.h"
#include "kernels/iq_tables.h"
#include "kernels/iq1s_grid.h"

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define MOKSHA_DOT_AVX2 1
#endif

namespace moksha::kern {

void dequant_row(TensorType t, const void* src, f32* dst, u32 n) {
    switch (t) {
        case TensorType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(f32));
            return;
        case TensorType::F16: {
            const u16* s = static_cast<const u16*>(src);
            for (u32 i = 0; i < n; ++i) dst[i] = half_to_float(s[i]);
            return;
        }
        case TensorType::BF16: {
            const u16* s = static_cast<const u16*>(src);
            for (u32 i = 0; i < n; ++i) dst[i] = bf16_to_float(s[i]);
            return;
        }
        case TensorType::Q8_0: {
            const block_q8_0* b = static_cast<const block_q8_0*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = half_to_float(b[i].d);
                for (u32 j = 0; j < QK; ++j) dst[i * QK + j] = d * f32(b[i].qs[j]);
            }
            return;
        }
        case TensorType::Q4_0: {
            const block_q4_0* b = static_cast<const block_q4_0*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = half_to_float(b[i].d);
                for (u32 j = 0; j < QK / 2; ++j) {
                    const u8 v = b[i].qs[j];
                    dst[i * QK + j] = d * (f32(v & 0x0F) - 8.0f);
                    dst[i * QK + j + QK / 2] = d * (f32(v >> 4) - 8.0f);
                }
            }
            return;
        }
        case TensorType::Q4_1: {
            const block_q4_1* b = static_cast<const block_q4_1*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = half_to_float(b[i].d);
                const f32 m = half_to_float(b[i].m);
                for (u32 j = 0; j < QK / 2; ++j) {
                    dst[i * QK + j] = f32(b[i].qs[j] & 0x0F) * d + m;
                    dst[i * QK + j + QK / 2] = f32(b[i].qs[j] >> 4) * d + m;
                }
            }
            return;
        }
        case TensorType::Q2_0: {
            const block_q2_0* b = static_cast<const block_q2_0*>(src);
            for (u32 i = 0; i < n / QK2_0; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK2_0;
                for (u32 j = 0; j < QK2_0 / 4; ++j) {
                    const u8 q = b[i].qs[j];
                    y[j * 4 + 0] = (f32(i32(q & 3) - 1)) * d;
                    y[j * 4 + 1] = (f32(i32((q >> 2) & 3) - 1)) * d;
                    y[j * 4 + 2] = (f32(i32((q >> 4) & 3) - 1)) * d;
                    y[j * 4 + 3] = (f32(i32((q >> 6) & 3) - 1)) * d;
                }
            }
            return;
        }
        case TensorType::Q5_0: {
            const block_q5_0* b = static_cast<const block_q5_0*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = half_to_float(b[i].d);
                u32 qh = 0;
                std::memcpy(&qh, b[i].qh, sizeof(qh));
                for (u32 j = 0; j < QK / 2; ++j) {
                    const u32 h0 = ((qh >> j) & 1u) << 4;
                    const u32 h1 = ((qh >> (j + 16)) & 1u) << 4;
                    const i32 x0 = i32((b[i].qs[j] & 0x0F) | h0) - 16;
                    const i32 x1 = i32((b[i].qs[j] >> 4) | h1) - 16;
                    dst[i * QK + j] = d * f32(x0);
                    dst[i * QK + j + QK / 2] = d * f32(x1);
                }
            }
            return;
        }
        case TensorType::Q5_1: {
            const block_q5_1* b = static_cast<const block_q5_1*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = half_to_float(b[i].d);
                const f32 m = half_to_float(b[i].m);
                u32 qh = 0;
                std::memcpy(&qh, b[i].qh, sizeof(qh));
                for (u32 j = 0; j < QK / 2; ++j) {
                    const u32 h0 = ((qh >> j) & 1u) << 4;
                    const u32 h1 = ((qh >> (j + 16)) & 1u) << 4;
                    const u32 x0 = (b[i].qs[j] & 0x0F) | h0;
                    const u32 x1 = (b[i].qs[j] >> 4) | h1;
                    dst[i * QK + j] = d * f32(x0) + m;
                    dst[i * QK + j + QK / 2] = d * f32(x1) + m;
                }
            }
            return;
        }
        case TensorType::IQ4_NL: {
            const block_iq4_nl* b = static_cast<const block_iq4_nl*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = half_to_float(b[i].d);
                for (u32 j = 0; j < QK / 2; ++j) {
                    dst[i * QK + j] = d * f32(kIq4NlValues[b[i].qs[j] & 0x0F]);
                    dst[i * QK + j + QK / 2] = d * f32(kIq4NlValues[b[i].qs[j] >> 4]);
                }
            }
            return;
        }
        case TensorType::IQ4_XS: {
            const block_iq4_xs* b = static_cast<const block_iq4_xs*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const u8* q = b[i].qs;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                    const u32 ls = ((b[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((b[i].scales_h >> (2 * ib)) & 3) << 4);
                    const f32 dl = d * f32(i32(ls) - 32);
                    for (u32 j = 0; j < 16; ++j) {
                        y[ib * 32 + j] = dl * f32(kIq4NlValues[q[j] & 0x0F]);
                        y[ib * 32 + 16 + j] = dl * f32(kIq4NlValues[q[j] >> 4]);
                    }
                    q += 16;
                }
            }
            return;
        }
        case TensorType::IQ1_S: {
            const block_iq1_s* b = static_cast<const block_iq1_s*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const u8* qs = b[i].qs;
                const u16* qh = b[i].qh;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                    const f32 dl = d * (2.0f * f32((qh[ib] >> 12) & 7) + 1.0f);
                    const f32 delta = (qh[ib] & 0x8000) ? -0.125f : 0.125f;
                    for (u32 l = 0; l < 4; ++l) {
                        const u64 gi = (u64)qs[l] | ((u64)((qh[ib] >> (3 * l)) & 7) << 8);
                        const i8* grid = reinterpret_cast<const i8*>(kIq1sGrid + gi);
                        for (u32 j = 0; j < 8; ++j) y[j] = dl * (f32(grid[j]) + delta);
                        y += 8;
                    }
                    qs += 4;
                }
            }
            return;
        }
        case TensorType::IQ1_M: {
            const block_iq1_m* b = static_cast<const block_iq1_m*>(src);
            const f32 delta0 = 0.125f;
            for (u32 i = 0; i < n / QK_K; ++i) {
                const u16* sc = reinterpret_cast<const u16*>(b[i].scales);
                const u16 su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) |
                                 (sc[3] & 0xf000);
                const f32 d = half_to_float(su);
                const u8* qs = b[i].qs;
                const u8* qh = b[i].qh;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib = 0; ib < QK_K / 32; ++ib) {
                    const f32 dl1 = d * (2.0f * f32((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1.0f);
                    const f32 dl2 = d * (2.0f * f32((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1.0f);
                    const u32 idx0 = qs[0] | ((u32(qh[0]) << 8) & 0x700);
                    const u32 idx1 = qs[1] | ((u32(qh[0]) << 4) & 0x700);
                    const u32 idx2 = qs[2] | ((u32(qh[1]) << 8) & 0x700);
                    const u32 idx3 = qs[3] | ((u32(qh[1]) << 4) & 0x700);
                    const f32 d0 = (qh[0] & 0x08) ? -delta0 : delta0;
                    const f32 d1 = (qh[0] & 0x80) ? -delta0 : delta0;
                    const f32 d2 = (qh[1] & 0x08) ? -delta0 : delta0;
                    const f32 d3 = (qh[1] & 0x80) ? -delta0 : delta0;
                    const u32 idxs[4] = {idx0, idx1, idx2, idx3};
                    const f32 dl[4] = {dl1, dl1, dl2, dl2};
                    const f32 dd[4] = {d0, d1, d2, d3};
                    for (u32 l = 0; l < 4; ++l) {
                        const i8* grid = reinterpret_cast<const i8*>(kIq1sGrid + idxs[l]);
                        for (u32 j = 0; j < 8; ++j) y[j] = dl[l] * (f32(grid[j]) + dd[l]);
                        y += 8;
                    }
                    qs += 4;
                    qh += 2;
                }
            }
            return;
        }
        case TensorType::IQ2_XXS: {
            const block_iq2_xxs* b = static_cast<const block_iq2_xxs*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    u32 aux32[2];
                    std::memcpy(aux32, b[i].qs + 4 * ib32, 2 * sizeof(u32));
                    const u8* aux8 = reinterpret_cast<const u8*>(aux32);
                    const f32 db = d * (0.5f + f32(aux32[1] >> 28)) * 0.25f;
                    for (u32 l = 0; l < 4; ++l) {
                        const u8* grid = reinterpret_cast<const u8*>(iqt::iq2xxs_grid + aux8[l]);
                        const u8 signs = iqt::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        for (u32 j = 0; j < 8; ++j)
                            y[j] = db * f32(grid[j]) * ((signs & iqt::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        y += 8;
                    }
                }
            }
            return;
        }
        case TensorType::IQ3_XXS: {
            const block_iq3_xxs* b = static_cast<const block_iq3_xxs*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const u8* qs = b[i].qs;
                const u8* ss = qs + QK_K / 4;  // scales_and_signs
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    u32 aux32;
                    std::memcpy(&aux32, ss + 4 * ib32, sizeof(u32));
                    const f32 db = d * (0.5f + f32(aux32 >> 28)) * 0.5f;
                    for (u32 l = 0; l < 4; ++l) {
                        const u8 signs = iqt::ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const u8* g1 = reinterpret_cast<const u8*>(iqt::iq3xxs_grid + qs[2 * l + 0]);
                        const u8* g2 = reinterpret_cast<const u8*>(iqt::iq3xxs_grid + qs[2 * l + 1]);
                        for (u32 j = 0; j < 4; ++j) {
                            y[j + 0] = db * f32(g1[j]) * ((signs & iqt::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * f32(g2[j]) * ((signs & iqt::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        case TensorType::IQ3_S: {
            const block_iq3_s* b = static_cast<const block_iq3_s*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const u8* qs = b[i].qs;
                const u8* qh = b[i].qh;
                const u8* signs = b[i].signs;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                    const f32 db1 = d * (1.0f + 2.0f * f32(b[i].scales[ib32 / 2] & 0x0F));
                    const f32 db2 = d * (1.0f + 2.0f * f32(b[i].scales[ib32 / 2] >> 4));
                    for (u32 l = 0; l < 4; ++l) {
                        const u8* g1 = reinterpret_cast<const u8*>(iqt::iq3s_grid + (u32(qs[2 * l + 0]) | ((u32(qh[0]) << (8 - 2 * l)) & 256)));
                        const u8* g2 = reinterpret_cast<const u8*>(iqt::iq3s_grid + (u32(qs[2 * l + 1]) | ((u32(qh[0]) << (7 - 2 * l)) & 256)));
                        for (u32 j = 0; j < 4; ++j) {
                            y[j + 0] = db1 * f32(g1[j]) * ((signs[l] & iqt::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db1 * f32(g2[j]) * ((signs[l] & iqt::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (u32 l = 0; l < 4; ++l) {
                        const u8* g1 = reinterpret_cast<const u8*>(iqt::iq3s_grid + (u32(qs[2 * l + 0]) | ((u32(qh[1]) << (8 - 2 * l)) & 256)));
                        const u8* g2 = reinterpret_cast<const u8*>(iqt::iq3s_grid + (u32(qs[2 * l + 1]) | ((u32(qh[1]) << (7 - 2 * l)) & 256)));
                        for (u32 j = 0; j < 4; ++j) {
                            y[j + 0] = db2 * f32(g1[j]) * ((signs[l] & iqt::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db2 * f32(g2[j]) * ((signs[l] & iqt::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
            return;
        }
        case TensorType::IQ2_S: {
            const block_iq2_s* b = static_cast<const block_iq2_s*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const u8* qs = b[i].qs;
                const u8* qh = b[i].qh;
                const u8* signs = qs + QK_K / 8;  // second half of qs
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    const f32 db0 = d * (0.5f + f32(b[i].scales[ib32] & 0x0F)) * 0.25f;
                    const f32 db1 = d * (0.5f + f32(b[i].scales[ib32] >> 4)) * 0.25f;
                    for (u32 l = 0; l < 4; ++l) {
                        const f32 dl = (l / 2 == 0) ? db0 : db1;
                        const u32 gi = u32(qs[l]) | ((u32(qh[ib32]) << (8 - 2 * l)) & 0x300);
                        const u8* grid = reinterpret_cast<const u8*>(iqt::iq2s_grid + gi);
                        for (u32 j = 0; j < 8; ++j)
                            y[j] = dl * f32(grid[j]) * ((signs[l] & iqt::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        y += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            return;
        }
        case TensorType::IQ2_XS: {
            const block_iq2_xs* b = static_cast<const block_iq2_xs*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    const f32 db0 = d * (0.5f + f32(b[i].scales[ib32] & 0x0F)) * 0.25f;
                    const f32 db1 = d * (0.5f + f32(b[i].scales[ib32] >> 4)) * 0.25f;
                    for (u32 l = 0; l < 4; ++l) {
                        const u16 q = b[i].qs[4 * ib32 + l];
                        const u8* grid = reinterpret_cast<const u8*>(iqt::iq2xs_grid + (q & 511));
                        const u8 signs = iqt::ksigns_iq2xs[q >> 9];
                        const f32 db = (l / 2 == 0) ? db0 : db1;
                        for (u32 j = 0; j < 8; ++j)
                            y[j] = db * f32(grid[j]) * ((signs & iqt::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        y += 8;
                    }
                }
            }
            return;
        }
        case TensorType::ROCMFP4: {
            const block_rocmfp4* b = static_cast<const block_rocmfp4*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d0 = ue4m3_to_fp32(b[i].e[0]);
                const f32 d1 = ue4m3_to_fp32(b[i].e[1]);
                f32* y = dst + static_cast<u64>(i) * QK;
                for (u32 j = 0; j < QK / 2; ++j) {
                    y[j] = f32(kRocmFp4Values[b[i].qs[j] & 0x0F]) * d0;
                    y[j + QK / 2] = f32(kRocmFp4Values[b[i].qs[j] >> 4]) * d1;
                }
            }
            return;
        }
        case TensorType::ROCMFP4_FAST: {
            const block_rocmfp4_fast* b = static_cast<const block_rocmfp4_fast*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                const f32 d = ue4m3_to_fp32(b[i].e);
                f32* y = dst + static_cast<u64>(i) * QK;
                for (u32 j = 0; j < QK / 2; ++j) {
                    y[j] = f32(kRocmFp4Values[b[i].qs[j] & 0x0F]) * d;
                    y[j + QK / 2] = f32(kRocmFp4Values[b[i].qs[j] >> 4]) * d;
                }
            }
            return;
        }
        case TensorType::ROCMFP6: {
            const block_rocmfp6* b = static_cast<const block_rocmfp6*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                f32* y = dst + static_cast<u64>(i) * QK;
                const u8* q = b[i].qs;
                for (u32 half = 0; half < 2; ++half) {
                    const f32 d = ue4m3_to_fp32(b[i].e[half]);
                    const u8* qh = q + half * 12;
                    for (u32 g = 0; g < 4; ++g) {
                        const u8* s = qh + g * 3;
                        i32 c0 = s[0] & 0x3F;
                        i32 c1 = ((s[0] >> 6) & 3) | ((s[1] & 0x0F) << 2);
                        i32 c2 = ((s[1] >> 4) & 0x0F) | ((s[2] & 3) << 4);
                        i32 c3 = (s[2] >> 2) & 0x3F;
                        i32 v0 = (c0 & 32) ? -(i32(c0 & 31) == 0 ? 32 : i32(c0 & 31)) : i32(c0 & 31);
                        i32 v1 = (c1 & 32) ? -(i32(c1 & 31) == 0 ? 32 : i32(c1 & 31)) : i32(c1 & 31);
                        i32 v2 = (c2 & 32) ? -(i32(c2 & 31) == 0 ? 32 : i32(c2 & 31)) : i32(c2 & 31);
                        i32 v3 = (c3 & 32) ? -(i32(c3 & 31) == 0 ? 32 : i32(c3 & 31)) : i32(c3 & 31);
                        const u32 base = half * 16 + g * 4;
                        y[base + 0] = f32(v0) * d;
                        y[base + 1] = f32(v1) * d;
                        y[base + 2] = f32(v2) * d;
                        y[base + 3] = f32(v3) * d;
                    }
                }
            }
            return;
        }
        case TensorType::ROCMFP2: {
            const block_rocmfp2* b = static_cast<const block_rocmfp2*>(src);
            static const i8 s40[4] = {-4, -1, 1, 4};
            for (u32 i = 0; i < n / QK; ++i) {
                f32* y = dst + static_cast<u64>(i) * QK;
                for (u32 half = 0; half < 2; ++half) {
                    const f32 d = ue4m3_to_fp32(b[i].e[half]);
                    const u8* qh = b[i].qs + half * 4;
                    for (u32 j = 0; j < 16; ++j) {
                        const u8 code = (qh[j / 4] >> (2 * (j % 4))) & 3u;
                        y[half * 16 + j] = f32(s40[code]) * d;
                    }
                }
            }
            return;
        }
        case TensorType::MXFP4: {
            const block_mxfp4* b = static_cast<const block_mxfp4*>(src);
            for (u32 i = 0; i < n / QK; ++i) {
                // E8M0: d = 2^(e-127). kFp4Values is the E2M1 table scaled 2x
                // (i8 cannot hold 0.5), so halve the scale to compensate.
                const f32 d = std::ldexp(1.0f, i32(b[i].e) - 128);
                for (u32 j = 0; j < QK / 2; ++j) {
                    dst[i * QK + j] = d * f32(kFp4Values[b[i].qs[j] & 0x0F]);
                    dst[i * QK + j + QK / 2] = d * f32(kFp4Values[b[i].qs[j] >> 4]);
                }
            }
            return;
        }
        case TensorType::NVFP4: {
            const block_nvfp4* b = static_cast<const block_nvfp4*>(src);
            for (u32 i = 0; i < n / QK_NVFP4; ++i) {
                f32* y = dst + static_cast<u64>(i) * QK_NVFP4;
                for (u32 s = 0; s < 4; ++s) {
                    const f32 d = ue4m3_to_fp32(b[i].d[s]);
                    const u8* q = b[i].qs + s * 8;
                    for (u32 j = 0; j < 8; ++j) {
                        y[s * 16 + j] = d * f32(kFp4Values[q[j] & 0x0F]);
                        y[s * 16 + 8 + j] = d * f32(kFp4Values[q[j] >> 4]);
                    }
                }
            }
            return;
        }
        case TensorType::Q1_0: {
            const block_q1_0* b = static_cast<const block_q1_0*>(src);
            for (u32 i = 0; i < n / QK1_0; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK1_0;
                for (u32 j = 0; j < QK1_0 / 8; ++j) {
                    const u8 q = b[i].qs[j];
                    for (u32 k = 0; k < 8; ++k)
                        y[j * 8 + k] = ((q >> k) & 1) ? -d : d;
                }
            }
            return;
        }
        case TensorType::PQ2_0: {
            const block_pq2_0* b = static_cast<const block_pq2_0*>(src);
            for (u32 i = 0; i < n / 128; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * 128;
                for (u32 j = 0; j < 32; ++j) {
                    const u8 q = b[i].qs[j];
                    y[j * 4 + 0] = (f32(i32(q & 3) - 1)) * d;
                    y[j * 4 + 1] = (f32(i32((q >> 2) & 3) - 1)) * d;
                    y[j * 4 + 2] = (f32(i32((q >> 4) & 3) - 1)) * d;
                    y[j * 4 + 3] = (f32(i32((q >> 6) & 3) - 1)) * d;
                }
            }
            return;
        }
        case TensorType::TQ2_0: {
            const block_tq2_0* b = static_cast<const block_tq2_0*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK_K;
                // Stage-major: 32-byte stages, then 4 two-bit planes, then 32 lanes.
                for (u32 j = 0; j < QK_K / 4; j += 32) {
                    for (u32 l = 0; l < 4; ++l) {
                        for (u32 m = 0; m < 32; ++m) {
                            const u8 q = (b[i].qs[j + m] >> (l * 2)) & 3;
                            *y++ = (f32(i32(q) - 1)) * d;
                        }
                    }
                }
            }
            return;
        }
        case TensorType::PTQ1_0: {
            const block_ptq1_0* b = static_cast<const block_ptq1_0*>(src);
            static const u8 pow3[5] = {1, 3, 9, 27, 81};
            for (u32 i = 0; i < n / 128; ++i) {
                const f32 d = half_to_float(b[i].d);
                const u8* qs = b[i].qs;
                const u8* qh = b[i].qh;
                f32* y = dst + (u64)i * 128;
                for (u32 m = 0; m < 16; ++m) {
                    const u8 byte = qs[m];
                    for (u32 t = 0; t < 5; ++t) {
                        const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                        y[m + 16 * t] = (f32(digit) - 1.0f) * d;
                    }
                }
                for (u32 m = 0; m < 8; ++m) {
                    const u8 byte = qs[16 + m];
                    for (u32 t = 0; t < 5; ++t) {
                        const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                        y[80 + m + 8 * t] = (f32(digit) - 1.0f) * d;
                    }
                }
                for (u32 h = 0; h < 2; ++h) {
                    const u8 byte = qh[h];
                    for (u32 t = 0; t < 4; ++t) {
                        const u8 digit = static_cast<u8>((static_cast<u8>(byte * pow3[t]) * 3) >> 8);
                        y[120 + h + 2 * t] = (f32(digit) - 1.0f) * d;
                    }
                }
            }
            return;
        }
        case TensorType::TQ1_0: {
            const block_tq1_0* b = static_cast<const block_tq1_0*>(src);
            static const u8 pow3[5] = {1, 3, 9, 27, 81};
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK_K;
                u32 e = 0;
                for (u32 l = 0; l < 5; ++l)
                    for (u32 m = 0; m < 32; ++m) {
                        const u8 q = static_cast<u8>(b[i].qs[m] * pow3[l]);
                        const i32 xi = (i32(q) * 3) >> 8;
                        y[e++] = f32(xi - 1) * d;
                    }
                for (u32 l = 0; l < 5; ++l)
                    for (u32 m = 0; m < 16; ++m) {
                        const u8 q = static_cast<u8>(b[i].qs[32 + m] * pow3[l]);
                        const i32 xi = (i32(q) * 3) >> 8;
                        y[e++] = f32(xi - 1) * d;
                    }
                for (u32 l = 0; l < 4; ++l)
                    for (u32 j = 0; j < 4; ++j) {
                        const u8 q = static_cast<u8>(b[i].qh[j] * pow3[l]);
                        const i32 xi = (i32(q) * 3) >> 8;
                        y[e++] = f32(xi - 1) * d;
                    }
            }
            return;
        }
        case TensorType::Q2_K: {
            const block_q2_K* b = static_cast<const block_q2_K*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const f32 min = half_to_float(b[i].dmin);
                const u8* q = b[i].qs;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                u32 is = 0;
                for (u32 nb = 0; nb < QK_K; nb += 128) {
                    u32 shift = 0;
                    for (u32 j = 0; j < 4; ++j) {
                        u8 sc = b[i].scales[is++];
                        f32 dl = d * f32(sc & 0x0F);
                        f32 ml = min * f32(sc >> 4);
                        for (u32 l = 0; l < 16; ++l) {
                            y[nb + j * 32 + l] = dl * f32((q[l] >> shift) & 3) - ml;
                        }
                        sc = b[i].scales[is++];
                        dl = d * f32(sc & 0x0F);
                        ml = min * f32(sc >> 4);
                        for (u32 l = 0; l < 16; ++l) {
                            y[nb + j * 32 + 16 + l] = dl * f32((q[l + 16] >> shift) & 3) - ml;
                        }
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case TensorType::Q3_K: {
            const block_q3_K* b = static_cast<const block_q3_K*>(src);
            const u32 kmask1 = 0x03030303u;
            const u32 kmask2 = 0x0F0F0F0Fu;
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d_all = half_to_float(b[i].d);
                // 16 six-bit scales packed into 12 bytes (ggml layout).
                u32 aux[4] = {0, 0, 0, 0};
                std::memcpy(aux, b[i].scales, 12);
                const i8* scales = reinterpret_cast<const i8*>(aux);
                const u32 tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                u32 is = 0;
                const u8* q = b[i].qs;
                const u8* hm = b[i].hmask;
                u8 m = 1;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                for (u32 nb = 0; nb < QK_K; nb += 128) {
                    u32 shift = 0;
                    for (u32 j = 0; j < 4; ++j) {
                        f32 dl = d_all * f32(i32(scales[is++]) - 32);
                        for (u32 l = 0; l < 16; ++l) {
                            const i32 hi = (hm[l] & m) ? 0 : 4;
                            y[nb + j * 32 + l] = dl * f32(i32((q[l] >> shift) & 3) - hi);
                        }
                        dl = d_all * f32(i32(scales[is++]) - 32);
                        for (u32 l = 0; l < 16; ++l) {
                            const i32 hi = (hm[l + 16] & m) ? 0 : 4;
                            y[nb + j * 32 + 16 + l] =
                                dl * f32(i32((q[l + 16] >> shift) & 3) - hi);
                        }
                        shift += 2;
                        m = static_cast<u8>(m << 1);
                    }
                    q += 32;
                    // hmask is not advanced: its 32 bytes hold one bit per element
                    // and the m bit walks all eight planes across both halves.
                }
            }
            return;
        }
        case TensorType::Q4_K: {
            const block_q4_K* b = static_cast<const block_q4_K*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const f32 dmin = half_to_float(b[i].dmin);
                const u8* q = b[i].qs;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                u32 is = 0;
                for (u32 blk = 0; blk < QK_K; blk += 64) {
                    u8 sc = 0, m = 0;
                    q4k_scale_min(static_cast<int>(is), b[i].scales, &sc, &m);
                    const f32 d1 = d * f32(sc);
                    const f32 m1 = dmin * f32(m);
                    q4k_scale_min(static_cast<int>(is + 1), b[i].scales, &sc, &m);
                    const f32 d2 = d * f32(sc);
                    const f32 m2 = dmin * f32(m);
                    for (u32 l = 0; l < 32; ++l) y[blk + l] = d1 * f32(q[l] & 0x0F) - m1;
                    for (u32 l = 0; l < 32; ++l) y[blk + 32 + l] = d2 * f32(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case TensorType::Q5_K: {
            const block_q5_K* b = static_cast<const block_q5_K*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                const f32 dmin = half_to_float(b[i].dmin);
                const u8* ql = b[i].qs;
                const u8* qh = b[i].qh;
                f32* y = dst + static_cast<u64>(i) * QK_K;
                u32 is = 0;
                u8 u1 = 1, u2 = 2;  // high-bit masks for the two 32-wide halves
                for (u32 blk = 0; blk < QK_K; blk += 64) {
                    u8 sc = 0, m = 0;
                    q4k_scale_min(static_cast<int>(is), b[i].scales, &sc, &m);
                    const f32 d1 = d * f32(sc);
                    const f32 m1 = dmin * f32(m);
                    q4k_scale_min(static_cast<int>(is + 1), b[i].scales, &sc, &m);
                    const f32 d2 = d * f32(sc);
                    const f32 m2 = dmin * f32(m);
                    for (u32 l = 0; l < 32; ++l) {
                        const u32 hi = (qh[l] & u1) ? 16u : 0u;
                        y[blk + l] = d1 * f32(u32(ql[l] & 0x0F) + hi) - m1;
                    }
                    for (u32 l = 0; l < 32; ++l) {
                        const u32 hi = (qh[l] & u2) ? 16u : 0u;
                        y[blk + 32 + l] = d2 * f32(u32(ql[l] >> 4) + hi) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = static_cast<u8>(u1 << 2);
                    u2 = static_cast<u8>(u2 << 2);
                }
            }
            return;
        }
        case TensorType::Q6_K: {
            const block_q6_K* b = static_cast<const block_q6_K*>(src);
            for (u32 i = 0; i < n / QK_K; ++i) {
                const f32 d = half_to_float(b[i].d);
                f32* y = dst + static_cast<u64>(i) * QK_K;
                const u8* ql = b[i].ql;
                const u8* qh = b[i].qh;
                const i8* sc = b[i].scales;
                for (u32 half = 0; half < 2; ++half) {
                    for (u32 l = 0; l < 32; ++l) {
                        const u32 is = l / 16;
                        const i8 q1 = static_cast<i8>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const i8 q2 = static_cast<i8>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const i8 q3 = static_cast<i8>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const i8 q4 = static_cast<i8>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0] = d * f32(sc[is + 0]) * f32(q1);
                        y[l + 32] = d * f32(sc[is + 2]) * f32(q2);
                        y[l + 64] = d * f32(sc[is + 4]) * f32(q3);
                        y[l + 96] = d * f32(sc[is + 6]) * f32(q4);
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            for (u32 i = 0; i < n; ++i) dst[i] = 0.0f;
            return;
    }
}

namespace {

// Accumulate one dequantized block into a dot product without heap traffic.
template <typename Block, typename Fn>
inline void gemv_generic(const void* w, const f32* x, f32* y, u32 rows, u32 cols,
                         u32 block_elems, Fn dequant_block) {
    const u32 nb = cols / block_elems;
    const Block* W = static_cast<const Block*>(w);
    f32 buf[QK_K];
    for (u32 r = 0; r < rows; ++r) {
        const Block* row = W + static_cast<u64>(r) * nb;
        f32 acc = 0.0f;
        for (u32 b = 0; b < nb; ++b) {
            dequant_block(row[b], buf);
            const f32* xb = x + static_cast<u64>(b) * block_elems;
            for (u32 j = 0; j < block_elems; ++j) acc += buf[j] * xb[j];
        }
        y[r] = acc;
    }
}

void gemv_f16_scalar(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const u16* W = static_cast<const u16*>(w);
    for (u32 r = 0; r < rows; ++r) {
        const u16* row = W + static_cast<u64>(r) * cols;
        f32 acc = 0.0f;
        for (u32 j = 0; j < cols; ++j) acc += half_to_float(row[j]) * x[j];
        y[r] = acc;
    }
}

void gemv_bf16_scalar(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const u16* W = static_cast<const u16*>(w);
    for (u32 r = 0; r < rows; ++r) {
        const u16* row = W + static_cast<u64>(r) * cols;
        f32 acc = 0.0f;
        for (u32 j = 0; j < cols; ++j) acc += bf16_to_float(row[j]) * x[j];
        y[r] = acc;
    }
}

void gemv_q4_k_scalar(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    gemv_generic<block_q4_K>(w, x, y, rows, cols, QK_K, [](const block_q4_K& b, f32* out) {
        dequant_row(TensorType::Q4_K, &b, out, QK_K);
    });
}

void gemv_q5_k_scalar(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    gemv_generic<block_q5_K>(w, x, y, rows, cols, QK_K, [](const block_q5_K& b, f32* out) {
        dequant_row(TensorType::Q5_K, &b, out, QK_K);
    });
}

void gemv_q6_k_scalar(const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    gemv_generic<block_q6_K>(w, x, y, rows, cols, QK_K, [](const block_q6_K& b, f32* out) {
        dequant_row(TensorType::Q6_K, &b, out, QK_K);
    });
}

}  // namespace

#if defined(MOKSHA_DOT_AVX2)
namespace {
// AVX2 dot: 4 FMA chains (Zen3 FMA latency 4 needs >=4 to saturate 2 ports).
// Per-function target attribute: this TU is built without -mavx2, and the
// caller checks CPUID first, so non-AVX2 machines never execute it.
__attribute__((target("avx2,fma"))) f32 dot_avx2(const f32* a, const f32* b, u32 n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), a3);
    }
    for (; i + 8 <= n; i += 8)
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
    const __m256 tot = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 lo = _mm256_castps256_ps128(tot);
    __m128 hi = _mm256_extractf128_ps(tot, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    f32 acc = _mm_cvtss_f32(s);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}
}  // namespace
#endif

f32 dot_f32(const f32* a, const f32* b, u32 n) {
#if defined(MOKSHA_DOT_AVX2)
    static const bool s_avx2 = cpu_has(kIsaAvx2) && cpu_has(kIsaFma);
    if (s_avx2 && n >= 8) return dot_avx2(a, b, n);
#endif
    f32 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    u32 i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    f32 s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void matvec_scalar(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    switch (t) {
        case TensorType::Q4_1: {
            const block_q4_1* W = static_cast<const block_q4_1*>(w);
            const u32 nb = cols / QK;
            f32 buf[QK_K];
            for (u32 r = 0; r < rows; ++r) {
                const block_q4_1* row = W + static_cast<u64>(r) * nb;
                f32 acc = 0.0f;
                for (u32 b = 0; b < nb; ++b) {
                    dequant_row(TensorType::Q4_1, &row[b], buf, QK);
                    const f32* xb = x + static_cast<u64>(b) * QK;
                    for (u32 j = 0; j < QK; ++j) acc += buf[j] * xb[j];
                }
                y[r] = acc;
            }
            return;
        }
        case TensorType::Q2_0: {
            const block_q2_0* W = static_cast<const block_q2_0*>(w);
            const u32 nb = cols / QK2_0;
            f32 buf[QK_K];
            for (u32 r = 0; r < rows; ++r) {
                const block_q2_0* row = W + static_cast<u64>(r) * nb;
                f32 acc = 0.0f;
                for (u32 b = 0; b < nb; ++b) {
                    dequant_row(TensorType::Q2_0, &row[b], buf, QK2_0);
                    const f32* xb = x + static_cast<u64>(b) * QK2_0;
                    for (u32 j = 0; j < QK2_0; ++j) acc += buf[j] * xb[j];
                }
                y[r] = acc;
            }
            return;
        }
        case TensorType::F32: {
            const f32* W = static_cast<const f32*>(w);
            for (u32 r = 0; r < rows; ++r) {
                y[r] = dot_f32(W + static_cast<u64>(r) * cols, x, cols);
            }
            return;
        }
        case TensorType::F16:
            gemv_f16_scalar(w, x, y, rows, cols);
            return;
        case TensorType::BF16:
            gemv_bf16_scalar(w, x, y, rows, cols);
            return;
        case TensorType::Q8_0: {
            const block_q8_0* W = static_cast<const block_q8_0*>(w);
            const u32 nb = cols / QK;
            for (u32 r = 0; r < rows; ++r) {
                const block_q8_0* row = W + static_cast<u64>(r) * nb;
                f32 acc = 0;
                for (u32 b = 0; b < nb; ++b) {
                    const f32 d = half_to_float(row[b].d);
                    for (u32 j = 0; j < QK; ++j) {
                        acc += d * f32(row[b].qs[j]) * x[static_cast<u64>(b) * QK + j];
                    }
                }
                y[r] = acc;
            }
            return;
        }
        case TensorType::Q4_0: {
            const block_q4_0* W = static_cast<const block_q4_0*>(w);
            const u32 nb = cols / QK;
            for (u32 r = 0; r < rows; ++r) {
                const block_q4_0* row = W + static_cast<u64>(r) * nb;
                f32 acc = 0;
                for (u32 b = 0; b < nb; ++b) {
                    const f32 d = half_to_float(row[b].d);
                    const f32* xb = x + static_cast<u64>(b) * QK;
                    for (u32 j = 0; j < QK / 2; ++j) {
                        const u8 v = row[b].qs[j];
                        acc += d * (f32(v & 0x0F) - 8.0f) * xb[j];
                        acc += d * (f32(v >> 4) - 8.0f) * xb[j + QK / 2];
                    }
                }
                y[r] = acc;
            }
            return;
        }
        case TensorType::Q5_0:
            gemv_generic<block_q5_0>(w, x, y, rows, cols, QK, [](const block_q5_0& b, f32* o) {
                dequant_row(TensorType::Q5_0, &b, o, QK);
            });
            return;
        case TensorType::Q5_1:
            gemv_generic<block_q5_1>(w, x, y, rows, cols, QK, [](const block_q5_1& b, f32* o) {
                dequant_row(TensorType::Q5_1, &b, o, QK);
            });
            return;
        case TensorType::IQ4_NL:
            gemv_generic<block_iq4_nl>(w, x, y, rows, cols, QK,
                                       [](const block_iq4_nl& b, f32* o) {
                                           dequant_row(TensorType::IQ4_NL, &b, o, QK);
                                       });
            return;
        case TensorType::Q2_K:
            gemv_generic<block_q2_K>(w, x, y, rows, cols, QK_K,
                                     [](const block_q2_K& b, f32* o) {
                                         dequant_row(TensorType::Q2_K, &b, o, QK_K);
                                     });
            return;
        case TensorType::Q3_K:
            gemv_generic<block_q3_K>(w, x, y, rows, cols, QK_K,
                                     [](const block_q3_K& b, f32* o) {
                                         dequant_row(TensorType::Q3_K, &b, o, QK_K);
                                     });
            return;
        case TensorType::IQ4_XS:
            gemv_generic<block_iq4_xs>(w, x, y, rows, cols, QK_K,
                                       [](const block_iq4_xs& b, f32* o) {
                                           dequant_row(TensorType::IQ4_XS, &b, o, QK_K);
                                       });
            return;
        case TensorType::MXFP4:
            gemv_generic<block_mxfp4>(w, x, y, rows, cols, QK,
                                      [](const block_mxfp4& b, f32* o) {
                                          dequant_row(TensorType::MXFP4, &b, o, QK);
                                      });
            return;
        case TensorType::ROCMFP4:
            gemv_generic<block_rocmfp4>(w, x, y, rows, cols, QK,
                                        [](const block_rocmfp4& b, f32* o) {
                                            dequant_row(TensorType::ROCMFP4, &b, o, QK);
                                        });
            return;
        case TensorType::ROCMFP4_FAST:
            gemv_generic<block_rocmfp4_fast>(w, x, y, rows, cols, QK,
                                             [](const block_rocmfp4_fast& b, f32* o) {
                                                 dequant_row(TensorType::ROCMFP4_FAST, &b, o, QK);
                                             });
            return;
        case TensorType::ROCMFP6:
            gemv_generic<block_rocmfp6>(w, x, y, rows, cols, QK,
                                        [](const block_rocmfp6& b, f32* o) {
                                            dequant_row(TensorType::ROCMFP6, &b, o, QK);
                                        });
            return;
        case TensorType::ROCMFP2:
            gemv_generic<block_rocmfp2>(w, x, y, rows, cols, QK,
                                        [](const block_rocmfp2& b, f32* o) {
                                            dequant_row(TensorType::ROCMFP2, &b, o, QK);
                                        });
            return;
        case TensorType::IQ2_XXS:
            gemv_generic<block_iq2_xxs>(w, x, y, rows, cols, QK_K,
                                        [](const block_iq2_xxs& b, f32* o) {
                                            dequant_row(TensorType::IQ2_XXS, &b, o, QK_K);
                                        });
            return;
        case TensorType::IQ2_XS:
            gemv_generic<block_iq2_xs>(w, x, y, rows, cols, QK_K,
                                       [](const block_iq2_xs& b, f32* o) {
                                           dequant_row(TensorType::IQ2_XS, &b, o, QK_K);
                                       });
            return;
        case TensorType::IQ2_S:
            gemv_generic<block_iq2_s>(w, x, y, rows, cols, QK_K,
                                      [](const block_iq2_s& b, f32* o) {
                                          dequant_row(TensorType::IQ2_S, &b, o, QK_K);
                                      });
            return;
        case TensorType::IQ3_XXS:
            gemv_generic<block_iq3_xxs>(w, x, y, rows, cols, QK_K,
                                        [](const block_iq3_xxs& b, f32* o) {
                                            dequant_row(TensorType::IQ3_XXS, &b, o, QK_K);
                                        });
            return;
        case TensorType::IQ3_S:
            gemv_generic<block_iq3_s>(w, x, y, rows, cols, QK_K,
                                      [](const block_iq3_s& b, f32* o) {
                                          dequant_row(TensorType::IQ3_S, &b, o, QK_K);
                                      });
            return;
        case TensorType::IQ1_S:
            gemv_generic<block_iq1_s>(w, x, y, rows, cols, QK_K,
                                      [](const block_iq1_s& b, f32* o) {
                                          dequant_row(TensorType::IQ1_S, &b, o, QK_K);
                                      });
            return;
        case TensorType::IQ1_M:
            gemv_generic<block_iq1_m>(w, x, y, rows, cols, QK_K,
                                      [](const block_iq1_m& b, f32* o) {
                                          dequant_row(TensorType::IQ1_M, &b, o, QK_K);
                                      });
            return;
        case TensorType::NVFP4:
            gemv_generic<block_nvfp4>(w, x, y, rows, cols, QK_NVFP4,
                                      [](const block_nvfp4& b, f32* o) {
                                          dequant_row(TensorType::NVFP4, &b, o, QK_NVFP4);
                                      });
            return;
        case TensorType::Q1_0:
            gemv_generic<block_q1_0>(w, x, y, rows, cols, QK1_0,
                                     [](const block_q1_0& b, f32* o) {
                                         dequant_row(TensorType::Q1_0, &b, o, QK1_0);
                                     });
            return;
        case TensorType::TQ2_0:
            gemv_generic<block_tq2_0>(w, x, y, rows, cols, QK_K,
                                      [](const block_tq2_0& b, f32* o) {
                                          dequant_row(TensorType::TQ2_0, &b, o, QK_K);
                                      });
            return;
        case TensorType::TQ1_0:
            gemv_generic<block_tq1_0>(w, x, y, rows, cols, QK_K,
                                      [](const block_tq1_0& b, f32* o) {
                                          dequant_row(TensorType::TQ1_0, &b, o, QK_K);
                                      });
            return;
        case TensorType::PTQ1_0:
            gemv_generic<block_ptq1_0>(w, x, y, rows, cols, 128,
                                       [](const block_ptq1_0& b, f32* o) {
                                           dequant_row(TensorType::PTQ1_0, &b, o, 128);
                                       });
            return;
        case TensorType::PQ2_0:
            gemv_generic<block_pq2_0>(w, x, y, rows, cols, 128,
                                      [](const block_pq2_0& b, f32* o) {
                                          dequant_row(TensorType::PQ2_0, &b, o, 128);
                                      });
            return;
        case TensorType::Q4_K:
            gemv_q4_k_scalar(w, x, y, rows, cols);
            return;
        case TensorType::Q5_K:
            gemv_q5_k_scalar(w, x, y, rows, cols);
            return;
        case TensorType::Q6_K:
            gemv_q6_k_scalar(w, x, y, rows, cols);
            return;
        default: {
            for (u32 r = 0; r < rows; ++r) y[r] = 0.0f;
            return;
        }
    }
}

GemvFn scalar_gemv(TensorType t) {
    switch (t) {
        case TensorType::F32:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::F32, w, x, y, r, c);
            };
        case TensorType::F16:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::F16, w, x, y, r, c);
            };
        case TensorType::BF16:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::BF16, w, x, y, r, c);
            };
        case TensorType::Q8_0:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q8_0, w, x, y, r, c);
            };
        case TensorType::Q4_0:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q4_0, w, x, y, r, c);
            };
        case TensorType::Q4_1:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                gemv_generic<block_q4_1>(w, x, y, r, c, QK,
                                         [](const block_q4_1& b, f32* o) {
                                             dequant_row(TensorType::Q4_1, &b, o, QK);
                                         });
            };
        case TensorType::Q2_0:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                gemv_generic<block_q2_0>(w, x, y, r, c, QK2_0,
                                         [](const block_q2_0& b, f32* o) {
                                             dequant_row(TensorType::Q2_0, &b, o, QK2_0);
                                         });
            };
        case TensorType::Q4_K:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q4_K, w, x, y, r, c);
            };
        case TensorType::Q6_K:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q6_K, w, x, y, r, c);
            };
        case TensorType::Q5_K:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                gemv_q5_k_scalar(w, x, y, r, c);
            };
        case TensorType::Q5_0:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q5_0, w, x, y, r, c);
            };
        case TensorType::Q5_1:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q5_1, w, x, y, r, c);
            };
        case TensorType::IQ4_NL:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::IQ4_NL, w, x, y, r, c);
            };
        case TensorType::IQ1_S:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::IQ1_S, w, x, y, r, c);
            };
        case TensorType::IQ1_M:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::IQ1_M, w, x, y, r, c);
            };
        case TensorType::IQ4_XS:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::IQ4_XS, w, x, y, r, c);
            };
        case TensorType::MXFP4:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::MXFP4, w, x, y, r, c);
            };
        case TensorType::Q2_K:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q2_K, w, x, y, r, c);
            };
        case TensorType::Q3_K:
            return [](const void* w, const f32* x, f32* y, u32 r, u32 c) {
                matvec_scalar(TensorType::Q3_K, w, x, y, r, c);
            };
        default:
            return nullptr;
    }
}

void quantize_q8_0_row(const f32* x, block_q8_0* out, u32 n) {
    const u32 nb = n / QK;
    for (u32 b = 0; b < nb; ++b) {
        const f32* xb = x + static_cast<u64>(b) * QK;
        f32 amax = 0.0f;
        for (u32 j = 0; j < QK; ++j) {
            const f32 a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        const f32 d = amax / 127.0f;
        const f32 inv = d != 0.0f ? 1.0f / d : 0.0f;
        out[b].d = float_to_half(d);
        for (u32 j = 0; j < QK; ++j) {
            i32 q = static_cast<i32>(std::lrintf(xb[j] * inv));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            out[b].qs[j] = static_cast<i8>(q);
        }
    }
}

// Q4_0 quantize: symmetric 4-bit, scale = amax/7, zero-point fixed at 8.
// `out` points at `nblocks` contiguous block_q4_0 (used by the compressed KV ring).
void quantize_q4_0_row(const f32* x, block_q4_0* out, u32 nblocks) {
    for (u32 b = 0; b < nblocks; ++b) {
        const f32* xb = x + static_cast<u64>(b) * QK;
        f32 amax = 0.0f;
        for (u32 j = 0; j < QK; ++j) {
            const f32 a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        const f32 d = amax / 7.0f;
        const f32 inv = d != 0.0f ? 1.0f / d : 0.0f;
        out[b].d = float_to_half(d);
        for (u32 j = 0; j < QK / 2; ++j) {
            i32 lo = static_cast<i32>(std::lrintf(xb[j] * inv)) + 8;
            i32 hi = static_cast<i32>(std::lrintf(xb[j + QK / 2] * inv)) + 8;
            if (lo < 0) lo = 0; else if (lo > 15) lo = 15;
            if (hi < 0) hi = 0; else if (hi > 15) hi = 15;
            out[b].qs[j] = static_cast<u8>((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
    }
}

void rmsnorm(f32* out, const f32* x, const f32* w, u32 n, f32 eps) {
#if defined(__x86_64__) || defined(_M_X64)
    box::rmsnorm(out, x, w, n, eps);  // vrsqrtps+Newton lowering (AVX2)
#else
    f32 sum = 0.0f;
    for (u32 i = 0; i < n; ++i) sum += x[i] * x[i];
    const f32 scale = 1.0f / std::sqrt(sum / f32(n) + eps);
    for (u32 i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
#endif
}

void exp_neg_inplace(f32* x, u32 n) {
#if defined(__x86_64__) || defined(_M_X64)
    box::exp_neg_inplace(x, n);
    return;
#endif
    for (u32 i = 0; i < n; ++i) x[i] = std::exp(x[i]);
}


void softmax_inplace(f32* x, u32 n) {
#if defined(__x86_64__) || defined(_M_X64)
    box::softmax_inplace(x, n);  // vmaxps + rcpps+Newton lowering (AVX2)
    return;
#endif
    if (n == 0) return;
    f32 mx = x[0];
    for (u32 i = 1; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
    f32 sum = 0.0f;
    for (u32 i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const f32 inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (u32 i = 0; i < n; ++i) x[i] *= inv;
}

void swiglu(f32* out, const f32* gate, const f32* up, u32 n) {
#if defined(__x86_64__) || defined(_M_X64)
    box::swiglu(out, gate, up, n);  // exp-LUT lowering (AVX2)
    return;
#endif
    for (u32 i = 0; i < n; ++i) {
        const f32 g = gate[i];
        const f32 silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void situ(f32* out, const f32* gate, const f32* up, u32 n, f32 scale, f32 gate_beta, f32 up_beta) {
#if defined(__x86_64__) || defined(_M_X64)
    box::situ(out, gate, up, n, scale, gate_beta, up_beta);  // AVX2 exp lowering
    return;
#endif
    for (u32 i = 0; i < n; ++i) {
        const f32 g = gate[i] * scale, u = up[i] * scale;
        out[i] = (gate_beta * std::tanh(g / gate_beta) / (1.0f + std::exp(-g))) *
                 (up_beta * std::tanh(u / up_beta));
    }
}

// gpt-oss (LLM_FFN_SWIGLU_OAI_MOE): x = min(gate, limit); y = clamp(up, -limit, limit);
// glu = x * sigmoid(alpha*x); out = glu * (y + 1). alpha = 1.702, limit = 7.0.
void swiglu_oai(f32* out, const f32* gate, const f32* up, u32 n) {
#if defined(__x86_64__) || defined(_M_X64)
    box::swiglu_oai(out, gate, up, n);  // vmaxps/vminps clamp + exp-LUT (AVX2)
    return;
#endif
    constexpr f32 alpha = 1.702f;
    constexpr f32 limit = 7.0f;
    for (u32 i = 0; i < n; ++i) {
        const f32 x = std::min(gate[i], limit);
        const f32 y = std::max(-limit, std::min(up[i], limit));
        const f32 glu = x / (1.0f + std::exp(alpha * (-x)));
        out[i] = glu * (y + 1.0f);
    }
}

// YaRN (NTK-by-parts) RoPE with NEOX half-split pairing, matching ggml's
// rope_yarn + rotate_pairs(n_dims, n_dims/2). cos/sin carry `mscale`.
void rope_inplace_yarn(f32* q, f32* k, u32 n_head, u32 n_head_kv, u32 head_dim, u32 pos,
                       f32 theta, f32 freq_scale, f32 corr0, f32 corr1, f32 ext_factor,
                       f32 mscale) {
    const u32 half = head_dim / 2;
    const f32 denom = std::max(0.001f, corr1 - corr0);
    auto rot = [&](f32* v) {
        for (u32 i = 0; i < half; ++i) {
            const f32 inv = std::pow(theta, -2.0f * f32(i) / f32(head_dim));
            const f32 theta_extrap = f32(pos) * inv;
            const f32 theta_interp = freq_scale * theta_extrap;
            f32 ramp_mix = 1.0f - std::min(1.0f, std::max(0.0f, (f32(i) - corr0) / denom));
            ramp_mix *= ext_factor;
            const f32 ang = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            const f32 c = std::cos(ang) * mscale, s = std::sin(ang) * mscale;
            const f32 a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    };
    for (u32 h = 0; h < n_head; ++h) rot(q + static_cast<u64>(h) * head_dim);
    for (u32 h = 0; h < n_head_kv; ++h) rot(k + static_cast<u64>(h) * head_dim);
}

// Two pairings, matching llama.cpp's per-arch choice: NEOX half-split pairs
// (i, i + head_dim/2), which the Qwen/Gemma/Phi families use, and ggml's
// ROPE_TYPE_NORM consecutive pairs (2i, 2i+1), which the llama family uses.
// The GGUF's q/k rows are permuted at conversion for the NORM archs, so the
// pairing has to follow the architecture; the wrong one rotates the wrong pairs.
void rope_inplace(f32* q, f32* k, u32 n_head, u32 n_head_kv, u32 head_dim, u32 pos,
                  f32 theta, bool adjacent) {
    const u32 half = head_dim / 2;
    // The rotation angles depend only on (i, pos, head_dim) — identical for
    // every head. Compute cos/sin once per pair (was: pow+cos+sin per head
    // per pair, i.e. ~40x redundant trig per token).
    thread_local std::vector<f32> cs, sn;
    if (cs.size() < half) {
        cs.resize(half);
        sn.resize(half);
    }
    for (u32 i = 0; i < half; ++i) {
        const f32 inv = std::pow(theta, -2.0f * f32(i) / f32(head_dim));
        const f32 ang = f32(pos) * inv;
        cs[i] = std::cos(ang);
        sn[i] = std::sin(ang);
    }
    auto rot = [&](f32* v) {
        for (u32 i = 0; i < half; ++i) {
            const f32 c = cs[i], s = sn[i];
            const u32 ia = adjacent ? 2 * i : i;
            const u32 ib = adjacent ? 2 * i + 1 : i + half;
            const f32 a = v[ia], b = v[ib];
            v[ia] = a * c - b * s;
            v[ib] = a * s + b * c;
        }
    };
    for (u32 h = 0; h < n_head; ++h) rot(q + static_cast<u64>(h) * head_dim);
    for (u32 h = 0; h < n_head_kv; ++h) rot(k + static_cast<u64>(h) * head_dim);
}

void vec_add(f32* dst, const f32* src, u32 n) {
    for (u32 i = 0; i < n; ++i) dst[i] += src[i];
}

void vec_scale(f32* dst, f32 s, u32 n) {
    for (u32 i = 0; i < n; ++i) dst[i] *= s;
}

void vec_copy(f32* dst, const f32* src, u32 n) {
    if (dst != src) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(f32));
}

}  // namespace moksha::kern
