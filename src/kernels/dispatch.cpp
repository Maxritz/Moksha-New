// MOKSHA — runtime kernel selection (CPUID/Win) with a scalar fallback.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/topology.h"
#include "kernels/kernels.h"

namespace moksha::kern {

const KernelTable& table() {
    static KernelTable t;
    static bool init = false;
    static char isa_buf[256];
    if (init) return t;
    init = true;

    const Topology& topo = topology_detect();
    for (u32 i = 0; i < 256; ++i) t.gemv[i] = nullptr;

    const TensorType types[] = {TensorType::F32,   TensorType::F16,   TensorType::BF16,
                                TensorType::Q8_0,  TensorType::Q4_0,  TensorType::Q5_0,
                                TensorType::Q5_1,  TensorType::Q2_K,  TensorType::Q3_K,
                                TensorType::Q4_K,  TensorType::Q5_K,  TensorType::Q6_K,
                                TensorType::IQ4_NL, TensorType::IQ1_S, TensorType::IQ1_M,
                                TensorType::PTQ1_0, TensorType::PQ2_0};
    for (TensorType ty : types) t.gemv[static_cast<u32>(ty)] = scalar_gemv(ty);

    t.avx2 = cpu_has(kIsaAvx2) && cpu_has(kIsaFma);
    t.avx_vnni = cpu_has(kIsaAvxVnni);
    bool ptq1_avx512 = false;
    if (t.avx2) {
        t.gemv[static_cast<u32>(TensorType::F32)] = avx2::gemv_f32;
        t.gemv[static_cast<u32>(TensorType::F16)] = avx2::gemv_f16;
        t.gemv[static_cast<u32>(TensorType::BF16)] = avx2::gemv_bf16;
        // Q8_0 stays on the avx2 cvt+FMA path: the madd lowering measured
        // slower (sign/abs port pressure) and this path needs no activation
        // quant at all. Everything else quantized goes through the zen3_box
        // integer-dot (vpmaddubsw/vpmaddwd) lowerings, which need no VNNI:
        // Zen3 (and every AVX2 machine) runs them at full speed.
        t.gemv[static_cast<u32>(TensorType::Q8_0)] = avx2::gemv_q8_0;
        t.gemv[static_cast<u32>(TensorType::Q4_0)] = box::gemv_q4_0;
        t.gemv[static_cast<u32>(TensorType::Q4_1)] = box::gemv_q4_1;
        t.gemv[static_cast<u32>(TensorType::Q5_0)] = box::gemv_q5_0;
        t.gemv[static_cast<u32>(TensorType::Q5_1)] = box::gemv_q5_1;
        t.gemv[static_cast<u32>(TensorType::Q4_K)] = box::gemv_q4_K;
        t.gemv[static_cast<u32>(TensorType::Q5_K)] = box::gemv_q5_K;
        t.gemv[static_cast<u32>(TensorType::Q6_K)] = box::gemv_q6_K;
        t.gemv[static_cast<u32>(TensorType::Q2_K)] = box::gemv_q2_K;
        t.gemv[static_cast<u32>(TensorType::Q3_K)] = box::gemv_q3_K;
        // The IQ2 family and Q2_0 decode a grid index per eight weights, which
        // is why they were left on the scalar oracle; the sign flip and the
        // dot are vector now, and inkling2_loop's experts are all of these.
        t.gemv[static_cast<u32>(TensorType::IQ2_S)] = box::gemv_iq2_s;
        t.gemv[static_cast<u32>(TensorType::IQ2_XS)] = avx2::gemv_iq2_xs;
        t.gemv[static_cast<u32>(TensorType::IQ2_XXS)] = avx2::gemv_iq2_xxs;
        t.gemv[static_cast<u32>(TensorType::IQ1_S)] = avx2::gemv_iq1_s;
        t.gemv[static_cast<u32>(TensorType::Q2_0)] = box::gemv_q2_0;
        t.gemv[static_cast<u32>(TensorType::IQ4_NL)] = avx2::gemv_iq4_nl;
        t.gemv[static_cast<u32>(TensorType::MXFP4)] = avx2::gemv_mxfp4;
        t.gemv[static_cast<u32>(TensorType::ROCMFP4)] = avx2::gemv_rocmfp4;
        t.gemv[static_cast<u32>(TensorType::ROCMFP4_FAST)] = avx2::gemv_rocmfp4_fast;
        t.gemv[static_cast<u32>(TensorType::IQ4_XS)] = avx2::gemv_iq4_xs;
        t.gemv[static_cast<u32>(TensorType::NVFP4)] = avx2::gemv_nvfp4;
        t.gemv[static_cast<u32>(TensorType::Q1_0)] = avx2::gemv_q1_0;
        t.gemv[static_cast<u32>(TensorType::PTQ1_0)] = avx2::gemv_ptq1_0;
        t.gemv[static_cast<u32>(TensorType::PQ2_0)] = avx2::gemv_pq2_0;
        // AVX-512F path is a non-VNNI PTQ1 specialization; topology_detect has
        // verified full ZMM/opmask state. MOKSHA_FORCE_AVX2=1 keeps an explicit
        // baseline override for controlled comparisons and compatibility checks.
#if !defined(_MSC_VER)
        if (cpu_has(kIsaAvx512f) && !std::getenv("MOKSHA_FORCE_AVX2")) {
            t.gemv[static_cast<u32>(TensorType::PTQ1_0)] =
                std::getenv("MOKSHA_PTQ1_ROW1") ? avx2::gemv_ptq1_0_avx512
                                                 : avx2::gemv_ptq1_0_avx512_r2;
            t.ptq1_avx512 = true;
            t.ptq1_gemv_rows2 = !std::getenv("MOKSHA_PTQ1_ROW1");
            ptq1_avx512 = true;
            if (!std::getenv("MOKSHA_PTQ1_TILE2")) t.ptq1_gemm_tile4 = true;
        }
#endif
    }

    char isa[96];
    isa_string(topo.isa, isa, sizeof(isa));
    const char* gemv_desc = !t.avx2
                                ? "scalar"
                                : ptq1_avx512
                                      ? (t.ptq1_gemm_tile4
                                           ? (t.ptq1_gemv_rows2
                                                ? "avx2+fma; PTQ1_0 AVX-512F/FMA row-2 GEMV + tile-4 GEMM (non-VNNI)"
                                                : "avx2+fma; PTQ1_0 AVX-512F/FMA GEMV + tile-4 GEMM (non-VNNI)")
                                           : "avx2+fma; PTQ1_0 AVX-512F/FMA tile-2 (non-VNNI)")
                                      : "avx2+fma int-dot (f32/f16/bf16/q8_0/q4_0/q4_1/q5_0/q5_1/q4_k/q5_k/q6_k/q2_k/q3_k/iq2_s/iq2_xs/iq2_xxs/iq1_s/q2_0/iq4_nl/iq4_xs/mxfp4/nvfp4/ptq1_0)";
    std::snprintf(isa_buf, sizeof(isa_buf), "%s | gemv: %s", isa, gemv_desc);
    t.isa = isa_buf;
    return t;
}

bool has_gemv(TensorType t) {
    const u32 id = static_cast<u32>(t);
    return id < 256 && table().gemv[id] != nullptr;
}

void matvec(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const u32 id = static_cast<u32>(t);
    const KernelTable& k = table();
    if (id < 256 && k.gemv[id]) {
        k.gemv[id](w, x, y, rows, cols);
        return;
    }
    matvec_scalar(t, w, x, y, rows, cols);
}

}  // namespace moksha::kern
