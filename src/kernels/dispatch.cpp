// MOKSHA — runtime kernel selection (CPUID/Win) with a scalar fallback.
#include <cstdio>
#include <cstring>

#include "core/topology.h"
#include "kernels/kernels.h"

namespace moksha::kern {

const KernelTable& table() {
    static KernelTable t;
    static bool init = false;
    static char isa_buf[192];
    if (init) return t;
    init = true;

    const Topology& topo = topology_detect();
    for (u32 i = 0; i < 128; ++i) t.gemv[i] = nullptr;

    const TensorType types[] = {TensorType::F32,   TensorType::F16,   TensorType::BF16,
                                TensorType::Q8_0,  TensorType::Q4_0,  TensorType::Q5_0,
                                TensorType::Q5_1,  TensorType::Q2_K,  TensorType::Q3_K,
                                TensorType::Q4_K,  TensorType::Q5_K,  TensorType::Q6_K,
                                TensorType::IQ4_NL, TensorType::IQ1_S, TensorType::IQ1_M,
                                TensorType::PTQ1_0};
    for (TensorType ty : types) t.gemv[static_cast<u32>(ty)] = scalar_gemv(ty);

    t.avx2 = cpu_has(kIsaAvx2) && cpu_has(kIsaFma);
    t.avx_vnni = cpu_has(kIsaAvxVnni);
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
        t.gemv[static_cast<u32>(TensorType::IQ4_NL)] = avx2::gemv_iq4_nl;
        t.gemv[static_cast<u32>(TensorType::MXFP4)] = avx2::gemv_mxfp4;
        t.gemv[static_cast<u32>(TensorType::ROCMFP4)] = avx2::gemv_rocmfp4;
        t.gemv[static_cast<u32>(TensorType::ROCMFP4_FAST)] = avx2::gemv_rocmfp4_fast;
        t.gemv[static_cast<u32>(TensorType::IQ4_XS)] = avx2::gemv_iq4_xs;
        t.gemv[static_cast<u32>(TensorType::NVFP4)] = avx2::gemv_nvfp4;
        t.gemv[static_cast<u32>(TensorType::Q1_0)] = avx2::gemv_q1_0;
    }

    char isa[96];
    isa_string(topo.isa, isa, sizeof(isa));
    std::snprintf(isa_buf, sizeof(isa_buf), "%s | gemv: %s", isa,
                  t.avx2 ? "avx2+fma int-dot (f32/f16/bf16/q8_0/q4_0/q4_1/q5_0/q5_1/q4_k/q5_k/"
                           "q6_k/q2_k/q3_k/iq4_nl/iq4_xs/mxfp4), scalar (iq2/iq3/tq/q2_0)"
                         : "scalar");
    t.isa = isa_buf;
    return t;
}

bool has_gemv(TensorType t) {
    const u32 id = static_cast<u32>(t);
    return id < 128 && table().gemv[id] != nullptr;
}

void matvec(TensorType t, const void* w, const f32* x, f32* y, u32 rows, u32 cols) {
    const u32 id = static_cast<u32>(t);
    const KernelTable& k = table();
    if (id < 128 && k.gemv[id]) {
        k.gemv[id](w, x, y, rows, cols);
        return;
    }
    matvec_scalar(t, w, x, y, rows, cols);
}

}  // namespace moksha::kern
