// Gate: qwen4exp hyper-connection mixer (first slice of the qwen4exp forward).
//
// Golden values come from tools/qwen4_hc_ref.py, an independent implementation
// of the formulas described for qwen4_exp (grouped RMSNorm per stream, merged
// down|inject rows scaled by 1/hc, silu, up projection, sigmoid gate per stream,
// mean collapse; then residual += block * 2*sigmoid(inject)). Two independent
// implementations of one spec catch index and stream-order mistakes, which is
// where these mixes break; they cannot catch a misreading of the spec itself.
#include <cmath>
#include <cstdio>

#include "core/types.h"
#include "vm/qwen4exp.h"

using moksha::f32;
using moksha::u32;

namespace {

constexpr u32 kHc = 2;
constexpr u32 kEmbd = 4;
constexpr u32 kLowRank = 3;
constexpr f32 kEps = 1e-6f;

// hc=2 n_embd=4 low_rank=3 eps=1e-06  (tools/qwen4_hc_ref.py)
const f32 kX[8] = {
    -0.486130f, -0.824259f, -0.691349f, -0.465466f,
    -0.052372f, -0.828264f, -0.297769f, -0.773569f,
};
const f32 kGamma[8] = {
    0.027734f, 0.696329f, 0.312489f, 0.394107f,
    0.788487f, 0.826898f, 0.914796f, 0.850389f,
};
const f32 kWdi[40] = {
    -0.458401f, -0.783084f, -0.683674f, -0.746320f,
    -0.370653f, -0.517940f, -0.872639f, -0.525652f,
    -0.255589f, -0.139173f, -0.496668f, -0.482229f,
    -0.513762f, -0.491412f, -0.336750f, -0.973116f,
    -0.678577f, -0.661722f, -0.627098f, -0.737287f,
    -0.782132f, -0.044187f, -0.531346f, -0.488513f,
    -0.918332f, -0.906430f, -0.331635f, -0.213341f,
    -0.659514f, -0.989350f, -0.236842f, -0.955392f,
    -0.482839f, -0.171304f, -0.216196f, -0.367242f,
    -0.862695f, -0.727997f, -0.764537f, -0.811134f,
};
const f32 kWu[24] = {
    -0.944537f, -0.262497f, -0.679837f, -0.886746f,
    -0.529794f, -0.862778f, -0.660074f, -0.901694f,
    -0.130771f, -0.271120f, -0.786951f, -0.918167f,
    -0.409257f, -0.421153f, -0.996843f, -0.227373f,
    -0.900706f, -0.815820f, -0.324216f, -0.496048f,
    -0.584673f, -0.142247f, -0.609757f, -0.890112f,
};
const f32 kBlock[4] = {-0.430673f, -0.741910f, -0.676000f, -0.027173f};
const f32 kWantMixed[4] = {-0.007835f, -0.147951f, -0.081646f, -0.142012f};
const f32 kWantInject[2] = {1.698738f, 1.260408f};
const f32 kWantResidual[8] = {
    -1.214285f, -2.078635f, -1.834288f, -0.511409f,
    -0.723443f, -1.984302f, -1.351107f, -0.815910f,
};

int g_fail = 0;

void expect_near(const char* what, u32 idx, f32 got, f32 want) {
    // The reference is printed to 6 decimals, so 2e-5 is quantization, not slack.
    if (std::fabs(got - want) > 2e-5f) {
        std::printf("FAIL %s[%u]: got %.6f want %.6f\n", what, idx, double(got), double(want));
        ++g_fail;
    }
}

}  // namespace

int main() {
    f32 mixed[kEmbd] = {0};
    f32 inject[kHc] = {0};
    moksha::qwen4::hc_mix(kX, kHc, kEmbd, kGamma, kWdi, kLowRank, kWu, kEps, mixed, inject);
    for (u32 i = 0; i < kEmbd; ++i) expect_near("mixed", i, mixed[i], kWantMixed[i]);
    for (u32 s = 0; s < kHc; ++s) expect_near("inject", s, inject[s], kWantInject[s]);

    // hc_init replicates ONE embedding into every stream; the reference starts
    // from two distinct streams, so seed the buffer directly here and check the
    // replication contract separately below.
    f32 residual[kHc * kEmbd];
    for (u32 i = 0; i < kHc * kEmbd; ++i) residual[i] = kX[i];
    moksha::qwen4::hc_combine(residual, kBlock, inject, kHc, kEmbd);
    for (u32 i = 0; i < kHc * kEmbd; ++i) expect_near("residual", i, residual[i], kWantResidual[i]);

    // The head mixer has no inject rows. With hc identical streams the mean must
    // reproduce that stream exactly, which is the property the arch relies on at
    // the start of the trunk (hc_init makes hc copies of the embedding).
    f32 same[kHc * kEmbd];
    for (u32 s = 0; s < kHc; ++s)
        for (u32 i = 0; i < kEmbd; ++i) same[s * kEmbd + i] = kX[i];
    f32 mean[kEmbd] = {0};
    moksha::qwen4::hc_stream_mean(same, kHc, kEmbd, mean);
    for (u32 i = 0; i < kEmbd; ++i) expect_near("mean", i, mean[i], kX[i]);

    // hc_init: every stream must be the same copy of the token embedding.
    f32 seeded[kHc * kEmbd] = {0};
    moksha::qwen4::hc_init(kX, kHc, kEmbd, seeded);
    for (u32 s = 0; s < kHc; ++s)
        for (u32 i = 0; i < kEmbd; ++i)
            expect_near("hc_init", s * kEmbd + i, seeded[s * kEmbd + i], kX[i]);

    if (g_fail) {
        std::printf("test_qwen4_hc: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_qwen4_hc: hc_mix/hc_combine match the reference (hc=%u n_embd=%u lr=%u)\n",
                kHc, kEmbd, kLowRank);
    return 0;
}
