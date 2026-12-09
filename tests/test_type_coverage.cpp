// MOKSHA — every quantisation the loader admits must reach a kernel.
//
// Two lists decide whether a file with a given format runs: `type_supported()`
// (src/core/types.h) decides what `GgufFile::open` accepts, and the kernel table
// decides how a row is multiplied. A type can pass the first and miss the second:
// `matvec()` then falls back to `matvec_scalar()`, whose default branch writes
// zeros. That failure is invisible to every fingerprint in this repo, because a
// model full of zeros still produces deterministic logits — so it is gated here
// once, over every GGML type id, instead of being rediscovered as a "bad model".
//
// Detection: a handled type dequantizes non-zero weight bytes into a non-zero dot
// product, while the default branch writes 0.0f whatever the input. Several byte
// patterns are tried because one pattern can legitimately decode to all zeros in
// a ternary or bit-plane format (0x00 is the obvious one).
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/types.h"
#include "kernels/kernels.h"

using namespace moksha;

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fails;
    } else {
        std::printf("ok   %s\n", what);
    }
}

}  // namespace

int main() {
    // 256 is a multiple of every block width in use (1, 32, 128, 256).
    const u32 kCols = 256;
    std::vector<f32> x(kCols, 1.0f);
    f32 y = 0.0f;

    // Bytes that are not all zero: a scale of 0 would make every dot 0 whatever
    // the kernel, which would make this test unable to tell the two cases apart.
    const u8 patterns[] = {0x02, 0x11, 0x37, 0x55, 0xA5, 0x7F};

    u32 admitted = 0;
    u32 silent = 0;
    for (u32 id = 0; id < 256; ++id) {
        const TensorType t = static_cast<TensorType>(id);
        if (!type_supported(t)) continue;
        ++admitted;

        const u32 be = type_block_elems(t);
        const u32 bb = type_block_bytes(t);
        if (be == 0 || bb == 0 || kCols % be != 0) {
            std::printf("FAIL %-12s admitted but has no block geometry (be %u, bb %u)\n",
                        type_name(t), be, bb);
            ++g_fails;
            continue;
        }
        std::vector<u8> w(static_cast<size_t>(kCols / be) * bb, 0);

        bool ran = false;
        for (u8 p : patterns) {
            std::memset(w.data(), p, w.size());
            y = 0.0f;
            kern::matvec_scalar(t, w.data(), x.data(), &y, 1, kCols);
            if (y != 0.0f) {
                ran = true;
                break;
            }
        }
        if (!ran) {
            std::printf("FAIL %-12s admitted by the loader but matvec_scalar() wrote zeros\n",
                        type_name(t));
            ++silent;
            ++g_fails;
        }
    }

    std::printf("     %u types admitted, %u of them wrote zeros\n", admitted, silent);
    check(admitted >= 30, "the loader admits the expected format families");
    check(silent == 0, "every admitted format reaches a scalar kernel");
    std::printf(g_fails ? "test_type_coverage: FAILED (%d)\n" : "test_type_coverage: PASSED\n",
                g_fails);
    return g_fails ? 1 : 0;
}
