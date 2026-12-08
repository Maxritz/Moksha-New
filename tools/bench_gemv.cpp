// MOKSHA — kernel-only GEMV throughput probe (Sherlock instrument).
//
// Isolates a quantized matvec kernel from the engine: no expert routing, no
// thread pool, no memory-mapped model. What it measures is bytes streamed per
// second for one thread walking `rows` weight rows of `cols` elements, which is
// the number the engine's MoE trace reports per expert average.
//
// --spread N cycles over N independent matrices, so the working set can be made
// larger than this machine's 32 MB L3. Without it every shape is cache-resident
// and the probe measures compute, not streaming — the engine's per-expert bytes/s
// is a DRAM number and must be compared against a DRAM number.
//
// Usage: bench_gemv [--type q2_K|q4_K|q8_0|q4_0|all] [--reps N] [--spread N]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/types.h"
#include "kernels/kernels.h"

using moksha::f32;
using moksha::TensorType;
using moksha::type_block_bytes;
using moksha::type_block_elems;
using moksha::type_row_bytes;

namespace {

struct Case {
    const char* name;
    moksha::u32 rows;
    moksha::u32 cols;
};

using GemvFn = void (*)(const void*, const f32*, f32*, moksha::u32, moksha::u32);

// Per-type byte offset of the fp16 d (and dmin) field inside a block. These are
// the repo's own struct layouts: Q2_K trails its scales/qs with d/dmin.
struct BlockOffsets {
    moksha::u32 d;
    int dmin;  // -1 when the type has no min term
};

bool block_offsets(TensorType t, BlockOffsets* out) {
    switch (t) {
        case TensorType::Q8_0: *out = {0, -1}; return true;
        case TensorType::Q4_0: *out = {0, -1}; return true;
        case TensorType::Q4_K: *out = {0, 2}; return true;
        case TensorType::Q2_K: *out = {80, 82}; return true;
        default: return false;
    }
}

// Fill a quantized buffer that is structurally valid: every block gets d = 1.0
// (and dmin = 1.0 where present) as IEEE halves, so the kernel never sees a
// garbage exponent. Random halves are not merely inaccurate here — they produce
// Inf/NaN, and x86 then pays the denormal/NaN assist on every FMA, which masks
// the real throughput.
void fill_quant(std::vector<unsigned char>& buf, TensorType t, moksha::u32 rows,
                moksha::u32 cols, BlockOffsets off) {
    const moksha::u32 be = type_block_elems(t);
    const moksha::u32 bb = type_block_bytes(t);
    const moksha::u64 nblocks = (moksha::u64(rows) * cols) / be;
    moksha::u32 s = 0x12345678u;
    for (auto& b : buf) {
        s = s * 1664525u + 1013904223u;
        b = static_cast<unsigned char>(s >> 16);
    }
    for (moksha::u64 i = 0; i < nblocks; ++i) {
        unsigned char* p = buf.data() + i * bb;
        p[off.d] = 0x00;  // d = 1.0
        p[off.d + 1] = 0x3C;
        if (off.dmin >= 0) {
            p[off.dmin] = 0x00;  // dmin = 1.0
            p[off.dmin + 1] = 0x3C;
        }
        // Keep Q2_K's 4-bit scale/min pairs modest (1/1) so no accumulation can
        // approach Inf over long runs.
        if (t == TensorType::Q2_K) {
            for (moksha::u32 b = 0; b < 16; ++b) p[b] = 0x11;
        }
    }
}

volatile f32 g_sink = 0;

void run_case(const Case& c, TensorType t, GemvFn fn, const char* tname, moksha::u32 reps,
              moksha::u32 spread, bool shuffle) {
    BlockOffsets off{};
    if (!block_offsets(t, &off)) {
        std::printf("%-9s type has no fill layout\n", tname);
        return;
    }
    const moksha::u64 row_bytes = type_row_bytes(t, c.cols);
    const moksha::u64 mat_bytes = row_bytes * c.rows;
    std::vector<std::vector<unsigned char>> w(spread);
    for (auto& m : w) {
        m.resize(static_cast<size_t>(mat_bytes));
        fill_quant(m, t, c.rows, c.cols, off);
    }
    std::vector<f32> x(c.cols), y(c.rows);
    for (moksha::u32 i = 0; i < c.cols; ++i) x[i] = 0.01f * static_cast<f32>(i % 97) - 0.5f;

    // ----shuffle visits the same matrices in scrambled order, which is what the
    // engine does: 8 routed experts per layer live wherever the quantizer put
    // them in an 11 GB file, so consecutive calls jump address space instead of
    // walking forward. A drop here is a TLB/prefetch cost, not a kernel cost.
    std::vector<moksha::u32> order(spread);
    for (moksha::u32 i = 0; i < spread; ++i) order[i] = i;
    if (shuffle) {
        moksha::u32 s = 0x9E3779B9u;
        for (moksha::u32 i = spread; i > 1; --i) {
            s = s * 1664525u + 1013904223u;
            const moksha::u32 j = (s >> 8) % i;
            const moksha::u32 t = order[i - 1];
            order[i - 1] = order[j];
            order[j] = t;
        }
    }

    fn(w[0].data(), x.data(), y.data(), c.rows, c.cols);  // warm page tables / L2
    f32 chk = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (moksha::u32 r = 0; r < reps; ++r) {
        fn(w[order[r % spread]].data(), x.data(), y.data(), c.rows, c.cols);
        chk += y[r % c.rows];
    }
    const auto t1 = std::chrono::steady_clock::now();
    g_sink = chk;
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double gb = (double(mat_bytes) * reps) / 1e9;
    const double gdot = (double(c.rows) * c.cols * reps) / 1e9;
    std::printf("%-5s %5ux%-5u ws %6.1f MB %s %8.2f us/call %7.1f GB/s %7.1f Gdot/s  (chk %.4g)\n",
                tname, c.rows, c.cols, double(mat_bytes * spread) / 1e6, shuffle ? "shuf" : "seq ",
                sec * 1e6 / reps, gb / sec, gdot / sec, double(chk));
}

}  // namespace

int main(int argc, char** argv) {
    std::string type = "sweep_q2";
    moksha::u32 reps = 40;
    moksha::u32 spread = 1;
    bool shuffle = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--type" && i + 1 < argc) type = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = static_cast<moksha::u32>(std::atoi(argv[++i]));
        else if (a == "--spread" && i + 1 < argc) spread = static_cast<moksha::u32>(std::atoi(argv[++i]));
        else if (a == "--shuffle") shuffle = true;
        else {
            std::printf("usage: bench_gemv [--type q2_K|q4_K|q8_0|q4_0|all] [--reps N] [--spread N]\n");
            return 2;
        }
    }
    if (spread < 1) spread = 1;

    const Case cases[] = {
        {"gate_up", 768, 768},   // Qwen3-30B-A3B expert gate/up: 768x768 Q2_K
        {"down", 2048, 768},     // ... expert down_proj: 2048x768 Q2_K
        {"large", 2048, 2048},   // steady-state streaming, long rows
    };

    struct Type {
        const char* name;
        TensorType t;
        GemvFn fn;
    };
    const Type types[] = {
        {"q2_K", TensorType::Q2_K, &moksha::kern::box::gemv_q2_K},
        {"q4_K", TensorType::Q4_K, &moksha::kern::box::gemv_q4_K},
        {"q8_0", TensorType::Q8_0, &moksha::kern::box::gemv_q8_0},
        {"q4_0", TensorType::Q4_0, &moksha::kern::box::gemv_q4_0},
    };

    std::printf("kernel-only GEMV, 1 thread, %u reps/case, spread %u\n", reps, spread);
    for (const auto& ty : types) {
        if (type != "all" && type != ty.name) continue;
        for (const auto& c : cases) run_case(c, ty.t, ty.fn, ty.name, reps, spread, shuffle);
    }
    return 0;
}
