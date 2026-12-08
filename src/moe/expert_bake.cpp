// MOKSHA — load-time expert bake implementation.
#include "moe/expert_bake.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels/kernels.h"
#include "pal/pal.h"

namespace moksha {
namespace {

constexpr u64 kAlign = 64;

// One task per (layer, expert, part). Each task converts whole rows: dequantize
// the source row to f32 scratch, then quantize that row into the destination
// format, so the bake never materializes a whole expert in f32.
struct BakeJob {
    const ExpertIndex* idx = nullptr;
    u8* base = nullptr;
    TensorType dst = TensorType::Q4_0;
    const u64* layer_off = nullptr;
    const u64* layer_stride = nullptr;
    const u64* part_off = nullptr;
    const u32* rows = nullptr;  // n_layer * kExpertParts
    const u32* cols = nullptr;  // n_layer * kExpertParts
    f32* scratch = nullptr;     // n_workers * scratch_stride
    u32 scratch_stride = 0;
    u32 n_expert = 0;
    std::atomic<u64> elements{0};
};

void bake_task(void* raw, u32 index, u32 worker) {
    BakeJob* j = static_cast<BakeJob*>(raw);
    const u32 p = index % kExpertParts;
    const u32 e = (index / kExpertParts) % j->n_expert;
    const u32 l = index / (kExpertParts * j->n_expert);
    const u32 pk = l * kExpertParts + p;
    const u32 rows = j->rows[pk];
    const u32 cols = j->cols[pk];
    if (rows == 0 || cols == 0) return;
    const GgufTensor* t = j->idx->tensor(l, p);
    const u8* src = j->idx->extent(l, e, p).map_ptr;
    u8* dst = j->base + j->layer_off[l] + static_cast<u64>(e) * j->layer_stride[l] + j->part_off[pk];
    const u64 srb = type_row_bytes(t->type, cols);
    const u64 drb = type_row_bytes(j->dst, cols);
    f32* tmp = j->scratch + static_cast<u64>(worker) * j->scratch_stride;
    if (j->dst == TensorType::Q8_0) {
        for (u32 r = 0; r < rows; ++r) {
            kern::dequant_row(t->type, src + static_cast<u64>(r) * srb, tmp, cols);
            kern::quantize_q8_0_row(tmp, reinterpret_cast<block_q8_0*>(dst + static_cast<u64>(r) * drb),
                                    cols);
        }
    } else {
        for (u32 r = 0; r < rows; ++r) {
            kern::dequant_row(t->type, src + static_cast<u64>(r) * srb, tmp, cols);
            kern::quantize_q4_0_row(tmp, reinterpret_cast<block_q4_0*>(dst + static_cast<u64>(r) * drb),
                                    cols / QK);
        }
    }
    j->elements.fetch_add(static_cast<u64>(rows) * cols, std::memory_order_relaxed);
}

}  // namespace

bool ExpertBake::init(const ExpertIndex& idx, u32 dst_bits, ThreadPool* pool, char* err, u64 err_len) {
    reset();
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "expert-bake: %s", msg);
        reset();
        return false;
    };

    if (dst_bits != 4 && dst_bits != 8) return fail("bake width must be 4 (Q4_0) or 8 (Q8_0)");
    const TensorType dst = dst_bits == 8 ? TensorType::Q8_0 : TensorType::Q4_0;
    const u32 nl = idx.n_layer();
    const u32 nex = idx.n_expert();
    if (nl == 0 || nex == 0) return fail("model has no routed experts");
    const u64 nparts = static_cast<u64>(nl) * kExpertParts;

    // Geometry pass. Expert slabs are uniform per (layer, part), so one extent
    // per part gives the row count for every expert in the layer.
    std::vector<u32> rows(nparts, 0), cols(nparts, 0);
    std::vector<u64> part_sz(nparts, 0);
    u32 max_cols = 0;
    u64 total = 0;
    for (u32 l = 0; l < nl; ++l) {
        u64 stride = 0;
        for (u32 p = 0; p < kExpertParts; ++p) {
            const u64 k = static_cast<u64>(l) * kExpertParts + p;
            const u64 eb = idx.extent(l, 0, p).bytes;
            if (eb == 0) continue;
            const GgufTensor* t = idx.tensor(l, p);
            if (!t) return fail("missing expert tensor");
            const u32 be = type_block_elems(t->type);
            const u32 bb = type_block_bytes(t->type);
            if (be == 0 || bb == 0) return fail("expert tensor type has no block geometry");
            if (eb % bb != 0) return fail("expert slab is not a whole number of blocks");
            const u64 elems = eb / bb * be;
            const u64 c = t->ne[0];
            if (c == 0 || elems % c != 0) return fail("expert slab is not a whole number of rows");
            if (c % QK != 0) return fail("expert row is not 32-element aligned");
            const u64 r = elems / c;
            if (r > 0xFFFFFFFFull) return fail("expert slab has too many rows");
            rows[k] = static_cast<u32>(r);
            cols[k] = static_cast<u32>(c);
            part_sz[k] = r * type_row_bytes(dst, c);
            if (part_sz[k] == 0) return fail("expert part has no baked size");
            stride += part_sz[k];
            max_cols = std::max(max_cols, static_cast<u32>(c));
        }
        total += stride * nex;
    }
    if (total == 0) return fail("no expert payloads indexed");

    const u32 workers = pool ? std::max<u32>(1, pool->size()) : 1;
    const u64 scratch_bytes = static_cast<u64>(workers) * max_cols * sizeof(f32);
    const u64 tables = static_cast<u64>(nl) * 2 * sizeof(u64) + nparts * sizeof(u64);
    const u64 cap = tables + scratch_bytes + total;

    const u64 avail = pal::mem_available_bytes();
    if (avail && cap > avail - avail / 10) {
        if (err && err_len) {
            std::snprintf(err, err_len,
                          "expert-bake: %s needs %.1f GiB but only %.1f GiB is available",
                          dst_bits == 8 ? "Q8_0" : "Q4_0",
                          static_cast<double>(cap) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(avail) / (1024.0 * 1024.0 * 1024.0));
        }
        reset();
        return false;
    }

    if (!arena_.init(cap)) return fail("out of address space for the bake (try --bake 4)");
    layer_off_ = arena_.alloc_array<u64>(nl);
    layer_stride_ = arena_.alloc_array<u64>(nl);
    part_off_ = arena_.alloc_array<u64>(nparts);
    f32* scratch = static_cast<f32*>(arena_.alloc(scratch_bytes, kAlign));
    u8* payload = static_cast<u8*>(arena_.alloc(total, kAlign));
    if (!layer_off_ || !layer_stride_ || !part_off_ || !scratch || !payload)
        return fail("out of arena for the bake");

    u64 off = 0;
    for (u32 l = 0; l < nl; ++l) {
        u64 stride = 0;
        for (u32 p = 0; p < kExpertParts; ++p) {
            const u64 k = static_cast<u64>(l) * kExpertParts + p;
            part_off_[k] = stride;
            stride += part_sz[k];
        }
        layer_off_[l] = off;
        layer_stride_[l] = stride;
        off += stride * nex;
    }

    const auto t0 = std::chrono::steady_clock::now();
    BakeJob job;
    job.idx = &idx;
    job.base = payload;
    job.dst = dst;
    job.layer_off = layer_off_;
    job.layer_stride = layer_stride_;
    job.part_off = part_off_;
    job.rows = rows.data();
    job.cols = cols.data();
    job.scratch = scratch;
    job.scratch_stride = max_cols;
    job.n_expert = nex;
    const u64 n_tasks = nparts * nex;
    if (n_tasks > 0x7FFFFFFFull) return fail("too many expert parts to bake");
    if (pool && pool->size() > 1) {
        pool->run(bake_task, &job, static_cast<u32>(n_tasks));
    } else {
        for (u32 i = 0; i < static_cast<u32>(n_tasks); ++i) bake_task(&job, i, 0);
    }
    seconds_ = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();

    base_ = payload;
    type_ = dst;
    bytes_ = total;
    n_layer_ = nl;
    n_expert_ = nex;
    return true;
}

void ExpertBake::reset() {
    arena_.release();
    base_ = nullptr;
    layer_off_ = nullptr;
    layer_stride_ = nullptr;
    part_off_ = nullptr;
    bytes_ = 0;
    seconds_ = 0.0;
    n_layer_ = 0;
    n_expert_ = 0;
}

}  // namespace moksha
