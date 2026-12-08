// MOKSHA — KV cache implementation (FP32 ring + Q4_0 compressed ring).
#include "kv/kv_cache.h"

#include <cstdio>
#include <cstring>

#include "kernels/kernels.h"

namespace moksha {

bool KvCache::init(Arena& arena, u32 n_slots, u32 n_ctx, const u32* n_head_kv,
                   const u32* head_dim, const u32* window, bool compressed, char* err,
                   u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "kv-cache: %s", msg);
        return false;
    };
    if (!n_slots || !n_ctx || !n_head_kv || !head_dim) return fail("invalid dimensions");
    n_slots_ = n_slots;
    n_ctx_ = n_ctx;
    compressed_ = compressed;

    nkv_ = arena.alloc_array<u32>(n_slots);
    hd_ = arena.alloc_array<u32>(n_slots);
    kvdim_ = arena.alloc_array<u32>(n_slots);
    blocks_ = arena.alloc_array<u32>(n_slots);
    off_ = arena.alloc_array<u64>(n_slots);
    offb_ = arena.alloc_array<u64>(n_slots);
    npos_ = arena.alloc_array<u32>(n_slots);
    if (!nkv_ || !hd_ || !kvdim_ || !blocks_ || !off_ || !offb_ || !npos_)
        return fail("out of arena for geometry");

    u64 off = 0, offb = 0;
    for (u32 s = 0; s < n_slots; ++s) {
        const u32 nkv = n_head_kv[s];
        const u32 hd = head_dim[s];
        if (!nkv || !hd) return fail("invalid per-slot dimensions");
        if (compressed && (hd % QK) != 0)
            return fail("compressed KV requires head_dim to be a multiple of 32");
        nkv_[s] = nkv;
        hd_[s] = hd;
        kvdim_[s] = nkv * hd;
        blocks_[s] = hd / QK;
        // A windowed slot only ever receives reads inside its window, so it is
        // sized for the window and addressed modulo it. The rest keep the full
        // context.
        const u32 npos = window && window[s] && window[s] < n_ctx ? window[s] : n_ctx;
        npos_[s] = npos;
        off_[s] = off;
        offb_[s] = offb;
        off += static_cast<u64>(kvdim_[s]) * npos;
        offb += static_cast<u64>(nkv) * blocks_[s] * npos;
    }
    bytes_ = compressed ? offb * sizeof(block_q4_0) : off * sizeof(f32);

    if (!compressed) {
        k_ = static_cast<f32*>(arena.alloc(bytes_, 64));
        v_ = static_cast<f32*>(arena.alloc(bytes_, 64));
        if (!k_ || !v_) return fail("out of arena");
        std::memset(k_, 0, bytes_);
        std::memset(v_, 0, bytes_);
    } else {
        kq_ = static_cast<u8*>(arena.alloc(bytes_, 64));
        vq_ = static_cast<u8*>(arena.alloc(bytes_, 64));
        if (!kq_ || !vq_) return fail("out of arena");
        std::memset(kq_, 0, bytes_);
        std::memset(vq_, 0, bytes_);
    }
    return true;
}

void KvCache::reset() {
    if (k_) std::memset(k_, 0, bytes_);
    if (v_) std::memset(v_, 0, bytes_);
    if (kq_) std::memset(kq_, 0, bytes_);
    if (vq_) std::memset(vq_, 0, bytes_);
}

const u8* KvCache::block_k(u32 slot, u32 pos, u32 head) const {
    const u64 base =
        offb_[slot] + (static_cast<u64>(slot_pos(slot, pos)) * nkv_[slot] + head) * blocks_[slot];
    return kq_ + base * sizeof(block_q4_0);
}
const u8* KvCache::block_v(u32 slot, u32 pos, u32 head) const {
    const u64 base =
        offb_[slot] + (static_cast<u64>(slot_pos(slot, pos)) * nkv_[slot] + head) * blocks_[slot];
    return vq_ + base * sizeof(block_q4_0);
}

void KvCache::store(u32 slot, u32 pos, const f32* krow, const f32* vrow) {
    if (!compressed_) {
        std::memcpy(k(slot, pos), krow, static_cast<u64>(kvdim_[slot]) * sizeof(f32));
        std::memcpy(v(slot, pos), vrow, static_cast<u64>(kvdim_[slot]) * sizeof(f32));
        return;
    }
    for (u32 h = 0; h < nkv_[slot]; ++h) {
        const f32* kh = krow + static_cast<u64>(h) * hd_[slot];
        const f32* vh = vrow + static_cast<u64>(h) * hd_[slot];
        block_q4_0* kb = reinterpret_cast<block_q4_0*>(const_cast<u8*>(block_k(slot, pos, h)));
        block_q4_0* vb = reinterpret_cast<block_q4_0*>(const_cast<u8*>(block_v(slot, pos, h)));
        kern::quantize_q4_0_row(kh, kb, blocks_[slot]);
        kern::quantize_q4_0_row(vh, vb, blocks_[slot]);
    }
}

void KvCache::load_k(u32 slot, u32 pos, u32 head, f32* out) const {
    if (!compressed_) {
        const f32* src = k(slot, pos) + static_cast<u64>(head) * hd_[slot];
        std::memcpy(out, src, static_cast<u64>(hd_[slot]) * sizeof(f32));
        return;
    }
    kern::dequant_row(TensorType::Q4_0, block_k(slot, pos, head), out, hd_[slot]);
}

void KvCache::load_v(u32 slot, u32 pos, u32 head, f32* out) const {
    if (!compressed_) {
        const f32* src = v(slot, pos) + static_cast<u64>(head) * hd_[slot];
        std::memcpy(out, src, static_cast<u64>(hd_[slot]) * sizeof(f32));
        return;
    }
    kern::dequant_row(TensorType::Q4_0, block_v(slot, pos, head), out, hd_[slot]);
}

}  // namespace moksha