// MOKSHA — KV cache implementation (FP32 ring + Q4_0 compressed ring).
#include "kv/kv_cache.h"

#include <cstdio>
#include <cstring>

#include "kernels/kernels.h"

namespace moksha {

bool KvCache::init(Arena& arena, u32 n_layer, u32 n_ctx, u32 n_head_kv, u32 head_dim,
                   bool compressed, char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "kv-cache: %s", msg);
        return false;
    };
    if (!n_layer || !n_ctx || !n_head_kv || !head_dim) return fail("invalid dimensions");
    if (compressed && (head_dim % QK) != 0)
        return fail("compressed KV requires head_dim to be a multiple of 32");
    n_layer_ = n_layer;
    n_ctx_ = n_ctx;
    n_head_kv_ = n_head_kv;
    head_dim_ = head_dim;
    stride_ = n_head_kv * head_dim;
    compressed_ = compressed;

    if (!compressed) {
        bytes_ = static_cast<u64>(n_layer_) * n_ctx_ * stride_ * sizeof(f32);
        k_ = static_cast<f32*>(arena.alloc(bytes_, 64));
        v_ = static_cast<f32*>(arena.alloc(bytes_, 64));
        if (!k_ || !v_) return fail("out of arena");
        std::memset(k_, 0, bytes_);
        std::memset(v_, 0, bytes_);
    } else {
        blocks_ = head_dim / QK;
        // One ring holds n_layer*n_ctx*n_head_kv blocks of block_q4_0 (18 B).
        const u64 n_blocks = static_cast<u64>(n_layer_) * n_ctx_ * n_head_kv_ * blocks_;
        bytes_ = n_blocks * sizeof(block_q4_0);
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

const u8* KvCache::block_k(u32 layer, u32 pos, u32 head) const {
    // block index = ((layer*n_ctx + pos)*n_head_kv + head)*blocks
    const u64 base = (static_cast<u64>(layer) * n_ctx_ + pos) * n_head_kv_ + head;
    return kq_ + base * blocks_ * sizeof(block_q4_0);
}
const u8* KvCache::block_v(u32 layer, u32 pos, u32 head) const {
    const u64 base = (static_cast<u64>(layer) * n_ctx_ + pos) * n_head_kv_ + head;
    return vq_ + base * blocks_ * sizeof(block_q4_0);
}

void KvCache::store(u32 layer, u32 pos, const f32* krow, const f32* vrow) {
    if (!compressed_) {
        std::memcpy(k(layer, pos), krow, static_cast<u64>(stride_) * sizeof(f32));
        std::memcpy(v(layer, pos), vrow, static_cast<u64>(stride_) * sizeof(f32));
        return;
    }
    for (u32 h = 0; h < n_head_kv_; ++h) {
        const f32* kh = krow + static_cast<u64>(h) * head_dim_;
        const f32* vh = vrow + static_cast<u64>(h) * head_dim_;
        const u64 base = (static_cast<u64>(layer) * n_ctx_ + pos) * n_head_kv_ + h;
        block_q4_0* kb = reinterpret_cast<block_q4_0*>(kq_ + base * blocks_ * sizeof(block_q4_0));
        block_q4_0* vb = reinterpret_cast<block_q4_0*>(vq_ + base * blocks_ * sizeof(block_q4_0));
        kern::quantize_q4_0_row(kh, kb, blocks_);
        kern::quantize_q4_0_row(vh, vb, blocks_);
    }
}

void KvCache::load_k(u32 layer, u32 pos, u32 head, f32* out) const {
    if (!compressed_) {
        const f32* src = k(layer, pos) + static_cast<u64>(head) * head_dim_;
        std::memcpy(out, src, static_cast<u64>(head_dim_) * sizeof(f32));
        return;
    }
    kern::dequant_row(TensorType::Q4_0, block_k(layer, pos, head), out, head_dim_);
}

void KvCache::load_v(u32 layer, u32 pos, u32 head, f32* out) const {
    if (!compressed_) {
        const f32* src = v(layer, pos) + static_cast<u64>(head) * head_dim_;
        std::memcpy(out, src, static_cast<u64>(head_dim_) * sizeof(f32));
        return;
    }
    kern::dequant_row(TensorType::Q4_0, block_v(layer, pos, head), out, head_dim_);
}

}  // namespace moksha