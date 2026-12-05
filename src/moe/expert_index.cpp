// MOKSHA — expert extent index implementation.
#include "moe/expert_index.h"

#include <cstdio>
#include <cstring>

namespace moksha {

bool ExpertIndex::build(const GgufFile& g, const ModelConfig& cfg, Arena& arena, char* err,
                        u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "expert-index: %s", msg);
        return false;
    };

    if (cfg.n_expert == 0) return fail("model has no routed experts");
    if (cfg.n_layer == 0 || cfg.n_layer > 512) return fail("implausible layer count");
    if (cfg.n_expert > 4096) return fail("implausible expert count");

    n_layer_ = cfg.n_layer;
    n_expert_ = cfg.n_expert;
    n_embd_ = cfg.n_embd;
    // Detect packed layout from the first layer that actually has experts
    // (blk.0 may be dense for leading_dense models like deepseek2).
    packed_ = false;
    for (u32 l = 0; l < n_layer_ && !packed_; ++l) {
        char nm[128]; std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", l);
        if (g.tensor(nm)) packed_ = true;
    }

    static const char* kSuffix[kExpertParts] = {
        "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};

    tensors_ = arena.alloc_array<const GgufTensor*>(static_cast<u64>(n_layer_) * kExpertParts);
    extents_ = arena.alloc_array<ExpertExtent>(static_cast<u64>(n_layer_) * n_expert_ *
                                               kExpertParts);
    ff_layer_ = arena.alloc_array<u32>(n_layer_);
    if (!tensors_ || !extents_ || !ff_layer_) return fail("out of arena for index");
    for (u32 l = 0; l < n_layer_; ++l) ff_layer_[l] = 0;

    u64 total = 0;
    for (u32 l = 0; l < n_layer_; ++l) {
        // Dense (leading_dense) layers carry no expert tensors.
        if (l < cfg.leading_dense) { ff_layer_[l] = 0; continue; }
        for (u32 p = 0; p < kExpertParts; ++p) {
            char name[128];
            std::snprintf(name, sizeof(name), "blk.%u.%s", l, kSuffix[p]);
            const GgufTensor* t = g.tensor(name);
            if (!t) {
                if (!packed_) {
                    return fail("split expert tensors are not supported yet");
                }
                return fail("missing packed expert tensor");
            }
            if (t->n_dims != 3 || t->ne[2] != n_expert_) {
                return fail("expert tensor rank/expert-count mismatch");
            }
            if (t->expert_stride == 0) return fail("expert stride is zero");
            tensors_[static_cast<u64>(l) * kExpertParts + p] = t;

            // t->data points into the mapping; convert to an absolute file offset
            // so the Physical Store can pread the same bytes it would map.
            const u64 base =
                g.data_file_offset() + static_cast<u64>(t->data - g.file_data());
            for (u32 e = 0; e < n_expert_; ++e) {
                ExpertExtent& x =
                    extents_[(static_cast<u64>(l) * n_expert_ + e) * kExpertParts + p];
                x.file_off = base + static_cast<u64>(e) * t->expert_stride;
                x.bytes = t->expert_stride;
                x.map_ptr = t->data + static_cast<u64>(e) * t->expert_stride;
            }
            if (p == 0) ff_layer_[l] = static_cast<u32>(t->ne[1]);
            total += t->nbytes;
        }
        // Structural checks: gate/up are [n_embd x n_ff], down is [n_ff x n_embd].
        const GgufTensor* gate = tensors_[static_cast<u64>(l) * kExpertParts + 0];
        const GgufTensor* up = tensors_[static_cast<u64>(l) * kExpertParts + 1];
        const GgufTensor* down = tensors_[static_cast<u64>(l) * kExpertParts + 2];
        const u32 ff = ff_layer_[l];
        if (gate->ne[0] != n_embd_ || up->ne[0] != n_embd_ || up->ne[1] != ff ||
            down->ne[0] != ff || down->ne[1] != n_embd_ || gate->ne[2] != n_expert_) {
            return fail("expert matrix shape mismatch");
        }
        if (ff == 0) return fail("expert feed-forward width is zero");
        if (ff > n_ff_) n_ff_ = ff;
    }
    total_payload_bytes_ = total;
    max_expert_bytes_ = 0;
    for (u32 l = 0; l < n_layer_; ++l) {
        for (u32 e = 0; e < n_expert_; ++e) {
            const u64 b = expert_bytes(l, e);
            if (b > max_expert_bytes_) max_expert_bytes_ = b;
        }
    }
    return true;
}

u64 ExpertIndex::expert_bytes(u32 layer, u32 expert) const {
    u64 sum = 0;
    for (u32 p = 0; p < kExpertParts; ++p) sum += extent(layer, expert, p).bytes;
    return sum;
}

}  // namespace moksha
