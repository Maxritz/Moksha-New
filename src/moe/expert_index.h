// MOKSHA — expert extent index: maps (layer, expert, part) to a byte range in
// the GGUF payload. Nothing is copied; the index only records offsets.
#ifndef MOKSHA_MOE_EXPERT_INDEX_H
#define MOKSHA_MOE_EXPERT_INDEX_H

#include "core/arena.h"
#include "gguf/arch_registry.h"
#include "gguf/gguf_reader.h"

namespace moksha {

constexpr u32 kExpertParts = 3;  // 0 = gate, 1 = up, 2 = down

struct ExpertExtent {
    u64 file_off = 0;        // absolute file offset of the expert slab
    u64 bytes = 0;
    const u8* map_ptr = nullptr;
};

class ExpertIndex {
  public:
    bool build(const GgufFile& g, const ModelConfig& cfg, Arena& arena, char* err,
               u64 err_len);

    u32 n_layer() const { return n_layer_; }
    u32 n_expert() const { return n_expert_; }
    u32 n_ff() const { return n_ff_; }  // widest layer
    // Feed-forward width of one layer. Layers may legitimately differ, and the
    // GEMV must use the width of the tensor it is reading, not the model max.
    u32 n_ff_layer(u32 layer) const {
        return (ff_layer_ && layer < n_layer_) ? ff_layer_[layer] : n_ff_;
    }
    u32 n_embd() const { return n_embd_; }
    bool packed() const { return packed_; }

    const ExpertExtent& extent(u32 layer, u32 expert, u32 part) const {
        return extents_[(static_cast<u64>(layer) * n_expert_ + expert) * kExpertParts + part];
    }
    const GgufTensor* tensor(u32 layer, u32 part) const {
        return tensors_[static_cast<u64>(layer) * kExpertParts + part];
    }
    u64 expert_bytes(u32 layer, u32 expert) const;
    u64 max_expert_bytes() const { return max_expert_bytes_; }
    u64 total_payload_bytes() const { return total_payload_bytes_; }

  private:
    u32 n_layer_ = 0, n_expert_ = 0, n_ff_ = 0, n_embd_ = 0;
    bool packed_ = true;
    const GgufTensor** tensors_ = nullptr;  // n_layer * 3
    ExpertExtent* extents_ = nullptr;       // n_layer * n_expert * 3
    u32* ff_layer_ = nullptr;               // n_layer
    u64 max_expert_bytes_ = 0;
    u64 total_payload_bytes_ = 0;
};

}  // namespace moksha

#endif  // MOKSHA_MOE_EXPERT_INDEX_H
