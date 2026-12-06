// MOKSHA — GGUF-driven tokenizer (GPT-2 byte-level BPE + SPM greedy fallback).
#ifndef MOKSHA_TOKENIZER_TOKENIZER_H
#define MOKSHA_TOKENIZER_TOKENIZER_H

#include <string>
#include <string_view>

#include "core/arena.h"
#include "gguf/gguf_reader.h"

namespace moksha {

constexpr u32 kNoToken = 0xFFFFFFFFu;

class Tokenizer {
  public:
    enum class Kind : u8 { Gpt2Bpe = 0, SentencePiece = 1, GemmaBpe = 2 };

    bool init(const GgufFile& g, Arena& arena, char* err, u64 err_len);
    Kind kind() const { return kind_; }
    const char* kind_name() const {
        return kind_ == Kind::Gpt2Bpe ? "gpt2-bpe"
             : kind_ == Kind::GemmaBpe ? "gemma-bpe"
                                       : "spm";
    }
    u32 n_vocab() const { return n_vocab_; }
    u32 id_bos() const { return bos_; }
    u32 id_eos() const { return eos_; }
    u32 id_unk() const { return unk_; }
    bool add_bos() const { return add_bos_; }

    std::string_view piece(u32 id) const {
        return id < n_vocab_ ? tokens_[id].view() : std::string_view();
    }
    u32 find_piece(std::string_view s) const;

    // Returns token count written; output must have room for text.size() + 8.
    u32 encode(std::string_view text, u32* out, u32 out_cap) const;
    // Writes raw bytes for one token, returns byte count.
    u64 decode_token(u32 id, char* out, u64 out_cap) const;
    std::string decode(const u32* ids, u32 n) const;

    bool is_eog(u32 id) const;
    bool has_merges() const { return n_merges_ > 0; }

  private:
    struct MergeEnt {
        u64 key = 0;
        i32 rank = -2;   // -2 = empty slot
        u32 merged = kNoToken;
    };

    const MergeEnt* merge_find(u32 a, u32 b) const;
    void insert_merge(u32 a, u32 b, i32 rank, u32 merged);
    u32 greedy_spm(std::string_view text, u32* out, u32 out_cap) const;

    GgufString* tokens_ = nullptr;
    const i32* types_ = nullptr;
    u32 n_vocab_ = 0;
    Kind kind_ = Kind::Gpt2Bpe;
    u32 bos_ = 0, eos_ = 0, unk_ = 0;
    bool add_bos_ = false;

    u32* tok_table_ = nullptr;  // id + 1, 0 = empty
    u64 tok_cap_ = 0;
    MergeEnt* merges_ = nullptr;
    u64 merge_cap_ = 0;
    u32 n_merges_ = 0;

    static constexpr u32 kCpMapSize = 0x2600;  // covers U+2581 and the byte map
    u32 byte_to_token_[256] = {0};
    i32 cp_to_byte_[kCpMapSize];
    u32 max_piece_len_ = 0;
    u32 eog_[8] = {0};
    u32 n_eog_ = 0;
    Arena* arena_ = nullptr;
};

}  // namespace moksha

#endif  // MOKSHA_TOKENIZER_TOKENIZER_H
