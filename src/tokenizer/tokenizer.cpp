// MOKSHA — tokenizer implementation.
#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace moksha {
namespace {

u64 fnv1a(std::string_view s) {
    u64 h = 1469598103934665603ull;
    for (char c : s) {
        h ^= static_cast<u8>(c);
        h *= 1099511628211ull;
    }
    return h;
}

u64 mix_key(u32 a, u32 b) {
    u64 k = (static_cast<u64>(a) << 32) | b;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return k;
}

u64 pow2_at_least(u64 n) {
    u64 c = 1;
    while (c < n) c <<= 1;
    return c;
}

u32 utf8_encode(u32 cp, char* out) {
    if (cp < 0x80) {
        out[0] = static_cast<char>(cp);
        return 1;
    }
    if (cp < 0x800) {
        out[0] = static_cast<char>(0xC0 | (cp >> 6));
        out[1] = static_cast<char>(0x80 | (cp & 0x3F));
        return 2;
    }
    out[0] = static_cast<char>(0xE0 | (cp >> 12));
    out[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[2] = static_cast<char>(0x80 | (cp & 0x3F));
    return 3;
}

u32 utf8_decode(const u8* p, u64 n, u32* cp) {
    if (n == 0) return 0;
    if (p[0] < 0x80) {
        *cp = p[0];
        return 1;
    }
    if ((p[0] & 0xE0) == 0xC0 && n >= 2) {
        *cp = ((p[0] & 0x1Fu) << 6) | (p[1] & 0x3Fu);
        return 2;
    }
    if ((p[0] & 0xF0) == 0xE0 && n >= 3) {
        *cp = ((p[0] & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
        return 3;
    }
    if ((p[0] & 0xF8) == 0xF0 && n >= 4) {
        *cp = ((p[0] & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) |
              (p[3] & 0x3Fu);
        return 4;
    }
    *cp = p[0];
    return 1;
}

// GPT-2 bytes_to_unicode: each byte b maps to codepoint cs[b].
void build_byte_codepoints(u32 cs[256]) {
    bool in_bs[256] = {false};
    for (int b = 33; b <= 126; ++b) in_bs[b] = true;
    for (int b = 161; b <= 172; ++b) in_bs[b] = true;
    for (int b = 174; b <= 255; ++b) in_bs[b] = true;
    u32 next = 0;
    for (u32 b = 0; b < 256; ++b) cs[b] = in_bs[b] ? b : (256u + next++);
}

}  // namespace

u32 Tokenizer::find_piece(std::string_view s) const {
    if (!tok_table_ || tok_cap_ == 0) return kNoToken;
    u64 i = fnv1a(s) & (tok_cap_ - 1);
    for (u64 probe = 0; probe < tok_cap_; ++probe) {
        const u32 v = tok_table_[i];
        if (v == 0) return kNoToken;
        if (tokens_[v - 1].view() == s) return v - 1;
        i = (i + 1) & (tok_cap_ - 1);
    }
    return kNoToken;
}

const Tokenizer::MergeEnt* Tokenizer::merge_find(u32 a, u32 b) const {
    if (!merges_ || merge_cap_ == 0) return nullptr;
    const u64 key = mix_key(a, b);
    u64 i = key & (merge_cap_ - 1);
    for (u64 probe = 0; probe < merge_cap_; ++probe) {
        const MergeEnt& e = merges_[i];
        if (e.rank == -2) return nullptr;
        if (e.key == key) return &e;
        i = (i + 1) & (merge_cap_ - 1);
    }
    return nullptr;
}

void Tokenizer::insert_merge(u32 a, u32 b, i32 rank, u32 merged) {
    if (!merges_ || merge_cap_ == 0) return;
    const u64 key = mix_key(a, b);
    u64 i = key & (merge_cap_ - 1);
    for (u64 probe = 0; probe < merge_cap_; ++probe) {
        MergeEnt& e = merges_[i];
        if (e.rank == -2) {
            e.key = key;
            e.rank = rank;
            e.merged = merged;
            return;
        }
        if (e.key == key) return;
        i = (i + 1) & (merge_cap_ - 1);
    }
}

bool Tokenizer::init(const GgufFile& g, Arena& arena, char* err, u64 err_len) {
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "tokenizer: %s", msg);
        return false;
    };
    arena_ = &arena;

    GgufString model{};
    if (g.get_str("tokenizer.ggml.model", &model)) {
        const std::string_view m = model.view();
        kind_ = (m == "gpt2" || m == "qwen2" || m == "qwen3") ? Kind::Gpt2Bpe
             : (m == "gemma4" || m == "gemma3")               ? Kind::GemmaBpe
                                                              : Kind::SentencePiece;
    }

    const GgufString* toks = nullptr;
    u64 n_toks = 0;
    if (!g.token_array(&toks, &n_toks) || n_toks == 0) return fail("missing token list");
    if (n_toks > (1u << 28)) return fail("token list too large");
    n_vocab_ = static_cast<u32>(n_toks);
    tokens_ = arena.alloc_array<GgufString>(n_vocab_);
    if (!tokens_) return fail("out of arena for tokens");
    for (u32 i = 0; i < n_vocab_; ++i) {
        tokens_[i] = toks[i];
        if (static_cast<u32>(tokens_[i].len) > max_piece_len_) {
            max_piece_len_ = static_cast<u32>(tokens_[i].len);
        }
    }

    // Token string -> id hash.
    tok_cap_ = pow2_at_least(static_cast<u64>(n_vocab_) * 2 + 1);
    tok_table_ = arena.alloc_array<u32>(tok_cap_);
    if (!tok_table_) return fail("out of arena for token hash");
    std::memset(tok_table_, 0, tok_cap_ * sizeof(u32));
    for (u32 i = 0; i < n_vocab_; ++i) {
        const std::string_view s = tokens_[i].view();
        u64 h = fnv1a(s) & (tok_cap_ - 1);
        for (u64 probe = 0; probe < tok_cap_; ++probe) {
            if (tok_table_[h] == 0) {
                tok_table_[h] = i + 1;
                break;
            }
            if (tokens_[tok_table_[h] - 1].view() == s) break;
            h = (h + 1) & (tok_cap_ - 1);
        }
    }

    // Merges (GPT-2 / Qwen style): "left right" strings.
    const GgufKv* mv = g.kv("tokenizer.ggml.merges");
    u64 n_merge_strs = 0;
    if (mv && mv->value.type == GGUF_ARRAY && mv->value.arr_type == GGUF_STRING) {
        n_merge_strs = mv->value.arr_count;
    }
    if (n_merge_strs) {
        merge_cap_ = pow2_at_least(n_merge_strs * 2 + 1);
        merges_ = arena.alloc_array<MergeEnt>(merge_cap_);
        if (!merges_) return fail("out of arena for merges");
        for (u64 i = 0; i < merge_cap_; ++i) merges_[i] = MergeEnt{};
        for (u64 i = 0; i < n_merge_strs; ++i) {
            const std::string_view s = mv->value.arr_strs[i].view();
            // Split at the first space; pieces may contain leading spaces themselves.
            const std::size_t sp = s.find(' ');
            if (sp == std::string_view::npos || sp + 1 >= s.size()) continue;
            const u32 a = find_piece(s.substr(0, sp));
            const u32 b = find_piece(s.substr(sp + 1));
            if (a == kNoToken || b == kNoToken) continue;
            // The merged token is the concatenation of the two pieces.
            char buf[512];
            const u64 la = tokens_[a].len, lb = tokens_[b].len;
            if (la + lb >= sizeof(buf)) continue;
            std::memcpy(buf, tokens_[a].data, la);
            std::memcpy(buf + la, tokens_[b].data, lb);
            const u32 merged = find_piece(std::string_view(buf, la + lb));
            if (merged == kNoToken) continue;
            insert_merge(a, b, static_cast<i32>(i), merged);
            ++n_merges_;
        }
    }

    // Byte-level fallback map + codepoint -> byte reverse map.
    u32 cs[256];
    build_byte_codepoints(cs);
    for (i32& v : cp_to_byte_) v = -1;
    for (u32 b = 0; b < 256; ++b) {
        cp_to_byte_[cs[b] < kCpMapSize ? cs[b] : 0] = static_cast<i32>(b);
        char utf8[4];
        const u32 n = utf8_encode(cs[b], utf8);
        const u32 id = find_piece(std::string_view(utf8, n));
        byte_to_token_[b] = id;
    }
    cp_to_byte_[0x2581] = ' ';  // SentencePiece '▁'
    if (kind_ == Kind::GemmaBpe) {
        // Gemma BPE writes a word-initial space as U+2581, not GPT-2's 'Ġ'.
        const u32 sp = find_piece("\xE2\x96\x81");
        if (sp != kNoToken) byte_to_token_[0x20] = sp;
    }

    // Special ids.
    bos_ = unk_ = eos_ = kNoToken;
    g.get_u32("tokenizer.ggml.bos_token_id", &bos_);
    g.get_u32("tokenizer.ggml.eos_token_id", &eos_);
    g.get_u32("tokenizer.ggml.unknown_token_id", &unk_);
    if (unk_ == kNoToken) {
        const u32 v = find_piece("<unk>");
        unk_ = v == kNoToken ? 0 : v;
    }
    if (eos_ == kNoToken) {
        const u32 v = find_piece("<|endoftext|>");
        eos_ = v == kNoToken ? kNoToken : v;
    }
    add_bos_ = (kind_ == Kind::SentencePiece);
    if (!g.get_bool("tokenizer.ggml.add_bos_token", &add_bos_)) {
        // Key absent: fall back to the architecture default, matching llama.cpp
        // (llama/mistral prepend BOS; qwen/gemma/gpt-oss do not). Without this
        // Llama-3 (gpt2 BPE, no add_bos_token key) loses its BOS and the greedy
        // continuation diverges from the reference.
        GgufString arch{};
        if (g.get_str("general.architecture", &arch) && arch.len) {
            const std::string a(arch.data, arch.len);
            add_bos_ = (a == "llama" || a == "mistral" || a == "mistral3");
        }
    }

    const char* kEog[] = {"<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end|>",
                          "<|end_of_text|>", "<|eom_id|>"};
    for (const char* name : kEog) {
        const u32 id = find_piece(name);
        if (id != kNoToken && n_eog_ < 8) eog_[n_eog_++] = id;
    }
    if (eos_ != kNoToken && n_eog_ < 8) eog_[n_eog_++] = eos_;
    return true;
}

u32 Tokenizer::greedy_spm(std::string_view text, u32* out, u32 out_cap) const {
    u32 n = 0;
    u64 i = 0;
    while (i < text.size()) {
        u32 best = kNoToken;
        u32 best_len = 0;
        const u32 maxl = static_cast<u32>(
            std::min<u64>(max_piece_len_ ? max_piece_len_ : 1, text.size() - i));
        for (u32 l = maxl; l >= 1; --l) {
            const u32 id = find_piece(text.substr(i, l));
            if (id != kNoToken) {
                best = id;
                best_len = l;
                break;
            }
        }
        if (best == kNoToken) {
            if (n < out_cap) out[n++] = unk_;
            ++i;
        } else {
            if (n < out_cap) out[n++] = best;
            i += best_len;
        }
        if (n >= out_cap) break;
    }
    return n;
}

u32 Tokenizer::encode(std::string_view text, u32* out, u32 out_cap) const {
    if (!out || out_cap == 0) return 0;
    u32 n = 0;
    if (add_bos_ && bos_ != kNoToken) {
        if (n < out_cap) out[n++] = bos_;
    }
    if (text.empty()) return n;

    if (kind_ == Kind::SentencePiece && n_merges_ == 0) {
        std::string norm;
        norm.reserve(text.size() + 8);
        for (char c : text) {
            if (c == ' ') {
                norm += "\xE2\x96\x81";  // U+2581
            } else {
                norm.push_back(c);
            }
        }
        return n + greedy_spm(norm, out + n, out_cap - n);
    }

    std::vector<u32> ids;
    ids.reserve(text.size());
    for (char c : text) {
        const u32 id = byte_to_token_[static_cast<u8>(c)];
        ids.push_back(id == kNoToken ? unk_ : id);
    }

    while (ids.size() > 1 && n_merges_ > 0) {
        i32 best_rank = 0x7FFFFFFF;
        std::size_t best_pos = 0;
        bool found = false;
        for (std::size_t k = 0; k + 1 < ids.size(); ++k) {
            const MergeEnt* e = merge_find(ids[k], ids[k + 1]);
            if (e && e->rank < best_rank) {
                best_rank = e->rank;
                best_pos = k;
                found = true;
            }
        }
        if (!found) break;
        const MergeEnt* e = merge_find(ids[best_pos], ids[best_pos + 1]);
        if (!e || e->merged == kNoToken) break;
        const u32 a = ids[best_pos], b = ids[best_pos + 1], m = e->merged;
        std::vector<u32> next;
        next.reserve(ids.size());
        for (std::size_t k = 0; k < ids.size();) {
            if (k + 1 < ids.size() && ids[k] == a && ids[k + 1] == b) {
                next.push_back(m);
                k += 2;
            } else {
                next.push_back(ids[k]);
                ++k;
            }
        }
        ids.swap(next);
    }

    const u32 emit = static_cast<u32>(std::min<std::size_t>(ids.size(), out_cap - n));
    for (u32 i = 0; i < emit; ++i) out[n + i] = ids[i];
    return n + emit;
}

u64 Tokenizer::decode_token(u32 id, char* out, u64 out_cap) const {
    if (!out || out_cap == 0) return 0;
    const std::string_view p = piece(id);
    if (p.empty()) return 0;
    u64 w = 0;
    u64 i = 0;
    while (i < p.size() && w < out_cap) {
        u32 cp = 0;
        const u32 adv = utf8_decode(reinterpret_cast<const u8*>(p.data() + i), p.size() - i, &cp);
        if (adv == 0) break;
        if (cp < kCpMapSize && cp_to_byte_[cp] >= 0) {
            out[w++] = static_cast<char>(cp_to_byte_[cp]);
        } else {
            for (u32 k = 0; k < adv && w < out_cap; ++k) out[w++] = p[i + k];
        }
        i += adv;
    }
    return w;
}

std::string Tokenizer::decode(const u32* ids, u32 n) const {
    std::string s;
    s.reserve(static_cast<std::size_t>(n) * 4);
    char buf[64];
    for (u32 i = 0; i < n; ++i) {
        const u64 len = decode_token(ids[i], buf, sizeof(buf));
        s.append(buf, static_cast<std::size_t>(len));
    }
    return s;
}

bool Tokenizer::is_eog(u32 id) const {
    for (u32 i = 0; i < n_eog_; ++i) {
        if (eog_[i] == id) return true;
    }
    return false;
}

}  // namespace moksha
