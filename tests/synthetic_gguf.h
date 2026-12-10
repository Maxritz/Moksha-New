// MOKSHA — deterministic miniature MoE GGUF generator for instant CI runs.
//
// Produces a fully valid GGUF v3 file with a llama-style MoE tensor layout so
// the parser, tokenizer, kernels and the Gate B determinism test can run with
// no downloads and no multi-gigabyte weights.
#ifndef MOKSHA_TESTS_SYNTHETIC_GGUF_H
#define MOKSHA_TESTS_SYNTHETIC_GGUF_H

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/types.h"
#include "kernels/kernels.h"

namespace synth {

using moksha::TensorType;
using moksha::f32;
using moksha::u16;
using moksha::u32;
using moksha::u64;
using moksha::u8;

struct Spec {
    u32 n_layer = 2;
    u32 n_embd = 32;
    u32 n_head = 4;
    u32 n_head_kv = 2;
    u32 n_ff = 64;
    u32 n_expert = 4;
    u32 top_k = 2;
    u32 ctx = 128;
    TensorType expert_type = TensorType::Q8_0;
    // Down projection may use its own type (a Q4_K_M file is Q4_K gate/up with a
    // Q6_K down). Unknown = same as expert_type.
    TensorType down_type = TensorType::Unknown;
    // Per-expert FFN bias (gpt-oss style): one vector per expert on the gate.
    bool expert_bias = false;
    // Gated DeltaNet geometry, used when arch is a qwen35 family name. Every
    // layer is emitted as a recurrent block (full_attention_interval sits past
    // the last block), which needs the SSM tensors but no attention head layout.
    u32 ssm_d_state = 16;
    u32 ssm_n_group = 4;
    u32 ssm_d_conv = 4;
    u32 ssm_dt_rank = 4;
    const char* arch = "qwen3moe";
};

namespace detail {

inline void put_u32(std::vector<u8>& v, u32 x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<u8>(x >> (8 * i)));
}
inline void put_u64(std::vector<u8>& v, u64 x) {
    for (int i = 0; i < 8; ++i) v.push_back(static_cast<u8>(x >> (8 * i)));
}
inline void put_f32(std::vector<u8>& v, f32 f) {
    u32 bits;
    std::memcpy(&bits, &f, 4);
    put_u32(v, bits);
}
inline void put_str(std::vector<u8>& v, const std::string& s) {
    put_u64(v, s.size());
    v.insert(v.end(), s.begin(), s.end());
}

inline std::string utf8(u32 cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// GPT-2 bytes_to_unicode codepoints.
inline void byte_codepoints(u32 cs[256]) {
    bool in_bs[256] = {false};
    for (int b = 33; b <= 126; ++b) in_bs[b] = true;
    for (int b = 161; b <= 172; ++b) in_bs[b] = true;
    for (int b = 174; b <= 255; ++b) in_bs[b] = true;
    u32 next = 0;
    for (u32 b = 0; b < 256; ++b) cs[b] = in_bs[b] ? b : (256u + next++);
}

struct Rng {
    u64 s = 0x243F6A8885A308D3ull;
    u64 next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    f32 sym(f32 scale) {
        const f32 u = static_cast<f32>((next() >> 40) & 0xFFFFFFu) / 16777215.0f;
        return (u * 2.0f - 1.0f) * scale;
    }
};

struct TensorDef {
    std::string name;
    std::vector<u64> dims;
    TensorType type = TensorType::F32;
    std::vector<u8> data;
};

inline std::vector<u8> to_f32_bytes(const std::vector<f32>& src) {
    std::vector<u8> out(src.size() * sizeof(f32));
    std::memcpy(out.data(), src.data(), out.size());
    return out;
}

inline std::vector<u8> quantize_rows(const std::vector<f32>& src, u32 rows, u32 cols,
                                     TensorType t) {
    std::vector<u8> out;
    if (t == TensorType::F32) return to_f32_bytes(src);
    if (t == TensorType::F16) {
        out.resize(src.size() * 2);
        for (size_t i = 0; i < src.size(); ++i) {
            const u16 h = moksha::float_to_half(src[i]);
            out[i * 2 + 0] = static_cast<u8>(h & 0xFF);
            out[i * 2 + 1] = static_cast<u8>(h >> 8);
        }
        return out;
    }
    if (t == TensorType::Q8_0) {
        const u32 nb = cols / 32;
        out.resize(static_cast<size_t>(rows) * nb * sizeof(moksha::block_q8_0));
        for (u32 r = 0; r < rows; ++r) {
            auto* dst = reinterpret_cast<moksha::block_q8_0*>(out.data()) +
                        static_cast<size_t>(r) * nb;
            moksha::kern::quantize_q8_0_row(src.data() + static_cast<size_t>(r) * cols, dst,
                                           cols);
        }
        return out;
    }
    // Q4_K / Q6_K blocks are filled with deterministic code bytes behind a fixed
    // scale instead of a real quantiser. Any byte pattern is a legal block, the
    // values stay finite and small, and a test that compares two code paths over
    // the same file does not care what the weights mean.
    if (t == TensorType::Q4_K) {
        const u32 nb = cols / moksha::QK_K;
        out.resize(static_cast<size_t>(rows) * nb * sizeof(moksha::block_q4_K));
        Rng rng;
        for (u32 r = 0; r < rows; ++r) {
            auto* dst = reinterpret_cast<moksha::block_q4_K*>(out.data()) +
                        static_cast<size_t>(r) * nb;
            for (u32 b = 0; b < nb; ++b) {
                dst[b].d = moksha::float_to_half(0.01f);
                dst[b].dmin = moksha::float_to_half(0.005f);
                for (auto& s : dst[b].scales) s = static_cast<u8>(rng.next() & 0xFF);
                for (auto& q : dst[b].qs) q = static_cast<u8>(rng.next() & 0xFF);
            }
        }
        return out;
    }
    if (t == TensorType::Q6_K) {
        const u32 nb = cols / moksha::QK_K;
        out.resize(static_cast<size_t>(rows) * nb * sizeof(moksha::block_q6_K));
        Rng rng;
        for (u32 r = 0; r < rows; ++r) {
            auto* dst = reinterpret_cast<moksha::block_q6_K*>(out.data()) +
                        static_cast<size_t>(r) * nb;
            for (u32 b = 0; b < nb; ++b) {
                dst[b].d = moksha::float_to_half(0.01f);
                for (auto& q : dst[b].ql) q = static_cast<u8>(rng.next() & 0xFF);
                for (auto& q : dst[b].qh) q = static_cast<u8>(rng.next() & 0xFF);
                for (auto& s : dst[b].scales)
                    s = static_cast<moksha::i8>(static_cast<int>(rng.next() % 41) - 20);
            }
        }
        return out;
    }
    return out;
}

inline TensorDef make(const char* name, std::vector<u64> dims, const std::vector<f32>& values,
                      TensorType type) {
    TensorDef t;
    t.name = name;
    t.dims = std::move(dims);
    t.type = type;
    u32 rows = 1, cols = 1;
    if (t.dims.size() >= 2) {
        cols = static_cast<u32>(t.dims[0]);
        rows = static_cast<u32>(t.dims[1]);
        if (t.dims.size() >= 3) rows *= static_cast<u32>(t.dims[2]);
    } else {
        cols = static_cast<u32>(t.dims[0]);
    }
    t.data = quantize_rows(values, rows, cols, type);
    return t;
}

}  // namespace detail

// Writes a valid miniature MoE GGUF and returns true on success.
inline bool write_model(const char* path, const Spec& spec, char* err, u64 err_len) {
    using namespace detail;  // NOLINT
    if (err && err_len) err[0] = 0;
    auto fail = [&](const char* msg) {
        if (err && err_len) std::snprintf(err, err_len, "synthetic: %s", msg);
        return false;
    };
    if (spec.n_embd % spec.n_head != 0) return fail("embd not divisible by heads");
    if (spec.n_embd % 32 != 0 || spec.n_ff % 32 != 0) return fail("dims must be 32-aligned");
    const TensorType dt =
        spec.down_type == TensorType::Unknown ? spec.expert_type : spec.down_type;
    const auto kquant = [](TensorType t) { return t == TensorType::Q4_K || t == TensorType::Q6_K; };
    if ((kquant(spec.expert_type) || kquant(dt)) &&
        (spec.n_embd % moksha::QK_K != 0 || spec.n_ff % moksha::QK_K != 0))
        return fail("Q4_K/Q6_K experts need 256-aligned embd and ffn width");

    // --- vocabulary: 256 byte tokens + merges + special -----------------------
    u32 cs[256];
    byte_codepoints(cs);
    std::vector<std::string> pieces;
    for (u32 b = 0; b < 256; ++b) pieces.push_back(utf8(cs[b]));
    const u32 eos_id = static_cast<u32>(pieces.size());
    pieces.push_back("<|endoftext|>");
    const u32 id_he = static_cast<u32>(pieces.size());
    pieces.push_back("he");
    const u32 id_hel = static_cast<u32>(pieces.size());
    pieces.push_back("hel");
    const u32 id_hell = static_cast<u32>(pieces.size());
    pieces.push_back("hell");
    const u32 id_hello = static_cast<u32>(pieces.size());
    pieces.push_back("hello");
    (void)id_he;
    (void)id_hel;
    (void)id_hell;
    (void)id_hello;
    const u32 n_vocab = static_cast<u32>(pieces.size());

    // --- metadata -------------------------------------------------------------
    std::vector<u8> kv;
    u64 n_kv = 0;
    auto kv_str = [&](const std::string& k, const std::string& v) {
        put_str(kv, k);
        put_u32(kv, 8);
        put_str(kv, v);
        ++n_kv;
    };
    auto kv_u32 = [&](const std::string& k, u32 v) {
        put_str(kv, k);
        put_u32(kv, 4);
        put_u32(kv, v);
        ++n_kv;
    };
    auto kv_f32 = [&](const std::string& k, f32 v) {
        put_str(kv, k);
        put_u32(kv, 6);
        put_f32(kv, v);
        ++n_kv;
    };
    auto kv_bool = [&](const std::string& k, bool v) {
        put_str(kv, k);
        put_u32(kv, 7);
        kv.push_back(v ? 1 : 0);
        ++n_kv;
    };

    const std::string arch = spec.arch;
    kv_str("general.architecture", arch);
    kv_u32("general.alignment", 32);
    kv_str("general.name", "moksha-synthetic-moe");
    kv_u32(arch + ".block_count", spec.n_layer);
    kv_u32(arch + ".embedding_length", spec.n_embd);
    kv_u32(arch + ".attention.head_count", spec.n_head);
    kv_u32(arch + ".attention.head_count_kv", spec.n_head_kv);
    kv_u32(arch + ".feed_forward_length", spec.n_ff);
    kv_u32(arch + ".expert_count", spec.n_expert);
    kv_u32(arch + ".expert_used_count", spec.top_k);
    kv_u32(arch + ".context_length", spec.ctx);
    kv_f32(arch + ".rope.freq_base", 10000.0f);
    kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    kv_bool(arch + ".expert_weights_norm", true);
    const bool qwen = arch.rfind("qwen35", 0) == 0;
    if (qwen) {
        kv_u32(arch + ".full_attention_interval", spec.n_layer + 1);
        kv_u32(arch + ".ssm.state_size", spec.ssm_d_state);
        kv_u32(arch + ".ssm.conv_kernel", spec.ssm_d_conv);
        kv_u32(arch + ".ssm.time_step_rank", spec.ssm_dt_rank);
        kv_u32(arch + ".ssm.group_count", spec.ssm_n_group);
        kv_u32(arch + ".ssm.inner_size", spec.n_embd);
    }
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_u32("tokenizer.ggml.eos_token_id", eos_id);
    kv_u32("tokenizer.ggml.bos_token_id", eos_id);
    kv_bool("tokenizer.ggml.add_bos_token", false);

    // tokens
    put_str(kv, "tokenizer.ggml.tokens");
    put_u32(kv, 9);
    put_u32(kv, 8);
    put_u64(kv, pieces.size());
    for (const auto& p : pieces) put_str(kv, p);
    ++n_kv;
    // token types (1 = normal, 3 = control)
    put_str(kv, "tokenizer.ggml.token_type");
    put_u32(kv, 9);
    put_u32(kv, 4);
    put_u64(kv, pieces.size());
    for (u32 i = 0; i < n_vocab; ++i) put_u32(kv, i == eos_id ? 3u : 1u);
    ++n_kv;
    // merges
    const std::vector<std::string> merges = {"h e", "he l", "hel l", "hell o"};
    put_str(kv, "tokenizer.ggml.merges");
    put_u32(kv, 9);
    put_u32(kv, 8);
    put_u64(kv, merges.size());
    for (const auto& m : merges) put_str(kv, m);
    ++n_kv;

    // --- tensors --------------------------------------------------------------
    const u32 hd = spec.n_embd / spec.n_head;
    const u32 q_dim = spec.n_head * hd;
    const u32 kv_dim = spec.n_head_kv * hd;
    const TensorType wt = TensorType::F32;

    std::vector<TensorDef> tensors;
    Rng rng;

    // Embeddings and output.
    {
        std::vector<f32> emb(static_cast<size_t>(spec.n_embd) * n_vocab);
        for (auto& v : emb) v = rng.sym(0.2f);
        tensors.push_back(make("token_embd.weight", {spec.n_embd, n_vocab}, emb, wt));
        std::vector<f32> outw(static_cast<size_t>(spec.n_embd) * n_vocab);
        for (auto& v : outw) v = rng.sym(0.2f);
        tensors.push_back(make("output.weight", {spec.n_embd, n_vocab}, outw, wt));
        std::vector<f32> norm(spec.n_embd, 1.0f);
        tensors.push_back(make("output_norm.weight", {spec.n_embd}, norm, wt));
    }

    for (u32 l = 0; l < spec.n_layer; ++l) {
        char name[96];
        std::vector<f32> norm(spec.n_embd, 1.0f);
        std::snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        tensors.push_back(make(name, {spec.n_embd}, norm, wt));
        std::snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        tensors.push_back(make(name, {spec.n_embd}, norm, wt));

        auto mat = [&](const char* fmt, u32 cols, u32 rows, f32 scale) {
            std::vector<f32> w(static_cast<size_t>(cols) * rows);
            for (auto& v : w) v = rng.sym(scale);
            char n2[96];
            std::snprintf(n2, sizeof(n2), fmt, l);
            tensors.push_back(make(n2, {cols, rows}, w, wt));
        };
        auto vec = [&](const char* fmt, u32 n, f32 value) {
            std::vector<f32> v(n, value);
            char n2[96];
            std::snprintf(n2, sizeof(n2), fmt, l);
            tensors.push_back(make(n2, {n}, v, wt));
        };
        if (qwen) {
            // Gated DeltaNet block: conv/gate widths derive from the SSM geometry
            // the loader reads back out of the metadata above.
            const u32 key_dim = spec.ssm_n_group * spec.ssm_d_state;
            const u32 value_dim = spec.n_embd;
            const u32 conv_dim = 2u * key_dim + value_dim;
            mat("blk.%u.attn_qkv.weight", spec.n_embd, conv_dim, 0.02f);
            mat("blk.%u.attn_gate.weight", spec.n_embd, value_dim, 0.02f);
            mat("blk.%u.ssm_conv1d.weight", spec.ssm_d_conv, conv_dim, 0.01f);
            vec("blk.%u.ssm_dt.bias", spec.ssm_dt_rank, 0.0f);
            vec("blk.%u.ssm_a", spec.ssm_dt_rank, -4.0f);
            mat("blk.%u.ssm_alpha.weight", spec.n_embd, spec.ssm_dt_rank, 0.02f);
            mat("blk.%u.ssm_beta.weight", spec.n_embd, spec.ssm_dt_rank, 0.02f);
            vec("blk.%u.ssm_norm.weight", spec.ssm_d_state, 1.0f);
            mat("blk.%u.ssm_out.weight", value_dim, spec.n_embd, 0.02f);
        } else {
            mat("blk.%u.attn_q.weight", spec.n_embd, q_dim, 0.15f);
            mat("blk.%u.attn_k.weight", spec.n_embd, kv_dim, 0.15f);
            mat("blk.%u.attn_v.weight", spec.n_embd, kv_dim, 0.15f);
            mat("blk.%u.attn_output.weight", q_dim, spec.n_embd, 0.15f);
        }
        mat("blk.%u.ffn_gate_inp.weight", spec.n_embd, spec.n_expert, 0.6f);

        // Packed 3D expert tensors, quantised through the active expert type.
        auto experts = [&](const char* fmt, u32 cols, u32 rows, f32 scale, TensorType ty) {
            std::vector<f32> w(static_cast<size_t>(cols) * rows * spec.n_expert);
            for (auto& v : w) v = rng.sym(scale);
            char n2[96];
            std::snprintf(n2, sizeof(n2), fmt, l);
            tensors.push_back(make(n2, {cols, rows, spec.n_expert}, w, ty));
        };
        experts("blk.%u.ffn_gate_exps.weight", spec.n_embd, spec.n_ff, 0.12f, spec.expert_type);
        experts("blk.%u.ffn_up_exps.weight", spec.n_embd, spec.n_ff, 0.12f, spec.expert_type);
        experts("blk.%u.ffn_down_exps.weight", spec.n_ff, spec.n_embd, 0.12f, dt);
        if (spec.expert_bias) {
            std::vector<f32> b(static_cast<size_t>(spec.n_ff) * spec.n_expert);
            for (auto& v : b) v = rng.sym(0.05f);
            std::snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.bias", l);
            tensors.push_back(make(name, {spec.n_ff, spec.n_expert}, b, wt));
        }
    }

    // --- layout ---------------------------------------------------------------
    std::vector<u64> offsets(tensors.size(), 0);
    u64 cursor = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        cursor = (cursor + 31) / 32 * 32;
        offsets[i] = cursor;
        cursor += tensors[i].data.size();
    }

    std::vector<u8> infos;
    for (size_t i = 0; i < tensors.size(); ++i) {
        put_str(infos, tensors[i].name);
        put_u32(infos, static_cast<u32>(tensors[i].dims.size()));
        for (u64 d : tensors[i].dims) put_u64(infos, d);
        put_u32(infos, static_cast<u32>(tensors[i].type));
        put_u64(infos, offsets[i]);
    }

    std::vector<u8> out;
    put_u32(out, 0x46554747u);
    put_u32(out, 3);
    put_u64(out, tensors.size());
    put_u64(out, n_kv);
    out.insert(out.end(), kv.begin(), kv.end());
    out.insert(out.end(), infos.begin(), infos.end());
    while (out.size() % 32) out.push_back(0);
    const u64 data_start = out.size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        const u64 want = data_start + offsets[i];
        while (out.size() < want) out.push_back(0);
        out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) return fail("cannot create output file");
    const size_t wrote = std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
    if (wrote != out.size()) return fail("short write");
    return true;
}

}  // namespace synth

#endif  // MOKSHA_TESTS_SYNTHETIC_GGUF_H
