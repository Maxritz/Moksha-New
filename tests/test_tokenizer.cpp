// MOKSHA — Gate 0: tokenizer round-trip and merge test.
#include <cstdio>
#include <cstring>
#include <string>

#include "core/arena.h"
#include "gguf/gguf_reader.h"
#include "synthetic_gguf.h"
#include "tokenizer/tokenizer.h"

int main() {
    const char* path = "synthetic_tok.gguf";
    synth::Spec spec;
    char err[512];
    if (!synth::write_model(path, spec, err, sizeof(err))) {
        std::printf("FAIL write_model: %s\n", err);
        return 1;
    }

    int fails = 0;
    auto check = [&](bool cond, const char* what) {
        if (!cond) {
            std::printf("FAIL %s\n", what);
            ++fails;
        } else {
            std::printf("ok   %s\n", what);
        }
    };

    moksha::Arena arena;
    if (!arena.init(16ull << 20)) {
        std::printf("FAIL arena\n");
        return 1;
    }
    moksha::GgufFile g;
    if (!g.open(path, arena, err, sizeof(err))) {
        std::printf("FAIL gguf: %s\n", err);
        return 1;
    }
    moksha::Tokenizer tok;
    check(tok.init(g, arena, err, sizeof(err)), "tokenizer init");
    if (fails) return 1;

    check(tok.n_vocab() == 261, "vocab size");
    check(tok.kind() == moksha::Tokenizer::Kind::Gpt2Bpe, "gpt2 bpe model");
    check(tok.has_merges(), "merges loaded");

    const moksha::u32 hello = tok.find_piece("hello");
    check(hello != moksha::kNoToken, "hello token exists");

    moksha::u32 ids[256];
    moksha::u32 n = tok.encode("hello", ids, 256);
    check(n == 1, "BPE merges hello into one token");
    check(n == 1 && ids[0] == hello, "hello token id");

    char buf[64];
    const moksha::u64 len = tok.decode_token(hello, buf, sizeof(buf));
    check(len == 5 && std::memcmp(buf, "hello", 5) == 0, "hello detokenizes");
    check(!tok.add_bos(), "no bos prefix");

    // Fixed-id fixtures for the synthetic table: 256 GPT-2 byte tokens in byte
    // order (printable ASCII keeps its byte value), then 256 = <|endoftext|>,
    // 257 = "he", 258 = "hel", 259 = "hell", 260 = "hello"; merges are
    // "h e", "he l", "hel l", "hell o". The expectations below follow from
    // GPT-2 bytes_to_unicode plus merge order, not from this implementation, so
    // they fail on a wrong id mapping instead of merely on a broken round trip.
    auto encodes_to = [&](const char* text, const moksha::u32* want, moksha::u32 m,
                          const char* what) {
        moksha::u32 got[64];
        const moksha::u32 got_n = tok.encode(text, got, 64);
        bool same = got_n == m;
        for (moksha::u32 i = 0; same && i < m; ++i) same = got[i] == want[i];
        check(same, what);
    };
    check(hello == 260, "hello id is 260");
    check(tok.find_piece("hell") == 259, "hell id is 259");
    const moksha::u32 w_xyz[] = {120, 121, 122};  // 'x','y','z' byte tokens
    encodes_to("xyz", w_xyz, 3, "unmerged bytes stay single byte tokens");
    const moksha::u32 w_the[] = {116, 257};  // 't' + merged "he"
    encodes_to("the", w_the, 2, "lowest-rank merge applies first");
    const moksha::u32 w_hellx[] = {259, 120};  // merge chain stops at "hell"
    encodes_to("hellx", w_hellx, 2, "merge chain does not invent a token");

    const std::string text = "the quick brown fox\njumps 42!";
    n = tok.encode(text, ids, 256);
    check(n > 0, "text encodes");
    check(tok.decode(ids, n) == text, "byte-level round trip");

    const moksha::u32 eos = tok.find_piece("<|endoftext|>");
    check(tok.is_eog(eos), "eos is an end-of-generation token");
    check(tok.is_eog(tok.id_eos()), "eos id registered");

    g.close();
    arena.release();
    std::remove(path);
    std::printf(fails ? "test_tokenizer: FAILED (%d)\n" : "test_tokenizer: PASSED\n", fails);
    return fails ? 1 : 0;
}
