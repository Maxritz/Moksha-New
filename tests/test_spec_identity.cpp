// MOKSHA — Gate: `--spec` must emit exactly the tokens plain greedy decode emits.
//
// The drafter proposes, the target verifies, and the committed sequence has to be
// the same sequence plain greedy decode would have produced — that is the whole
// argument for `--spec` being safe, and until now it rested on hand measurements.
// This gate runs the shipped CLI twice at temperature 0 and compares the decoded
// text, so a change to the drafter (proposals, block width, weight precision) or
// to the verification loop fails here instead of in a README claim.
//
// It drives the real binary rather than re-implementing the loop: a copy of the
// verify loop inside a test would gate the copy, not the code that ships. The CLI
// path comes from CMake ($<TARGET_FILE:moksha_cli>), so ctest always tests the
// binary from this build.
//
// Exit codes: 0 pass, 1 fail, 77 skip (no CLI / model / drafter configured).
// Registered with SKIP_RETURN_CODE 77 so an unconfigured run is visibly skipped
// rather than silently green.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#define popen _popen
#define pclose _pclose
#endif

namespace {

constexpr int kSkip = 77;
constexpr int kFail = 1;

// 48 tokens is enough to cross several draft blocks (block_size 8) without
// making the gate slow: at ~7 tok/s the two runs cost about 20 s.
constexpr int kTokens = 48;

const char* kPrompt = "Write a C function that reverses a singly linked list.";

std::string run_command(const std::string& cmd) {
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return out;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
    pclose(p);
    return out;
}

// The CLI prints a banner before the prompt echo and bracketed statistics after
// the text; neither is part of what is being compared. Everything before (and
// including) the "  memory ..." banner line is dropped, as are lines starting
// with '['. Returns empty if the banner never appeared, which means the run
// failed before decoding and must not read as "both sides empty, so equal".
// The token sequence itself comes from the CLI's "[ids] ..." line, which it
// prints when MOKSHA_DUMP_IDS is set. Comparing ids rather than bytes is the
// actual invariant: two different ids can decode to identical text, so a text
// comparison alone can pass a sequence that is not the greedy one.
std::vector<unsigned long> token_ids(const std::string& out) {
    std::vector<unsigned long> ids;
    size_t i = 0;
    while (i < out.size()) {
        size_t j = out.find('\n', i);
        if (j == std::string::npos) j = out.size();
        if (out.compare(i, 5, "[ids]") == 0) {
            const char* p = out.c_str() + i + 5;
            const char* end = out.c_str() + j;
            while (p < end) {
                char* q = nullptr;
                const unsigned long v = std::strtoul(p, &q, 10);
                if (q == p) {
                    ++p;
                    continue;
                }
                ids.push_back(v);
                p = q;
            }
        }
        i = j + 1;
    }
    return ids;
}

std::string decoded_text(const std::string& out) {
    std::string text;
    bool past_banner = false;
    size_t i = 0;
    while (i < out.size()) {
        size_t j = out.find('\n', i);
        if (j == std::string::npos) j = out.size();
        const std::string line = out.substr(i, j - i);
        if (!past_banner) {
            if (line.rfind("  memory", 0) == 0) past_banner = true;
        } else if (line.rfind("[", 0) != 0) {
            text += line;
            text += '\n';
        }
        i = j + 1;
    }
    return text;
}

void report(const char* what, const std::string& out) {
    std::printf("---- %s output (first 1200 chars) ----\n", what);
    std::printf("%s\n", out.substr(0, 1200).c_str());
    std::printf("---- end %s ----\n", what);
}

}  // namespace

int main(int argc, char** argv) {
    const char* cli = argc > 1 ? argv[1] : std::getenv("MOKSHA_SPEC_CLI");
    const char* model = argc > 2 ? argv[2] : std::getenv("MOKSHA_TEST_MODEL");
    const char* drafter = argc > 3 ? argv[3] : std::getenv("MOKSHA_TEST_DRAFTER");
    if (!model || !drafter || !cli) {
        std::printf("SKIP: set MOKSHA_TEST_MODEL and MOKSHA_TEST_DRAFTER (and pass the CLI path) "
                    "to run the --spec identity gate\n");
        std::printf("      model=%s drafter=%s cli=%s\n", model ? model : "(unset)",
                    drafter ? drafter : "(unset)", cli ? cli : "(unset)");
        return kSkip;
    }
    std::error_code ec;
    if (!std::filesystem::exists(model, ec) || !std::filesystem::exists(drafter, ec) ||
        !std::filesystem::exists(cli, ec)) {
        std::printf("SKIP: configured path does not exist (model=%s drafter=%s cli=%s)\n", model,
                    drafter, cli);
        return kSkip;
    }

    // cmd.exe needs the whole line wrapped in one extra pair of quotes when the
    // command itself starts with a quoted executable, otherwise it strips the
    // first quote and tries to run "build-cmake" as the program.
    const auto quote = [](const std::string& s) { return std::string("\"") + s + "\""; };
    const std::string cli_abs = std::filesystem::absolute(cli, ec).string();
#if defined(_WIN32)
    const std::string env_prefix = "set MOKSHA_DUMP_IDS=1 && ";
#else
    const std::string env_prefix = "MOKSHA_DUMP_IDS=1 ";
#endif
    const auto make_cmd = [&](const std::string& extra) {
        return "\"" + env_prefix + quote(cli_abs) + " --model " + quote(model) +
               " --bake 4 --threads 32 --tokens " + std::to_string(kTokens) +
               " --temp 0 --seed 1 --prompt " + quote(kPrompt) + extra + " 2>&1\"";
    };
    std::printf("spec identity gate: %d greedy tokens, prompt \"%s\"\n", kTokens, kPrompt);

    const std::string plain_out = run_command(make_cmd(""));
    const std::string spec_out = run_command(make_cmd(" --drafter " + quote(drafter) + " --spec"));

    const std::string plain = decoded_text(plain_out);
    const std::string spec = decoded_text(spec_out);
    const std::vector<unsigned long> plain_ids = token_ids(plain_out);
    const std::vector<unsigned long> spec_ids = token_ids(spec_out);
    std::printf("plain decode: %zu tokens, %zu chars | --spec: %zu tokens, %zu chars\n",
                plain_ids.size(), plain.size(), spec_ids.size(), spec.size());

    if (plain.size() < 32) {
        std::printf("FAIL: plain greedy decode produced no text (run failed before decoding)\n");
        report("plain", plain_out);
        return kFail;
    }
    if (spec.size() < 32) {
        std::printf("FAIL: --spec produced no text (run failed before decoding)\n");
        report("--spec", spec_out);
        return kFail;
    }
    // No id line means the run never reached the emitter (or the dump hook was
    // removed): fail rather than fall back to text and pass vacuously.
    if (plain_ids.empty() || spec_ids.empty()) {
        std::printf("FAIL: no [ids] line (plain %zu ids, --spec %zu ids); the id dump hook is "
                    "missing, so the sequences cannot be compared\n",
                    plain_ids.size(), spec_ids.size());
        report("plain", plain_out);
        report("--spec", spec_out);
        return kFail;
    }

    size_t first_diff = 0;
    while (first_diff < plain_ids.size() && first_diff < spec_ids.size() &&
           plain_ids[first_diff] == spec_ids[first_diff])
        ++first_diff;
    const bool ids_equal = first_diff == plain_ids.size() && first_diff == spec_ids.size();

    if (ids_equal && plain == spec) {
        std::printf("spec identity: PASSED (%zu tokens identical to plain greedy decode)\n",
                    plain_ids.size());
        return 0;
    }
    if (ids_equal) {
        std::printf("FAIL: same %zu token ids but different decoded text, so the tokenizer or "
                    "detokenizer is nondeterministic\n",
                    plain_ids.size());
    } else {
        std::printf("FAIL: token sequences diverge at index %zu of %zu/%zu\n", first_diff,
                    plain_ids.size(), spec_ids.size());
        const size_t from = first_diff > 3 ? first_diff - 3 : 0;
        std::printf("  plain: ");
        for (size_t k = from; k < plain_ids.size() && k < from + 8; ++k)
            std::printf("%lu ", plain_ids[k]);
        std::printf("\n  --spec: ");
        for (size_t k = from; k < spec_ids.size() && k < from + 8; ++k)
            std::printf("%lu ", spec_ids[k]);
        std::printf("\n");
    }

    // When the ids agree but the bytes do not, name the first divergent line so a
    // failure points at the text that moved. (When the ids diverge the id report
    // above is the useful one; a second, text-level diff of the same run only
    // repeats it.)
    if (ids_equal) {
        size_t i = 0, line_no = 1;
        while (i < plain.size() && i < spec.size() && plain[i] == spec[i]) {
            if (plain[i] == '\n') ++line_no;
            ++i;
        }
        std::printf("text diverges at line %zu (offset %zu)\n", line_no, i);
        std::printf("  plain: %s\n", plain.substr(i, 120).c_str());
        std::printf("  --spec: %s\n", spec.substr(i, 120).c_str());
    }
    report("plain", plain_out);
    report("--spec", spec_out);
    return kFail;
}
