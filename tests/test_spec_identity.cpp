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
    const auto make_cmd = [&](const std::string& extra) {
        return "\"" + quote(cli_abs) + " --model " + quote(model) + " --bake 4 --threads 32 --tokens " +
               std::to_string(kTokens) + " --temp 0 --seed 1 --prompt " + quote(kPrompt) + extra +
               " 2>&1\"";
    };
    std::printf("spec identity gate: %d greedy tokens, prompt \"%s\"\n", kTokens, kPrompt);

    const std::string plain_out = run_command(make_cmd(""));
    const std::string spec_out = run_command(make_cmd(" --drafter " + quote(drafter) + " --spec"));

    const std::string plain = decoded_text(plain_out);
    const std::string spec = decoded_text(spec_out);
    std::printf("plain decode: %zu chars, --spec: %zu chars\n", plain.size(), spec.size());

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

    if (plain == spec) {
        std::printf("spec identity: PASSED (--spec output is identical to plain greedy decode)\n");
        return 0;
    }

    // Name the first divergent line so a failure points at the token that moved.
    size_t i = 0, line_no = 1;
    while (i < plain.size() && i < spec.size() && plain[i] == spec[i]) {
        if (plain[i] == '\n') ++line_no;
        ++i;
    }
    std::printf("FAIL: outputs diverge at line %zu (offset %zu)\n", line_no, i);
    std::printf("  plain: %s\n", plain.substr(i, 120).c_str());
    std::printf("  --spec: %s\n", spec.substr(i, 120).c_str());
    report("plain", plain_out);
    report("--spec", spec_out);
    return kFail;
}
