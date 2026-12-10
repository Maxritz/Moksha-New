// MOKSHA — Gate: the second turn of one CLI process must produce the same logits
// as a fresh single-turn run of the same prompt.
//
// The interactive loop ends every turn with Engine::reset(), so each turn starts
// from zero state. On a hybrid-recurrent model (qwen35moe / MiniCPM) part of that
// state is the conv/SSM ring, which is not the KV cache; if reset() leaves any of
// it behind, turn two answers from the state turn one left, and a two-turn run no
// longer matches one turn alone. e0bd7e0 zeroed those buffers and this gate drives
// the shipped binary so the fix stays fixed: removing one memset makes turn two's
// logits differ here.
//
// The observable is the CLI's "[logits] <hash> <steps>" line, printed when
// MOKSHA_DUMP_LOGITS is set: one FNV-1a over the raw bits of the prefill logits
// and then of every decoded step, so a whole turn collapses to one number. Equal
// token ids would be weaker; bit-identical logits over the whole vocabulary is the
// invariant the reset has to preserve.
//
// Both runs are greedy at temperature 0, so the comparison does not depend on the
// sampler's random stream. The two-turn run gets its prompts on stdin (the CLI's
// interactive mode), which is how a chat session feeds it.
//
// Exit codes: 0 pass, 1 fail, 77 skip (no CLI / model configured).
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

// 16 greedy tokens is enough to run the recurrent state forward a few times and
// keeps the gate quick; the two runs cost about 10 s at ~7 tok/s.
constexpr int kTokens = 16;

// Short prompt: prefill is part of the compared hash, and a long one would only
// make the gate slower.
const char* kPrompt = "The quick brown fox";

struct Turn {
    unsigned long long hash = 0;
    int steps = 0;
};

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

// One entry per generate() call, in the order the turns ran. Anything else in the
// output (banner, prompt echo, bracketed statistics) is ignored.
std::vector<Turn> logit_turns(const std::string& out) {
    std::vector<Turn> turns;
    size_t i = 0;
    while (i < out.size()) {
        size_t j = out.find('\n', i);
        if (j == std::string::npos) j = out.size();
        if (out.compare(i, 9, "[logits] ") == 0) {
            Turn t;
            if (std::sscanf(out.c_str() + i, "[logits] %llx %d", &t.hash, &t.steps) == 2)
                turns.push_back(t);
        }
        i = j + 1;
    }
    return turns;
}

void report(const char* what, const std::string& out) {
    std::printf("---- %s output (first 1200 chars) ----\n", what);
    std::printf("%s\n", out.substr(0, 1200).c_str());
    std::printf("---- end %s ----\n", what);
}

void usage() {
    std::fprintf(stderr,
                 "usage: test_cli_turns [cli|--cli PATH] [model|--model PATH]\n"
                 "                     [--tokens N] [--threads N]\n"
                 "  empty slots fall back to the CLI in this build and to\n"
                 "  $MOKSHA_TEST_MODEL; --tokens defaults to 16, --threads to 32\n"
                 "  exits 77 (skip) unless both paths are known\n");
}

}  // namespace

int main(int argc, char** argv) {
    const char* cli = nullptr;
    const char* model = nullptr;
    const char* positional[2] = {nullptr, nullptr};
    int npos = 0;
    int tokens = kTokens;
    int threads = 32;

    for (int i = 1; i < argc; ++i) {
        const char* k = argv[i];
        if (k[0] != '-') {
            if (npos == 2) {
                std::printf("error: unexpected argument \"%s\"\n", k);
                return 2;
            }
            positional[npos++] = k;
            continue;
        }
        if (std::strcmp(k, "-h") == 0 || std::strcmp(k, "--help") == 0) {
            usage();
            return 0;
        }
        const bool number = std::strcmp(k, "--tokens") == 0 || std::strcmp(k, "--threads") == 0;
        const bool path = std::strcmp(k, "--cli") == 0 || std::strcmp(k, "--model") == 0;
        if (!number && !path) {
            std::printf("error: unknown option \"%s\"\n", k);
            usage();
            return 2;
        }
        if (i + 1 >= argc) {
            std::printf("error: %s needs a value\n", k);
            return 2;
        }
        const char* v = argv[++i];
        const int n = std::atoi(v);
        if (number && n < 1) {
            std::printf("error: %s needs a positive integer, got \"%s\"\n", k, v);
            return 2;
        }
        if (std::strcmp(k, "--cli") == 0) cli = v;
        else if (std::strcmp(k, "--model") == 0) model = v;
        else if (std::strcmp(k, "--tokens") == 0) tokens = n;
        else threads = n;
    }

    const char** slots[2] = {&cli, &model};
    for (int i = 0; i < npos; ++i)
        for (const char** s : slots)
            if (!*s) {
                *s = positional[i];
                break;
            }

    if (!model) model = std::getenv("MOKSHA_TEST_MODEL");
    if (!model || !cli) {
        std::printf("SKIP: set MOKSHA_TEST_MODEL (and pass the CLI path) to run the two-turn "
                    "reset gate\n");
        std::printf("      model=%s cli=%s\n", model ? model : "(unset)", cli ? cli : "(unset)");
        return kSkip;
    }
    std::error_code ec;
    if (!std::filesystem::exists(model, ec) || !std::filesystem::exists(cli, ec)) {
        std::printf("SKIP: configured path does not exist (model=%s cli=%s)\n", model, cli);
        return kSkip;
    }

    // The interactive mode reads whole lines, so the two turns are two lines. The
    // file is written as bytes (LF, no conversion): a CRLF file would leave '\r'
    // on the prompt and change the tokenised text.
    const std::filesystem::path in_path =
        std::filesystem::temp_directory_path(ec) / "moksha_cli_turns_prompts.txt";
    {
        FILE* f = std::fopen(in_path.string().c_str(), "wb");
        if (!f) {
            std::printf("error: cannot write %s\n", in_path.string().c_str());
            return 2;
        }
        std::fprintf(f, "%s\n%s\n", kPrompt, kPrompt);
        std::fclose(f);
    }

    // cmd.exe needs the whole line wrapped in one extra pair of quotes when the
    // command itself starts with a quoted executable, otherwise it strips the
    // first quote and tries to run "build-cmake" as the program.
    const auto quote = [](const std::string& s) { return std::string("\"") + s + "\""; };
    const std::string cli_abs = std::filesystem::absolute(cli, ec).string();
#if defined(_WIN32)
    const std::string env_prefix = "set MOKSHA_DUMP_LOGITS=1 && ";
    const std::string stdin_redirect = " < " + quote(in_path.string());
#else
    const std::string env_prefix = "MOKSHA_DUMP_LOGITS=1 ";
    const std::string stdin_redirect = " < " + quote(in_path.string());
#endif
    const auto make_cmd = [&](const std::string& extra) {
        return "\"" + env_prefix + quote(cli_abs) + " --model " + quote(model) +
               " --threads " + std::to_string(threads) + " --tokens " + std::to_string(tokens) +
               " --temp 0 --greedy" + extra + " 2>&1\"";
    };
    std::printf("two-turn reset gate: %d greedy tokens, %d threads, prompt \"%s\"\n", tokens,
                threads, kPrompt);

    // Reference: one turn in a fresh process.
    const std::string one_out = run_command(make_cmd(" --prompt " + quote(kPrompt)));
    // Two turns in one process, through interactive mode.
    const std::string two_out = run_command(make_cmd(stdin_redirect));

    const std::vector<Turn> one = logit_turns(one_out);
    const std::vector<Turn> two = logit_turns(two_out);

    std::printf("single-turn run: %zu turn(s) | two-turn run: %zu turn(s)\n", one.size(),
                two.size());

    if (one.size() != 1) {
        std::printf("FAIL: the single-turn run printed %zu [logits] lines, expected 1; the dump "
                    "hook is missing or the run failed before decoding\n",
                    one.size());
        report("single", one_out);
        return kFail;
    }
    if (two.size() != 2) {
        std::printf("FAIL: the two-turn run printed %zu [logits] lines, expected 2; interactive "
                    "mode did not run both turns\n",
                    two.size());
        report("two-turn", two_out);
        return kFail;
    }
    if (one[0].steps < 1 || two[0].steps < 1 || two[1].steps < 1) {
        std::printf("FAIL: a turn decoded no tokens (steps %d/%d/%d), so the hashes cover "
                    "prefill alone\n",
                    one[0].steps, two[0].steps, two[1].steps);
        report("single", one_out);
        report("two-turn", two_out);
        return kFail;
    }

    std::printf("  single turn       %016llx (%d steps)\n", one[0].hash, one[0].steps);
    std::printf("  two-turn, turn 1  %016llx (%d steps)\n", two[0].hash, two[0].steps);
    std::printf("  two-turn, turn 2  %016llx (%d steps)\n", two[1].hash, two[1].steps);

    // Turn 1 runs on a fresh engine, so it must match too; a mismatch there means
    // the interactive path differs from --prompt for a reason other than the reset,
    // and the turn-2 comparison would then be meaningless.
    if (two[0].hash != one[0].hash || two[0].steps != one[0].steps) {
        std::printf("FAIL: turn 1 of the two-turn run already differs from the single-turn run, "
                    "so the reset is not the cause; the interactive path is fed differently\n");
        report("single", one_out);
        report("two-turn", two_out);
        return kFail;
    }

    if (two[1].hash == one[0].hash && two[1].steps == one[0].steps) {
        std::printf("two-turn reset: PASSED (turn 2 matches the single-turn run bit for bit)\n");
        std::filesystem::remove(in_path, ec);
        return 0;
    }

    std::printf("FAIL: turn 2 logits differ from a fresh single-turn run (%016llx vs %016llx, "
                "%d vs %d steps), so state from turn 1 survived Engine::reset()\n",
                two[1].hash, one[0].hash, two[1].steps, one[0].steps);
    report("single", one_out);
    report("two-turn", two_out);
    std::filesystem::remove(in_path, ec);
    return kFail;
}
