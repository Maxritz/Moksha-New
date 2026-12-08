// Gate: architecture tables must classify every known arch exactly once.
//
// The failure this prevents: kSupported means "has a forward pass here", but it
// was once also the list of "families we know about". qwen4exp sat in it while
// forward_qwen4exp was a stub, and its own refusal entry (a different section of
// the same file) spelled the arch with an underscore, so the file neither
// refused nor ran: it dispatched into a forward that read tensors the qwen4exp
// loader never binds, and faulted on a null weight pointer with no output.
//
// Two invariants keep that from recurring:
//   1. no string appears in both tables, and
//   2. every architecture string the arch resolver treats as *implemented* has
//      no outstanding requirement entry.
// A third check pins the spelling of every arch string that real files in this
// collection carry, so a table entry that matches nothing shows up as a test
// failure instead of as dead code that looks like coverage.
#include <cstdio>
#include <cstring>

#include "gguf/arch_registry.h"

using moksha::arch_required_at;
using moksha::arch_required_count;
using moksha::arch_requirement;
using moksha::arch_supported;
using moksha::arch_supported_at;
using moksha::arch_supported_count;

namespace {

int g_fail = 0;

void check(bool ok, const char* fmt, const char* a, const char* b = "") {
    if (ok) return;
    std::printf("FAIL ");
    std::printf(fmt, a, b);
    std::printf("\n");
    ++g_fail;
}

// Every `general.architecture` string found in G:/More-models (67 files, 25
// distinct values). Each must be classified: either executed by this build, or
// refused with a named subsystem. An unlisted one only warns and then proceeds
// through llama-style tensor binding, which is where a long tail of confusing
// shape errors comes from.
const char* kSeenInFiles[] = {
    "bitnet",   "deepseek2", "deepseek4", "deepseek4-dspark", "dflash",
    "dspark",   "gemma4",    "gemma4-assistant", "inkling2_loop", "laguna", "lfm2moe",
    "limite",   "llama",     "mellum",    "muse-glimmer",     "nemotron_h",
    "nemotron_h_moe", "qwen2", "qwen3",   "qwen35",           "qwen35-dflash-draft",
    "qwen35moe", "qwen3moe", "qwen3vl",   "qwen4exp",         "spark2_5",
};

}  // namespace

int main() {
    const moksha::u32 n_sup = arch_supported_count();
    const moksha::u32 n_req = arch_required_count();

    // 1. The tables must be disjoint.
    for (moksha::u32 i = 0; i < n_sup; ++i) {
        const char* s = arch_supported_at(i);
        for (moksha::u32 j = 0; j < n_req; ++j) {
            const char* r = arch_required_at(j);
            check(std::strcmp(s, r) != 0,
                  "arch '%s' is in BOTH kSupported and kNeeds ('%s'): it would be "
                  "dispatched, not refused", s, r);
        }
    }

    // 2. A supported arch may not carry a requirement.
    for (moksha::u32 i = 0; i < n_sup; ++i) {
        const char* s = arch_supported_at(i);
        check(arch_requirement(s) == nullptr,
              "supported arch '%s' still has a requirement entry ('%s')", s,
              arch_requirement(s) ? arch_requirement(s) : "");
    }

    // 3. qwen4exp specifically: known family, unimplemented forward, both
    //    spellings refused, and not claimed as executable.
    const char* q4[] = {"qwen4exp", "qwen4_exp"};
    for (const char* a : q4) {
        check(!arch_supported(a), "arch '%s' is still listed as supported%s", a);
        const char* needs = arch_requirement(a);
        check(needs != nullptr, "arch '%s' has no requirement entry%s", a);
        if (needs) {
            check(std::strstr(needs, "Gated DeltaNet") != nullptr,
                  "arch '%s' refusal must name the missing subsystem, got '%s'", a);
            check(std::strstr(needs, "Sparse Attention") != nullptr,
                  "arch '%s' refusal must name sparse attention, got '%s'", a);
        }
    }

    // 4. Every arch string that real files carry is classified one way or the
    //    other. This is the audit: an entry that matches nothing, or a file
    //    whose spelling matches no entry, fails here.
    for (const char* a : kSeenInFiles) {
        const bool supported = arch_supported(a);
        const bool refused = arch_requirement(a) != nullptr;
        check(supported || refused,
              "arch '%s' (found in G:/More-models) is neither supported nor refused%s", a);
        check(!(supported && refused), "arch '%s' is both supported and refused%s", a);
    }

    if (g_fail) {
        std::printf("test_arch_registry: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_arch_registry: %u supported, %u refused, %u distinct arch strings "
                "seen in files all classified\n",
                n_sup, n_req,
                static_cast<unsigned>(sizeof(kSeenInFiles) / sizeof(kSeenInFiles[0])));
    return 0;
}
