// memcap_run — run a child inside a Windows memory cap and report what the cap
// cost it.
//
// The peak-RSS numbers in the baseline are measured with all the RAM in the
// machine free, which answers "how much does it touch" but not "what happens on
// a 16 GB laptop". Two different controls answer that:
//
//   --commit-mb N  hard commit charge limit (Job Object). Allocations past N
//                  fail outright. Read-only mapped GGUF pages are file-backed
//                  and are not commit-charged, so this bounds the engine's own
//                  arenas, KV and stacks — the part it cannot get back from the
//                  pagefile. Running the cap down until the child dies gives the
//                  real commit demand, not the arithmetic claim.
//
//   --trim-ms N    discard the child's working set every N ms
//                  (EmptyWorkingSet). This is the 16 GB box analogue: the
//                  footprint may still be "only" 8 GB, but nothing stays
//                  resident, so every token pays to fault its pages back in.
//                  A hard working-set cap needs SE_INC_WORKING_SET_NAME
//                  (administrator), which is why this trims instead: same
//                  eviction, no privilege.
//
// Usage:
//   memcap_run [--commit-mb N] [--trim-ms N] [--label TEXT] -- exe [args...]
//
// Reports the child's exit code, wall time, peak commit, peak working set and
// total page faults, which is enough to turn "4.6 tok/s at 8371 MB" into
// "0.9 tok/s and N faults per token once its pages cannot stay resident".

#if !defined(_WIN32)

#include <cstdio>

int main() {
    std::fputs("memcap_run: Windows only (a Job Object is the cap here)\n", stderr);
    return 2;
}

#else

#include <windows.h>
#include <psapi.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void usage() {
    std::fputs(
        "usage: memcap_run [--commit-mb N] [--trim-ms N] [--trims N] [--label TEXT] -- exe [args...]\n",
        stderr);
    std::fputs(
        "  --commit-mb N  hard commit limit; allocation past it fails\n",
        stderr);
    std::fputs(
        "  --trim-ms N    discard the working set every N ms so re-touched pages\n"
        "                 fault back in (the 16 GB box analogue)\n",
        stderr);
}

std::string quote(const char* s) {
    if (s[0] != '\0' && std::strpbrk(s, " \t\"") == nullptr) return s;
    std::string out = "\"";
    for (const char* p = s; *p; ++p) {
        if (*p == '"') out += '\\';
        out += *p;
    }
    out += '"';
    return out;
}

unsigned long long now_us() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return static_cast<unsigned long long>(static_cast<double>(c.QuadPart) * 1e6 /
                                           static_cast<double>(f.QuadPart));
}

}  // namespace

int main(int argc, char** argv) {
    unsigned long long commit_mb = 0, trim_ms = 0, max_trims = 0;
    const char* label = "";
    int i = 1;
    for (; i < argc; ++i) {
        if (std::strcmp(argv[i], "--") == 0) { ++i; break; }
        if (std::strcmp(argv[i], "--commit-mb") == 0 && i + 1 < argc) {
            commit_mb = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--trim-ms") == 0 && i + 1 < argc) {
            trim_ms = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--trims") == 0 && i + 1 < argc) {
            max_trims = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--label") == 0 && i + 1 < argc) {
            label = argv[++i];
        } else {
            usage();
            return 2;
        }
    }
    if (i >= argc) { usage(); return 2; }
    if (max_trims && !trim_ms) {
        std::fprintf(stderr, "error: --trims needs --trim-ms: nothing would trim\n");
        return 2;
    }

    std::string cmd;
    for (int a = i; a < argc; ++a) {
        if (a > i) cmd += ' ';
        cmd += quote(argv[a]);
    }

    HANDLE job = nullptr;
    if (commit_mb) {
        // A process already inside a job that forbids breakaway cannot be
        // re-homed, and silently running uncapped would turn "measured under a
        // cap" into a lie, so refuse instead.
        job = CreateJobObjectW(nullptr, nullptr);
        if (!job) {
            std::fprintf(stderr, "memcap_run: CreateJobObject failed (%lu)\n", GetLastError());
            return 2;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        jeli.ProcessMemoryLimit = commit_mb * 1024ull * 1024ull;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
            std::fprintf(stderr, "memcap_run: SetInformationJobObject failed (%lu)\n", GetLastError());
            return 2;
        }
    }

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::string mutable_cmd = cmd;
    if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE,
                        CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "memcap_run: CreateProcess failed (%lu) for: %s\n", GetLastError(), cmd.c_str());
        return 2;
    }

    bool assigned = false;
    if (job) {
        assigned = AssignProcessToJobObject(job, pi.hProcess) != 0;
        if (!assigned) {
            std::fprintf(stderr,
                         "memcap_run: AssignProcessToJobObject failed (%lu); the host is "
                         "probably already inside a non-breakaway job, so the cap cannot be "
                         "applied and this run would not be a measurement\n",
                         GetLastError());
            TerminateProcess(pi.hProcess, 2);
            return 2;
        }
    }

    unsigned long long t0 = now_us();
    ResumeThread(pi.hThread);
    unsigned long long trims = 0;
    if (trim_ms) {
        // Drop the resident set on a timer for as long as the child lives. The
        // child's own mapped weights are what gets evicted, so this is the cost
        // of a laptop that cannot keep the model in RAM.
        // --trims fixes how many times the set is dropped, so two runs of the
        // same command do the same amount of eviction work. Left at 0 it trims
        // for the child's whole life, and the count then depends on how long
        // each EmptyWorkingSet takes -- which is what made fault counts noisy.
        for (;;) {
            if (max_trims && trims >= max_trims) {
                WaitForSingleObject(pi.hProcess, INFINITE);
                break;
            }
            if (WaitForSingleObject(pi.hProcess, static_cast<DWORD>(trim_ms)) != WAIT_TIMEOUT) break;
            if (EmptyWorkingSet(pi.hProcess)) ++trims;
        }
    } else {
        WaitForSingleObject(pi.hProcess, INFINITE);
    }
    unsigned long long elapsed_us = now_us() - t0;

    DWORD child_exit = 0;
    GetExitCodeProcess(pi.hProcess, &child_exit);

    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    GetProcessMemoryInfo(pi.hProcess, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));

    unsigned long long job_peak_commit = 0;
    if (assigned) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION got{};
        if (QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &got, sizeof(got), nullptr)) {
            job_peak_commit = got.PeakProcessMemoryUsed;
        }
    }

    std::printf("memcap: label=%s commit_cap_mb=%llu trim_ms=%llu trims=%llu\n",
                label[0] ? label : "-", commit_mb, trim_ms, trims);
    std::printf("memcap: trims_cap=%llu\n", max_trims);
    std::printf("memcap: exit=%lu elapsed_s=%.2f peak_commit_mb=%.1f peak_ws_mb=%.1f "
                "page_faults=%llu\n",
                static_cast<unsigned long>(child_exit), elapsed_us / 1e6,
                (double)(job_peak_commit ? job_peak_commit : pmc.PeakPagefileUsage) / (1024.0 * 1024.0),
                (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0),
                static_cast<unsigned long long>(pmc.PageFaultCount));

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (job) CloseHandle(job);
    return static_cast<int>(child_exit);
}

#endif
