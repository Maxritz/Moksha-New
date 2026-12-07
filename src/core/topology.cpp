// MOKSHA — x86-64 topology + ISA detection (Linux sysfs, Windows GLPIEx).
#include "core/topology.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "pal/pal.h"

#if !defined(__x86_64__) && !defined(_M_X64)
#error "Moksha currently targets x86-64 (Linux / Windows) only"
#endif

// <windows.h> is needed by the MinGW/clang Windows targets as well, not just
// MSVC: detect_classes_windows() and topology_detect() use Win32 types there.
#if defined(_WIN32)
#include <windows.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace moksha {
namespace {

void cpuid4(u32 leaf, u32 sub, u32 out[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
    out[0] = static_cast<u32>(r[0]);
    out[1] = static_cast<u32>(r[1]);
    out[2] = static_cast<u32>(r[2]);
    out[3] = static_cast<u32>(r[3]);
#else
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#endif
}

u64 xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    u32 eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<u64>(edx) << 32) | eax;
#endif
}

void detect_isa(Topology& t) {
    u32 a[4] = {0, 0, 0, 0};
    cpuid4(0, 0, a);
    const u32 max_leaf = a[0];
    char vendor[13] = {0};
    std::memcpy(vendor, &a[1], 4);
    std::memcpy(vendor + 4, &a[3], 4);
    std::memcpy(vendor + 8, &a[2], 4);
    std::snprintf(t.vendor, sizeof(t.vendor), "%s", vendor);

    // Brand string.
    u32 brand[12] = {0};
    u32 ext_max = 0;
    cpuid4(0x80000000u, 0, a);
    ext_max = a[0];
    if (ext_max >= 0x80000004u) {
        for (u32 i = 0; i < 3; ++i) cpuid4(0x80000002u + i, 0, brand + i * 4);
        char* dst = t.model;
        std::snprintf(dst, sizeof(t.model), "%s", reinterpret_cast<const char*>(brand));
        // Trim leading spaces.
        char* p = dst;
        while (*p == ' ') ++p;
        if (p != dst) std::memmove(dst, p, std::strlen(p) + 1);
    }
    if (max_leaf < 1) return;

    u32 f1[4];
    cpuid4(1, 0, f1);
    const bool fma = (f1[2] & (1u << 12)) != 0;
    const bool f16c = (f1[2] & (1u << 29)) != 0;
    const bool osxsave = (f1[2] & (1u << 27)) != 0;
    const bool avx = (f1[2] & (1u << 28)) != 0;

    if (max_leaf >= 7) {
        u32 f7[4];
        cpuid4(7, 0, f7);
        const bool avx2 = (f7[1] & (1u << 5)) != 0;
        const bool bmi2 = (f7[1] & (1u << 8)) != 0;
        const bool avxvnni = (f7[2] & (1u << 11)) != 0;
        const bool avx512f = (f7[1] & (1u << 16)) != 0;

        // Verify OS-managed register state before advertising vector features.
        bool ymm_ok = false;
        bool zmm_ok = false;
        if (osxsave && avx) {
            const u64 xcr0 = xgetbv0();
            ymm_ok = (xcr0 & 0x6) == 0x6;
            // XMM/YMM + opmask + upper ZMM + ZMM16-31 state.
            zmm_ok = (xcr0 & 0xE6) == 0xE6;
        }
        if (ymm_ok && avx2) t.isa |= kIsaAvx2;
        if (ymm_ok && fma) t.isa |= kIsaFma;
        if (ymm_ok && f16c) t.isa |= kIsaF16c;
        if (ymm_ok && avxvnni) t.isa |= kIsaAvxVnni;
        if (ymm_ok && bmi2) t.isa |= kIsaBmi2;
        if (zmm_ok && avx512f) t.isa |= kIsaAvx512f;
    }
}

#if defined(__linux__)
void detect_classes_linux(Topology& t) {
    for (u32 i = 0; i < t.n_cores; ++i) {
        char path[160];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%u/topology/core_type", i);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        int v = -1;
        if (std::fscanf(f, "%d", &v) != 1) v = -1;
        std::fclose(f);
        // Linux x86 topology: 0 = Atom/E-core, 1 = Core/P-core.
        if (v == 0) {
            t.cores[i].cls = CpuClass::Efficiency;
            t.cores[i].capacity = 512;
        } else if (v == 1) {
            t.cores[i].cls = CpuClass::Performance;
            t.cores[i].capacity = 1024;
        }
    }
}
#else
// PROCESSOR_RELATIONSHIP::EfficiencyClass only exists in the Windows 10 SDK
// (NTDDI_WIN10_RS1+). Older MinGW headers (e.g. Strawberry r8) omit it, so the
// efficiency-class probe is compiled only when the field is actually declared;
// otherwise every core stays Performance (correct on Zen3, which has no E-cores).
#if !defined(__MINGW32__) && defined(NTDDI_VERSION) && (NTDDI_VERSION >= NTDDI_WIN10_RS1)
#define MOKSHA_HAS_EFFCLASS 1
#elif !defined(__MINGW32__) && defined(_WIN32_WINNT) && (_WIN32_WINNT >= 0x0A00)
#define MOKSHA_HAS_EFFCLASS 1
#else
#define MOKSHA_HAS_EFFCLASS 0
#endif

void detect_classes_windows(Topology& t) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return;
    BYTE* buf = static_cast<BYTE*>(std::malloc(len));
    if (!buf) return;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf),
                                          &len)) {
        std::free(buf);
        return;
    }
    DWORD off = 0;
    u32 idx = 0;
    while (off < len && idx < t.n_cores) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf + off);
#if MOKSHA_HAS_EFFCLASS
        if (info->Relationship == RelationProcessorCore &&
            info->Processor.EfficiencyClass > 0) {
            // Map this core's first logical CPU to the topology table.
            const GROUP_AFFINITY& ga = info->Processor.GroupMask[0];
            for (u32 bit = 0; bit < 64; ++bit) {
                if (ga.Mask & (1ull << bit)) {
                    const u32 cpu = ga.Group * 64u + bit;
                    for (u32 i = 0; i < t.n_cores; ++i) {
                        if (t.cores[i].cpu == cpu) {
                            t.cores[i].cls = CpuClass::Efficiency;
                            t.cores[i].capacity = 512;
                        }
                    }
                    break;
                }
            }
        }
#else
        // No EfficiencyClass in this SDK: leave every core at the Performance
        // default (correct for Zen3 / all-P-core parts).
        (void)info;
#endif
        off += info->Size;
        ++idx;
    }
    std::free(buf);
}
#endif

}  // namespace

const char* cpu_class_name(CpuClass c) {
    switch (c) {
        case CpuClass::Performance: return "P";
        case CpuClass::Efficiency: return "E";
        default: return "?";
    }
}

const char* isa_string(u32 isa, char* buf, u64 buf_len) {
    buf[0] = 0;
    struct Ent { u32 bit; const char* name; };
    static const Ent kEnts[] = {
        {kIsaAvx2, "AVX2"}, {kIsaFma, "FMA3"}, {kIsaF16c, "F16C"},
        {kIsaAvxVnni, "AVX-VNNI(supported)"}, {kIsaBmi2, "BMI2"}, {kIsaAvx512f, "AVX-512F"},
    };
    u64 used = 0;
    for (const auto& e : kEnts) {
        if (!(isa & e.bit)) continue;
        const int n = std::snprintf(buf + used, buf_len > used ? buf_len - used : 0,
                                    "%s%s", used ? "+" : "", e.name);
        if (n > 0) used += static_cast<u64>(n);
        if (used >= buf_len) break;
    }
    if (buf[0] == 0) std::snprintf(buf, buf_len, "scalar");
    return buf;
}

const Topology& topology_detect() {
    static Topology cached;
    static bool done = false;
    if (done) return cached;
    done = true;

    Topology& t = cached;
    u32 n = 0;
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    n = si.dwNumberOfProcessors;
#else
    n = std::thread::hardware_concurrency();
#endif
    if (n == 0) n = 1;
    if (n > kMaxCores) n = kMaxCores;
    t.n_cores = n;
    for (u32 i = 0; i < n; ++i) {
        t.cores[i].cpu = i;
        t.cores[i].cls = CpuClass::Performance;
        t.cores[i].capacity = 1024;
    }
    detect_isa(t);
#if defined(__linux__)
    detect_classes_linux(t);
#else
    detect_classes_windows(t);
#endif

    t.n_perf = 0;
    t.n_eff = 0;
    for (u32 i = 0; i < n; ++i) {
        if (t.cores[i].cls == CpuClass::Efficiency)
            ++t.n_eff;
        else
            ++t.n_perf;
    }
    t.mem_total = pal::mem_total_bytes();
    t.mem_available = pal::mem_available_bytes();
    return cached;
}

}  // namespace moksha
