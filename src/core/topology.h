// MOKSHA — x86-64 hybrid CPU topology detector (P / E / LPE classes) + ISA.
#ifndef MOKSHA_CORE_TOPOLOGY_H
#define MOKSHA_CORE_TOPOLOGY_H

#include "core/types.h"

namespace moksha {

enum class CpuClass : u8 { Performance = 0, Efficiency = 1, Unknown = 2 };

enum : u32 {
    kIsaAvx2 = 1u << 0,
    kIsaFma = 1u << 1,
    kIsaF16c = 1u << 2,
    kIsaAvxVnni = 1u << 3,
    kIsaBmi2 = 1u << 4,
    kIsaAvx512f = 1u << 5,  // AVX-512F available when OS-managed ZMM state is enabled
};

struct CoreInfo {
    u32 cpu = 0;          // OS cpu index
    CpuClass cls = CpuClass::Unknown;
    u32 capacity = 0;     // relative capacity (max = 1024)
};

constexpr u32 kMaxCores = 256;

struct Topology {
    u32 n_cores = 0;
    CoreInfo cores[kMaxCores]{};
    u32 n_perf = 0;
    u32 n_eff = 0;
    u32 isa = 0;
    char vendor[16] = {0};
    char model[96] = {0};
    u64 mem_total = 0;
    u64 mem_available = 0;
};

// Detect once, cached process-wide.
const Topology& topology_detect();
inline bool cpu_has(u32 isa_bit) { return (topology_detect().isa & isa_bit) != 0; }

// Human-readable ISA summary, e.g. "AVX2+FMA+F16C+AVX-VNNI+BMI2".
const char* isa_string(u32 isa, char* buf, u64 buf_len);
const char* cpu_class_name(CpuClass c);

}  // namespace moksha

#endif  // MOKSHA_CORE_TOPOLOGY_H
