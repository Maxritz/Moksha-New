// MOKSHA — lock-free-ish JSONL telemetry used by the gates and the CLI.
#ifndef MOKSHA_CORE_TELEMETRY_H
#define MOKSHA_CORE_TELEMETRY_H

#include <atomic>
#include <cstdio>

#include "core/types.h"

namespace moksha {

class Telemetry {
  public:
    bool open(const char* path);
    void close();
    bool enabled() const { return f_ != nullptr; }

    void event(const char* kind, const char* key, f64 value);
    void str(const char* kind, const char* key, const char* value);
    void line(const char* raw_json);
    void flush();

  private:
    void lock() {
        while (flag_.test_and_set(std::memory_order_acquire)) {
        }
    }
    void unlock() { flag_.clear(std::memory_order_release); }

    std::FILE* f_ = nullptr;
    std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
};

Telemetry& telemetry();
u64 now_ns();
f64 now_s();

}  // namespace moksha

#endif  // MOKSHA_CORE_TELEMETRY_H
