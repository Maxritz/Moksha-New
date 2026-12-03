// MOKSHA — JSONL telemetry implementation.
#include "core/telemetry.h"

#include <chrono>
#include <cstring>

#include "pal/pal.h"

namespace moksha {

Telemetry& telemetry() {
    static Telemetry t;
    return t;
}

u64 now_ns() {
    using clock = std::chrono::steady_clock;
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch())
            .count());
}

f64 now_s() { return static_cast<f64>(now_ns()) * 1e-9; }

bool Telemetry::open(const char* path) {
    close();
    if (!path || !*path) return false;
    f_ = std::fopen(path, "ab");
    if (!f_) return false;
    std::fprintf(f_, "{\"kind\":\"session_start\",\"t\":%.6f}\n", now_s());
    std::fflush(f_);
    return true;
}

void Telemetry::close() {
    if (!f_) return;
    std::fprintf(f_, "{\"kind\":\"session_end\",\"t\":%.6f}\n", now_s());
    std::fclose(f_);
    f_ = nullptr;
}

void Telemetry::event(const char* kind, const char* key, f64 value) {
    if (!f_) return;
    lock();
    std::fprintf(f_, "{\"kind\":\"%s\",\"t\":%.6f,\"%s\":%.6f}\n", kind ? kind : "ev",
                 now_s(), key ? key : "v", value);
    std::fflush(f_);
    unlock();
}

void Telemetry::str(const char* kind, const char* key, const char* value) {
    if (!f_) return;
    lock();
    std::fprintf(f_, "{\"kind\":\"%s\",\"t\":%.6f,\"%s\":\"%s\"}\n", kind ? kind : "ev",
                 now_s(), key ? key : "v", value ? value : "");
    std::fflush(f_);
    unlock();
}

void Telemetry::line(const char* raw_json) {
    if (!f_ || !raw_json) return;
    lock();
    std::fputs(raw_json, f_);
    std::fputc('\n', f_);
    std::fflush(f_);
    unlock();
}

void Telemetry::flush() {
    if (!f_) return;
    lock();
    std::fflush(f_);
    unlock();
}

}  // namespace moksha
