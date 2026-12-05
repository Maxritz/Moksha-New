// MOKSHA — static bump/region arena. One virtual reservation at startup,
// then zero heap traffic for the lifetime of the process.
#ifndef MOKSHA_CORE_ARENA_H
#define MOKSHA_CORE_ARENA_H

#include "core/types.h"

namespace moksha {

class Arena {
  public:
    Arena() = default;
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() { release(); }

    // Reserves `bytes` of virtual address space and commits it. All later
    // allocations are pointer bumps inside this region.
    bool init(u64 bytes);
    void release();

    void* alloc(u64 size, u64 align = 64);
    void* alloc0(u64 size, u64 align = 64) {
        void* p = alloc(size, align);
        if (p) std::memset(p, 0, size);
        return p;
    }

    template <typename T>
    T* alloc_array(u64 n) {
        const u64 align = alignof(T) > 8 ? alignof(T) : 8;
        return static_cast<T*>(alloc(n * sizeof(T), align));
    }
    template <typename T>
    T* alloc_obj() {
        return static_cast<T*>(alloc(sizeof(T), alignof(T)));
    }

    u64 used() const { return off_; }
    u64 capacity() const { return cap_; }
    u64 remaining() const { return cap_ - off_; }
    u64 peak() const { return peak_; }
    u64 committed() const { return committed_; }
    bool owns(const void* p) const {
        const u8* b = static_cast<const u8*>(p);
        return base_ && b >= base_ && b < base_ + cap_;
    }
    f64 usage_pct() const { return cap_ ? (100.0 * f64(off_) / f64(cap_)) : 0.0; }

    // Rewind to a previously recorded mark (used between phases).
    void rewind(u64 mark) {
        if (mark <= off_) off_ = mark;
    }
    void reset() { off_ = 0; }

  private:
    u8* base_ = nullptr;
    u64 cap_ = 0;
    u64 off_ = 0;
    u64 peak_ = 0;
    u64 committed_ = 0;   // bytes of the reservation actually committed (lazy)
};

}  // namespace moksha

#endif  // MOKSHA_CORE_ARENA_H
