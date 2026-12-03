// MOKSHA — arena implementation over the PAL virtual memory reservation.
#include "core/arena.h"

#include "pal/pal.h"

namespace moksha {

bool Arena::init(u64 bytes) {
    release();
    if (bytes == 0) return false;
    bytes = pal::vm_round_up(bytes);
    void* p = pal::vm_reserve(bytes);
    if (!p) return false;
    if (!pal::vm_commit(p, bytes)) {
        pal::vm_release(p, bytes);
        return false;
    }
    base_ = static_cast<u8*>(p);
    cap_ = bytes;
    off_ = 0;
    peak_ = 0;
    return true;
}

void Arena::release() {
    if (base_) pal::vm_release(base_, cap_);
    base_ = nullptr;
    cap_ = 0;
    off_ = 0;
    peak_ = 0;
}

void* Arena::alloc(u64 size, u64 align) {
    if (size == 0) return nullptr;
    if (align == 0) align = 1;
    const u64 p = (off_ + align - 1) & ~(align - 1);
    if (p + size > cap_) return nullptr;
    off_ = p + size;
    if (off_ > peak_) peak_ = off_;
    return base_ + p;
}

}  // namespace moksha
