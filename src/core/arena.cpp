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
    committed_ = bytes;
    return true;
}

void Arena::release() {
    if (base_) pal::vm_release(base_, cap_);
    base_ = nullptr;
    cap_ = 0;
    off_ = 0;
    peak_ = 0;
    committed_ = 0;
}

void* Arena::alloc(u64 size, u64 align) {
    if (size == 0) return nullptr;
    if (align == 0) align = 1;
    const u64 p = (off_ + align - 1) & ~(align - 1);
    if (p + size > cap_) return nullptr;
    // Commit only the pages the bump pointer would now span (lazy, page
    // granularity). On Linux this is a cheap madvise; on Windows it is a real
    // MEM_COMMIT, so RSS tracks used bytes instead of the full reservation.
    const u64 ps = pal::vm_page_size();
    const u64 new_off = p + size;
    const u64 want = (new_off + ps - 1) / ps * ps;
    if (want > committed_) {
        if (!pal::vm_commit(base_ + committed_, want - committed_)) return nullptr;
        committed_ = want;
    }
    off_ = new_off;
    if (off_ > peak_) peak_ = off_;
    return base_ + p;
}

}  // namespace moksha
