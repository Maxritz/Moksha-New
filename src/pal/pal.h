// MOKSHA — thin OS platform abstraction layer (PAL).
//
// Deliberately tiny: virtual memory, read-only file mapping, positioned reads,
// page-cache advice and memory pressure. Everything else (queues, scheduling)
// is built in portable C++ on top of this.
#ifndef MOKSHA_PAL_PAL_H
#define MOKSHA_PAL_PAL_H

#include "core/types.h"

namespace moksha::pal {

// Virtual memory -----------------------------------------------------------
// Reserves address space. Returns a page-aligned, readable/writable region of
// `bytes` (rounded up to the page size) or nullptr. Mapping is lazy
// (MAP_NORESERVE): pages commit on first touch.
void* vm_reserve(u64 bytes);
bool vm_commit(void* p, u64 bytes);
void vm_release(void* p, u64 bytes);
u64 vm_page_size();
u64 vm_round_up(u64 bytes);

// Files --------------------------------------------------------------------
int open_ro(const char* path);          // -1 on error, errno set
void close_fd(int fd);
u64 file_size(int fd);
void* file_map_ro(int fd, u64 bytes);   // nullptr on error
void file_unmap(void* p, u64 bytes);

// Positioned read, retried on EINTR/short reads. Returns bytes read, or -1.
// On Windows this runs the read on the caller's synchronous handle, so two
// threads that use it at the same time are serialised by the file object.
i64 pread_exact(int fd, void* buf, u64 len, u64 off);

// A second read-only handle on the same file, for reads that must be in flight
// together. Windows needs FILE_FLAG_OVERLAPPED for that; a CRT (synchronous)
// handle serialises concurrent ReadFile calls, which is exactly what made a
// pool-shared chunked copy slower than one plain read. POSIX pread() already
// allows concurrent reads, so there this is the same kind of descriptor.
// Returns -1 on error; close with close_fd().
int open_ro_async(const char* path);

// Positioned read safe to run concurrently with other reads on an
// open_ro_async() handle. Same contract as pread_exact().
i64 pread_exact_async(int fd, void* buf, u64 len, u64 off);

// Read-only handle that bypasses the page cache (Windows FILE_FLAG_NO_BUFFERING,
// POSIX O_DIRECT), so a read measures the device. The caller must pass a buffer
// and a file offset that are both multiples of the sector size; a read that is
// not aligned fails instead of silently falling back to a cached one. Returns -1
// on error -- close with close_fd(). Concurrent reads on the handle are legal, as
// with open_ro_async().
int open_ro_direct(const char* path);

// Alignment a no-cache read needs on this platform (a multiple of the sector
// size, never smaller than 512).
u64 direct_align();

// Page-cache advice (no-ops where unsupported).
void advise_willneed(int fd, u64 off, u64 len);
void advise_willneed_map(void* addr, u64 len);
void advise_dontneed(void* addr, u64 len);
bool advise_supported();

// Memory pressure ----------------------------------------------------------
u64 mem_total_bytes();
u64 mem_available_bytes();

// Peak resident set size of this process (high-water mark since start), in
// bytes; 0 if the platform cannot report it. This is the OS's view, not an
// arena's self-accounting: it includes mapped model pages that were actually
// touched, KV growth and allocator overhead -- i.e. what the RAM budget the
// whole design depends on actually has to hold.
// Current resident set of the process, in bytes. Read at the end of a run this
// is the footprint the process is actually still holding, as opposed to the
// high-water mark: a paged store returns pages, and only this number shows it.
u64 rss_bytes();

// Peak (high-water mark) resident set, in bytes: everything the run ever had
// resident at once. Identical for resident and paged runs when every page is
// touched, which is why rss_bytes() exists alongside it.
u64 peak_rss_bytes();

// CPU ----------------------------------------------------------------------
void cpu_relax();
void sleep_us(u32 us);

}  // namespace moksha::pal

#endif  // MOKSHA_PAL_PAL_H
