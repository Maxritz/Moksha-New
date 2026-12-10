// MOKSHA — Windows x86-64 PAL: VirtualAlloc, ReadFile-with-OVERLAPPED pread,
// section mapping, GlobalMemoryStatusEx.
#ifdef _WIN32

#include "pal/pal.h"

#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>

#include <psapi.h>  // after windows.h: it relies on WINBOOL/DWORD from there

#include <cstring>

namespace moksha::pal {
namespace {
HANDLE handle_of(int fd) {
    return reinterpret_cast<HANDLE>(_get_osfhandle(fd));
}
}  // namespace

void* vm_reserve(u64 bytes) {
    if (!bytes) return nullptr;
    // Reserve address space only; pages are committed lazily by vm_commit()
    // (called from Arena::alloc as the bump pointer advances). This keeps RSS
    // proportional to what is actually used, not to the reservation size.
    return VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE, PAGE_NOACCESS);
}

bool vm_commit(void* p, u64 bytes) {
    if (!p || !bytes) return false;
    void* q = VirtualAlloc(p, static_cast<SIZE_T>(bytes), MEM_COMMIT, PAGE_READWRITE);
    return q == p;
}

void vm_release(void* p, u64 bytes) {
    (void)bytes;
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}

u64 vm_page_size() {
    static u64 cached = 0;
    if (!cached) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        cached = si.dwPageSize ? si.dwPageSize : 4096u;
    }
    return cached;
}

u64 vm_round_up(u64 bytes) {
    const u64 ps = vm_page_size();
    return (bytes + ps - 1) / ps * ps;
}

int open_ro(const char* path) {
    return _open(path, _O_RDONLY | _O_BINARY);
}

void close_fd(int fd) {
    if (fd >= 0) _close(fd);
}

u64 file_size(int fd) {
    if (fd < 0) return 0;
    struct _stat64 st;
    if (_fstat64(fd, &st) != 0) return 0;
    return static_cast<u64>(st.st_size);
}

void* file_map_ro(int fd, u64 bytes) {
    if (fd < 0 || !bytes) return nullptr;
    HANDLE h = handle_of(fd);
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) return nullptr;
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);  // the view keeps the section alive
    return p;
}

void file_unmap(void* p, u64 bytes) {
    (void)bytes;
    if (p) UnmapViewOfFile(p);
}

i64 pread_exact(int fd, void* buf, u64 len, u64 off) {
    HANDLE h = handle_of(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    u8* dst = static_cast<u8*>(buf);
    u64 done = 0;
    while (done < len) {
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof(ov));
        const u64 at = off + done;
        ov.Offset = static_cast<DWORD>(at & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(at >> 32);
        DWORD got = 0;
        const DWORD want = static_cast<DWORD>(len - done > 0x7FFFFFFFull
                                                  ? 0x7FFFFFFFull
                                                  : (len - done));
        if (!ReadFile(h, dst + done, want, &got, &ov)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            return -1;
        }
        if (got == 0) break;  // EOF
        done += got;
    }
    return static_cast<i64>(done);
}

int open_ro_async(const char* path) {
    if (!path) return -1;
    // Ask the OS for one handle that accepts several reads at once.
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
    if (fd < 0) {
        CloseHandle(h);
        return -1;
    }
    return fd;
}

int open_ro_direct(const char* path) {
    if (!path) return -1;
    // FILE_FLAG_NO_BUFFERING takes the file cache out of the path: the read goes
    // to the device, so the counters describe the drive and not RAM. It needs
    // sector-aligned offsets, lengths and buffers, which the store arranges.
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS |
                               FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
    if (fd < 0) {
        CloseHandle(h);
        return -1;
    }
    return fd;
}

u64 direct_align() {
    // GetDiskFreeSpaceA's second field is the sectors-per-cluster size agreed by
    // the driver; 4096 is what both NVMe and the cache manager use here, and a
    // larger alignment is still a multiple of the sector size, so it is safe.
    return 4096;
}

i64 pread_exact_async(int fd, void* buf, u64 len, u64 off) {
    HANDLE h = handle_of(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    u8* dst = static_cast<u8*>(buf);
    u64 done = 0;
    while (done < len) {
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof(ov));
        const u64 at = off + done;
        ov.Offset = static_cast<DWORD>(at & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(at >> 32);
        // One event per chunk, not one per handle: several of these reads are in
        // flight at the same time, so a shared event would signal a completion
        // that belongs to another read.
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ov.hEvent) return done ? static_cast<i64>(done) : -1;
        DWORD got = 0;
        const DWORD want = static_cast<DWORD>(len - done > 0x7FFFFFFFull
                                                  ? 0x7FFFFFFFull
                                                  : (len - done));
        BOOL ok = ReadFile(h, dst + done, want, &got, &ov);
        DWORD err = ok ? 0 : GetLastError();
        if (!ok && err == ERROR_IO_PENDING) {
            if (WaitForSingleObject(ov.hEvent, INFINITE) == WAIT_OBJECT_0)
                ok = GetOverlappedResult(h, &ov, &got, FALSE);
            err = ok ? 0 : GetLastError();
        }
        CloseHandle(ov.hEvent);
        if (!ok) {
            if (err == ERROR_HANDLE_EOF) break;
            return done ? static_cast<i64>(done) : -1;
        }
        if (got == 0) break;  // EOF
        done += got;
    }
    return static_cast<i64>(done);
}

void advise_willneed(int fd, u64 off, u64 len) {
    // File-backed willneed has no portable Windows equivalent; the read-only
    // mapping is demand-paged and warmed via advise_willneed_map on the view.
    (void)fd;
    (void)off;
    (void)len;
}

void advise_willneed_map(void* addr, u64 len) {
    if (!addr || !len) return;
    if (std::getenv("MOKSHA_NO_ADVISE")) return;
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0602
    WIN32_MEMORY_RANGE_ENTRY entry;
    entry.VirtualAddress = addr;
    entry.NumberOfBytes = static_cast<SIZE_T>(len);
    (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#else
    (void)addr;
    (void)len;
#endif
}

void advise_dontneed(void* addr, u64 len) {
    // Read-only file views cannot be discarded portably; for committed arena
    // pages under memory pressure, use DiscardVirtualMemory (Win8+).
    if (!addr || !len) return;
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0602
    (void)DiscardVirtualMemory(addr, static_cast<SIZE_T>(len));
#else
    (void)addr;
    (void)len;
#endif
}

bool advise_supported() { return true; }

u64 mem_total_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    return static_cast<u64>(ms.ullTotalPhys);
}

namespace {
bool process_memory(PROCESS_MEMORY_COUNTERS& pmc) {
    pmc = {};
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) != 0;
}
}  // namespace

// Working set, not private bytes: mapped model pages that are still resident
// count either way, which is the point -- they are RAM whether or not the arena
// allocated them. WorkingSetSize is what is held now, PeakWorkingSetSize the
// high-water mark.
u64 rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc;
    return process_memory(pmc) ? static_cast<u64>(pmc.WorkingSetSize) : 0;
}

u64 peak_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc;
    return process_memory(pmc) ? static_cast<u64>(pmc.PeakWorkingSetSize) : 0;
}

u64 mem_available_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return 0;
    return static_cast<u64>(ms.ullAvailPhys);
}

void cpu_relax() {
#if defined(_MSC_VER)
    YieldProcessor();
#else
    __builtin_ia32_pause();
#endif
}

void sleep_us(u32 us) {
    Sleep((us + 999u) / 1000u);
}

}  // namespace moksha::pal

#endif  // _WIN32
