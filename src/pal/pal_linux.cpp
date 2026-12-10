// MOKSHA — Linux / Android PAL: mmap, read-only mapping, pread, fadvise.
#ifdef __linux__

#include "pal/pal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace moksha::pal {

void* vm_reserve(u64 bytes) {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}

bool vm_commit(void* p, u64 bytes) {
    if (!p || bytes == 0) return false;
    // Pages are already writable; touch-preventing is left to the OS. mlock is
    // not used: the arena must stay evictable on a <16 GB machine.
    (void)::madvise(p, static_cast<size_t>(bytes), MADV_HUGEPAGE);
    return true;
}

void vm_release(void* p, u64 bytes) {
    if (p && bytes) ::munmap(p, static_cast<size_t>(bytes));
}

u64 vm_page_size() {
    static u64 cached = 0;
    if (cached == 0) {
        long ps = ::sysconf(_SC_PAGESIZE);
        cached = ps > 0 ? static_cast<u64>(ps) : 4096u;
    }
    return cached;
}

u64 vm_round_up(u64 bytes) {
    const u64 ps = vm_page_size();
    return (bytes + ps - 1) / ps * ps;
}

int open_ro(const char* path) {
    return ::open(path, O_RDONLY | O_CLOEXEC);
}

void close_fd(int fd) {
    if (fd >= 0) ::close(fd);
}

u64 file_size(int fd) {
    struct stat st;
    if (fd < 0 || ::fstat(fd, &st) != 0) return 0;
    return static_cast<u64>(st.st_size);
}

void* file_map_ro(int fd, u64 bytes) {
    if (fd < 0 || bytes == 0) return nullptr;
    // MAP_POPULATE is intentionally avoided: experts are demand-paged.
    void* p = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) return nullptr;
    // Real fix for dense decode: the whole model is streamed sequentially every
    // token. MADV_SEQUENTIAL enables aggressive readahead; MADV_HUGEPAGE backs
    // the 4.9 GB mapping with 2 MB pages (2.4k TLB entries vs 1.2M at 4 KB).
    (void)::madvise(p, static_cast<size_t>(bytes), MADV_SEQUENTIAL | MADV_HUGEPAGE);
    return p;
}

void file_unmap(void* p, u64 bytes) {
    if (p && bytes) ::munmap(p, static_cast<size_t>(bytes));
}

i64 pread_exact(int fd, void* buf, u64 len, u64 off) {
    u8* dst = static_cast<u8*>(buf);
    u64 done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;  // EOF: short file
        done += static_cast<u64>(n);
    }
    return static_cast<i64>(done);
}

void advise_willneed(int fd, u64 off, u64 len) {
    if (fd < 0 || len == 0) return;
    (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(len),
                          POSIX_FADV_WILLNEED);
}

// On POSIX pread() already allows two threads to read one descriptor at the
// same time, so the "async" handle is a second read-only descriptor and the
// read is the plain one.
int open_ro_async(const char* path) { return open_ro(path); }

int open_ro_direct(const char* path) {
    if (!path) return -1;
    int fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) fd = ::open(path, O_RDONLY | O_CLOEXEC);  // no O_DIRECT: cached reads
    return fd;
}

u64 direct_align() { return 4096; }

i64 pread_exact_async(int fd, void* buf, u64 len, u64 off) {
    return pread_exact(fd, buf, len, off);
}

void advise_willneed_map(void* addr, u64 len) {
    if (!addr || !len) return;
    (void)::madvise(addr, static_cast<size_t>(len), MADV_WILLNEED);
}

void advise_dontneed(void* addr, u64 len) {
    if (!addr || !len) return;
    (void)::madvise(addr, static_cast<size_t>(len), MADV_DONTNEED);
}

bool advise_supported() { return true; }

u64 mem_total_bytes() {
    FILE* f = ::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    u64 kb = 0;
    while (::fgets(line, sizeof(line), f)) {
        if (::strncmp(line, "MemTotal:", 9) == 0) {
            ::sscanf(line + 9, "%llu", reinterpret_cast<unsigned long long*>(&kb));
            break;
        }
    }
    ::fclose(f);
    return kb * 1024ull;
}

u64 mem_available_bytes() {
    FILE* f = ::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    u64 kb = 0;
    while (::fgets(line, sizeof(line), f)) {
        if (::strncmp(line, "MemAvailable:", 13) == 0) {
            ::sscanf(line + 13, "%llu", reinterpret_cast<unsigned long long*>(&kb));
            break;
        }
    }
    ::fclose(f);
    return kb * 1024ull;
}

namespace {
// One "Key: <n> kB" line from /proc/self/status, in bytes; 0 if absent.
u64 proc_status_bytes(const char* key) {
    FILE* f = ::fopen("/proc/self/status", "r");
    if (!f) return 0;
    const size_t klen = ::strlen(key);
    char line[256];
    u64 kb = 0;
    while (::fgets(line, sizeof(line), f)) {
        if (::strncmp(line, key, klen) == 0) {
            ::sscanf(line + klen, "%llu", reinterpret_cast<unsigned long long*>(&kb));
            break;
        }
    }
    ::fclose(f);
    return kb * 1024ull;
}
}  // namespace

// VmRSS is what is resident right now, VmHWM the high-water mark.
u64 rss_bytes() { return proc_status_bytes("VmRSS:"); }
u64 peak_rss_bytes() { return proc_status_bytes("VmHWM:"); }

void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

void sleep_us(u32 us) {
    struct timespec ts;
    ts.tv_sec = us / 1000000u;
    ts.tv_nsec = static_cast<long>(us % 1000000u) * 1000L;
    ::nanosleep(&ts, nullptr);
}

}  // namespace moksha::pal

#endif  // __linux__
