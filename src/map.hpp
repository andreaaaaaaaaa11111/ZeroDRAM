// Memory for large tables and scratch.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace zd {
// Anonymous pages. They take memory only when they are touched.
struct Map {
    uint8_t* p = nullptr;
    size_t n = 0;
    Map() = default;

    explicit Map(size_t bytes) {
        if (!bytes) return;
        const size_t q = size_t(sysconf(_SC_PAGESIZE));
        n = (bytes + q - 1) / q * q;
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        p = static_cast<uint8_t*>(m);
    }

    Map(Map&& o) noexcept : p(o.p), n(o.n) {
        o.p = nullptr;
        o.n = 0;
    }

    Map& operator=(Map&& o) noexcept {
        std::swap(p, o.p);
        std::swap(n, o.n);
        return *this;
    }

    ~Map() {
        if (p) munmap(p, n);
    }

    // Zeros again, without memory.
    void clear() {
        if (p) renew(p, n);
    }

    // The same for a part that has been renewed before as a whole: a mapping of its own. For other parts this is not enough
    // on a Mac: their pages do not belong to the process any more, but macOS keeps them, and even moves them to the disk,
    // until all of the old mapping is gone.
    static void renew(void* at, size_t size) {
        if (mmap(at, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED)
            throw std::bad_alloc();
    }

    // Any pages: the system may take them when it needs memory. They need reuse() before they are written again, and may
    // contain anything until then.
    static void release(void* at, size_t size) {
#ifdef __APPLE__
        const int how = MADV_FREE_REUSABLE;
#else
        const int how = MADV_DONTNEED;
#endif
        if (size && madvise(at, size, how)) throw std::bad_alloc();
    }

    static void reuse([[maybe_unused]] void* at, [[maybe_unused]] size_t size) {
#ifdef __APPLE__
        if (size) madvise(at, size, MADV_FREE_REUSE);
#endif
    }
};
} // namespace zd
