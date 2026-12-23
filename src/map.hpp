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
        if (p) release(p, n);
    }

    // The same for some pages.
    static void release(void* at, size_t size) {
        if (mmap(at, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED)
            throw std::bad_alloc();
    }
};
} // namespace zd
