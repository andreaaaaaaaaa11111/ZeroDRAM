// The instructions of 64-bit ARM CPUs. On x86-64 the SIMDe library makes them from those of the CPU: the same numbers.
#pragma once
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_acle.h>
#include <arm_neon.h>
#else
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <immintrin.h>
#include <simde/arm/neon.h>
#endif

namespace zd {
#if defined(__aarch64__)
// Does the CPU round to the nearest number, and keep the smallest ones?
inline bool plain_floats() {
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    return !(v & ((3ull << 22) | (1ull << 24) | 3ull));
}

inline void relax() { __asm__ volatile("yield"); }

// Cheap. The length of a tick depends on the computer.
inline uint64_t ticks() {
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}

#if defined(__clang__)
__attribute__((target("crc")))
#else
__attribute__((target("+crc")))
#endif
inline uint32_t crc32c(const uint8_t* p, size_t n) {
    uint32_t c = ~0u;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = __crc32cd(c, v);
    }
    for (; n; n--) c = __crc32cb(c, *p++);
    return ~c;
}
#else
inline bool plain_floats() { return !(_mm_getcsr() & 0xe040); }

inline void relax() { _mm_pause(); }

inline uint64_t ticks() { return __rdtsc(); }

inline uint32_t crc32c(const uint8_t* p, size_t n) {
    uint64_t c = ~0u;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
    }
    for (; n; n--) c = _mm_crc32_u8(uint32_t(c), *p++);
    return ~uint32_t(c);
}
#endif
} // namespace zd
