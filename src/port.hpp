// What depends on the CPU: vector instructions and a few others.
#pragma once
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_acle.h>
#include <arm_neon.h>
#else
#include "x86.hpp"
#endif

namespace zd {
#if defined(__aarch64__)
template <class V> inline V same(uint8_t x) { return vdupq_n_u8(x); }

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

// before: of the bytes before these.
#if defined(__clang__)
__attribute__((target("crc")))
#else
__attribute__((target("+crc")))
#endif
inline uint32_t crc32c(const uint8_t* p, size_t n, uint32_t before = 0) {
    uint32_t c = ~before;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = __crc32cd(c, v);
    }
    for (; n; n--) c = __crc32cb(c, *p++);
    return ~c;
}
#else
template <class V> inline __attribute__((always_inline)) V same(uint8_t x) {
#if defined(__AVX512BW__)
    if constexpr (sizeof(V) == 64) return _mm512_set1_epi8(int8_t(x));
#endif
    if constexpr (sizeof(V) == 32)
        return _mm256_set1_epi8(int8_t(x));
    else if constexpr (sizeof(V) == 16)
        return vdupq_n_u8(x);
}

inline bool plain_floats() { return !(_mm_getcsr() & 0xe040); }

inline void relax() { _mm_pause(); }

inline uint64_t ticks() { return __rdtsc(); }

// before: of the bytes before these.
inline uint32_t crc32c(const uint8_t* p, size_t n, uint32_t before = 0) {
    uint64_t c = ~before;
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
