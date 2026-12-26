// What depends on the CPU: vector instructions and a few others.
#pragma once
#include <atomic>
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

// Cheap. The length of a tick depends on the computer.
inline uint64_t ticks() {
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}

// Waits until another core changes a, which was v, or for a moment. The core has nothing to do meanwhile: it draws half a
// watt instead of the four of a loop that looks again and again, and goes on as soon (both measured on an M4).
template <class T> inline void doze(const std::atomic<T>& a, T v) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8);
    T x;
    if constexpr (sizeof(T) == 8)
        __asm__ volatile("ldaxr %0, %1" : "=r"(x) : "Q"(a) : "memory");
    else
        __asm__ volatile("ldaxr %w0, %1" : "=r"(x) : "Q"(a) : "memory");
    if (x == v)
        __asm__ volatile("wfe" : : : "memory");
    else
        __asm__ volatile("clrex");
}

// How long a thread waits like that for others, before it lets the system put it to sleep, which costs more than a moment.
class Moment {
public:
    bool over() {
        const uint64_t t = ticks();
        if (!end) {
            uint64_t second;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(second));
            end = t + second / 1000000 * MICROSECONDS;
        }
        return t >= end;
    }

private:
    static constexpr uint64_t MICROSECONDS = 50;
    uint64_t end = 0;
};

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

template <class T> inline void doze(const std::atomic<T>&, T) { _mm_pause(); }

class Moment {
public:
    bool over() { return ++turns > 20000; }

private:
    int turns = 0;
};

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
