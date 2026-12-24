// Eight vectors of 16 lanes, b bits per lane, packed into b vectors.
#pragma once
#include "port.hpp"
#include <cstdint>

namespace zd {
// The bits of a where the mask has ones, and those of b elsewhere. In loops, compilers make three instructions of
// vbslq_u8 if they know the mask.
inline __attribute__((always_inline)) uint8x16_t choice(uint8x16_t mask, uint8x16_t a, uint8x16_t b) {
#if defined(__aarch64__)
    __asm__("bif %0.16b, %1.16b, %2.16b" : "+w"(a) : "w"(b), "w"(mask));
    return a;
#else
    return vbslq_u8(mask, a, b);
#endif
}

// A b-bit block is b vectors: vector i keeps lane i in its low bits, the spare high bits hold the other lanes. V: one
// vector, or more side by side, each with a block of its own.
template <int B, class V> inline __attribute__((always_inline)) void spread(const V* v, V* o) {
    const V m = same<V>(uint8_t((1 << B) - 1));
    if constexpr (B == 8) {
        for (int i = 0; i < 8; i++) o[i] = v[i];
    } else if constexpr (B == 1) {
        o[0] = vandq_u8(v[0], m);
        o[1] = vandq_u8(vshrq_n_u8(v[0], 1), m);
        o[2] = vandq_u8(vshrq_n_u8(v[0], 2), m);
        o[3] = vandq_u8(vshrq_n_u8(v[0], 3), m);
        o[4] = vandq_u8(vshrq_n_u8(v[0], 4), m);
        o[5] = vandq_u8(vshrq_n_u8(v[0], 5), m);
        o[6] = vandq_u8(vshrq_n_u8(v[0], 6), m);
        o[7] = vshrq_n_u8(v[0], 7);
    } else {
        for (int i = 0; i < B; i++) o[i] = vandq_u8(v[i], m);
        // The spare lanes are split, most significant part first. Each SRI inserts the next part, a final shift aligns.
        if constexpr (B == 7) {
            V x = vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(v[0], v[1], 1), v[2], 2), v[3], 3);
            x = vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(x, v[4], 4), v[5], 5), v[6], 6);
            o[7] = vshrq_n_u8(x, 1);
        } else if constexpr (B == 6)
            for (int k = 0; k < 2; k++)
                o[6 + k] = vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(v[3 * k], v[3 * k + 1], 2), v[3 * k + 2], 4), 2);
        else if constexpr (B == 5) {
            o[5] = vshrq_n_u8(vsriq_n_u8(v[0], v[1], 3), 3);
            o[6] = vshrq_n_u8(vsriq_n_u8(v[2], v[3], 3), 3);
            o[7] = vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(v[4], vshlq_n_u8(v[1], 2), 3), vshlq_n_u8(v[3], 2), 4), 3);
        } else if constexpr (B == 4) {
            for (int i = 0; i < 4; i++) o[4 + i] = vshrq_n_u8(v[i], 4);
        } else if constexpr (B == 3) {
            for (int i = 0; i < 3; i++) o[3 + i] = vandq_u8(vshrq_n_u8(v[i], 3), m);
            o[6] = vshrq_n_u8(vsriq_n_u8(v[0], v[2], 2), 5);
            o[7] = vshrq_n_u8(vsriq_n_u8(v[1], vshlq_n_u8(v[2], 1), 2), 5);
        } else
            for (int i = 0; i < 2; i++) {
                o[2 + i] = vandq_u8(vshrq_n_u8(v[i], 2), m);
                o[4 + i] = vandq_u8(vshrq_n_u8(v[i], 4), m);
                o[6 + i] = vshrq_n_u8(v[i], 6);
            }
    }
}

template <int B> inline void unpack(const uint8_t* p, uint8x16_t* o) {
    uint8x16_t v[B];
    for (int i = 0; i < B; i++) v[i] = vld1q_u8(p + 16 * i);
    spread<B>(v, o);
}

// The inverse.
template <int B> inline void pack(const uint8x16_t* o, uint8_t* p) {
    uint8x16_t v[B];
    for (int i = 0; i < B; i++) v[i] = o[i];
    const auto add = [&](int i, uint8x16_t bits) { v[i] = vorrq_u8(v[i], bits); };
    if constexpr (B == 7) {
        add(0, vshlq_n_u8(vshrq_n_u8(o[7], 6), 7));
        add(1, vshlq_n_u8(vshrq_n_u8(o[7], 5), 7));
        add(2, vshlq_n_u8(vshrq_n_u8(o[7], 4), 7));
        add(3, vshlq_n_u8(vshrq_n_u8(o[7], 3), 7));
        add(4, vshlq_n_u8(vshrq_n_u8(o[7], 2), 7));
        add(5, vshlq_n_u8(vshrq_n_u8(o[7], 1), 7));
        add(6, vshlq_n_u8(o[7], 7));
    } else if constexpr (B == 6) {
        for (int k = 0; k < 2; k++) {
            add(3 * k, vshlq_n_u8(vshrq_n_u8(o[6 + k], 4), 6));
            add(3 * k + 1, vshlq_n_u8(vshrq_n_u8(o[6 + k], 2), 6));
            add(3 * k + 2, vshlq_n_u8(o[6 + k], 6));
        }
    } else if constexpr (B == 5) {
        for (int k = 0; k < 2; k++) {
            add(2 * k, vshlq_n_u8(vshrq_n_u8(o[5 + k], 2), 5));
            add(2 * k + 1, vshlq_n_u8(o[5 + k], 6));
        }
        const uint8x16_t bit = vdupq_n_u8(32);
        add(4, vshlq_n_u8(vshrq_n_u8(o[7], 2), 5));
        add(1, vandq_u8(vshlq_n_u8(o[7], 4), bit));
        add(3, vandq_u8(vshlq_n_u8(o[7], 5), bit));
    } else if constexpr (B == 4) {
        for (int i = 0; i < 4; i++) add(i, vshlq_n_u8(o[4 + i], 4));
    } else if constexpr (B == 3) {
        for (int i = 0; i < 3; i++) add(i, vshlq_n_u8(o[3 + i], 3));
        add(0, vshlq_n_u8(vshrq_n_u8(o[6], 1), 6));
        add(1, vshlq_n_u8(vshrq_n_u8(o[7], 1), 6));
        add(2, vshlq_n_u8(o[6], 7));
        add(2, vandq_u8(vshlq_n_u8(o[7], 6), vdupq_n_u8(64)));
    } else if constexpr (B == 2) {
        for (int i = 0; i < 2; i++) {
            add(i, vshlq_n_u8(o[2 + i], 2));
            add(i, vshlq_n_u8(o[4 + i], 4));
            add(i, vshlq_n_u8(o[6 + i], 6));
        }
    } else if constexpr (B == 1) {
        add(0, vshlq_n_u8(o[1], 1));
        add(0, vshlq_n_u8(o[2], 2));
        add(0, vshlq_n_u8(o[3], 3));
        add(0, vshlq_n_u8(o[4], 4));
        add(0, vshlq_n_u8(o[5], 5));
        add(0, vshlq_n_u8(o[6], 6));
        add(0, vshlq_n_u8(o[7], 7));
    }
    for (int i = 0; i < B; i++) vst1q_u8(p + 16 * i, v[i]);
}

// Calls f<b>().
template <class Fn> inline void width(int b, Fn&& f) {
    switch (b) {
    case 1: f.template operator()<1>(); break;
    case 2: f.template operator()<2>(); break;
    case 3: f.template operator()<3>(); break;
    case 4: f.template operator()<4>(); break;
    case 5: f.template operator()<5>(); break;
    case 6: f.template operator()<6>(); break;
    case 7: f.template operator()<7>(); break;
    default: f.template operator()<8>();
    }
}
} // namespace zd
