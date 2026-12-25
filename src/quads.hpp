// Attention over keys and values in bytes that lie together for groups of four tokens. A product then takes four numbers of
// a token, or the same number of four tokens, so nothing has to be turned around first. All sums are exact.
#pragma once
#include "port.hpp"
#include <cstdint>
#include <cstring>

namespace zd {
// Where the d-th number of token t is in a group, t < 4.
inline int key_place(int d, int t) { return d / 4 * 16 + t * 4 + d % 4; }
inline int value_place(int d, int t) { return d * 4 + t; }

inline void place_key(const int8_t* x, int dims, int8_t* group, int t) {
    for (int d = 0; d < dims; d += 4) std::memcpy(group + key_place(d, t), x + d, 4);
}
inline void place_value(const int8_t* x, int dims, int8_t* group, int t) {
    for (int d = 0; d < dims; d++) group[value_place(d, t)] = x[d];
}

// The products of N queries [N][dims] with the keys of four tokens: [N][4]. dims: a multiple of 16.
template <int N> inline void quad_scores(const int8_t* key, const int8_t* query, int dims, int32_t* o) {
#ifdef __aarch64__
    int32x4_t s[N], u[N];
    for (int j = 0; j < N; j++) s[j] = u[j] = vdupq_n_s32(0);
    for (int d = 0; d < dims; d += 16, key += 64) {
        const int8x16_t k0 = vld1q_s8(key), k1 = vld1q_s8(key + 16), k2 = vld1q_s8(key + 32), k3 = vld1q_s8(key + 48);
        UNROLL
        for (int j = 0; j < N; j++) {
            const int8x16_t q = vld1q_s8(query + j * dims + d);
            s[j] = vdotq_laneq_s32(vdotq_laneq_s32(s[j], k0, q, 0), k1, q, 1);
            u[j] = vdotq_laneq_s32(vdotq_laneq_s32(u[j], k2, q, 2), k3, q, 3);
        }
    }
    for (int j = 0; j < N; j++) vst1q_s32(o + 4 * j, vaddq_s32(s[j], u[j]));
#else
    for (int j = 0; j < N; j++) {
        __m256i s = _mm256_setzero_si256();
        for (int d = 0; d < dims; d += 4) {
            int32_t four;
            std::memcpy(&four, query + j * dims + d, 4);
            const __m256i q = _mm256_cvtepi8_epi16(_mm_set1_epi32(four)),
                          k = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(key + d * 4)));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(q, k));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o + 4 * j),
                         _mm_hadd_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
    }
#endif
}

inline void quad_scores(const int8_t* key, const int8_t* query, int heads, int dims, int32_t* o) {
    for (; heads >= 8; heads -= 8, query += 8 * dims, o += 32) quad_scores<8>(key, query, dims, o);
    for (; heads >= 4; heads -= 4, query += 4 * dims, o += 16) quad_scores<4>(key, query, dims, o);
    for (; heads > 0; heads--, query += dims, o += 4) quad_scores<1>(key, query, dims, o);
}

// Some groups of values with their weights, from 0 to 32767.
struct QuadWeights {
#ifdef __aarch64__
    int32_t low, high; // four bytes each: the weight is low + 256 * high
#else
    int64_t all; // four numbers of 16 bits
#endif

    explicit QuadWeights(const int32_t* w) {
#ifdef __aarch64__
        int8_t a[4], b[4];
        for (int t = 0; t < 4; t++) {
            const int h = (w[t] + 128) >> 8;
            b[t] = int8_t(h > 127 ? 127 : h);
            a[t] = int8_t(w[t] - b[t] * 256 > 127 ? 127 : w[t] - b[t] * 256);
        }
        std::memcpy(&low, a, 4);
        std::memcpy(&high, b, 4);
#else
        int16_t a[4];
        for (int t = 0; t < 4; t++) a[t] = int16_t(w[t]);
        std::memcpy(&all, a, 8);
#endif
    }

    // What the two bytes cannot hold.
    static int32_t rest([[maybe_unused]] int32_t w) {
#ifdef __aarch64__
        return w > 127 * 257 ? w - 127 * 257 : 0;
#else
        return 0;
#endif
    }
};

// The sums of the values from `from` to from + 32, times their weights.
inline void quad_sums(const int8_t* const* value, const QuadWeights* w, int groups, int from, int32_t* o) {
#ifdef __aarch64__
    int32x4_t s[8], u[8];
    for (int k = 0; k < 8; k++) s[k] = u[k] = vdupq_n_s32(0);
    for (int i = 0; i < groups; i++) {
        const int8_t* x = value[i] + from * 4;
        const int8x16_t a = vreinterpretq_s8_s32(vld1q_dup_s32(&w[i].low)), b = vreinterpretq_s8_s32(vld1q_dup_s32(&w[i].high));
        UNROLL
        for (int k = 0; k < 8; k++) {
            const int8x16_t v = vld1q_s8(x + 16 * k);
            s[k] = vdotq_s32(s[k], v, a);
            u[k] = vdotq_s32(u[k], v, b);
        }
    }
    for (int k = 0; k < 8; k++) vst1q_s32(o + 4 * k, vaddq_s32(s[k], vshlq_n_s32(u[k], 8)));
#else
    __m256i s[8];
    for (auto& v : s) v = _mm256_setzero_si256();
    for (int i = 0; i < groups; i++) {
        const int8_t* x = value[i] + from * 4;
        const __m256i a = _mm256_set1_epi64x(w[i].all);
        for (int k = 0; k < 8; k++)
            s[k] = _mm256_add_epi32(
                s[k], _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16 * k))), a));
    }
    for (int k = 0; k < 8; k++)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o + 4 * k),
                         _mm_hadd_epi32(_mm256_castsi256_si128(s[k]), _mm256_extracti128_si256(s[k], 1)));
#endif
}
} // namespace zd
