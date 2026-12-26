// The engine is written with the vector instructions of 64-bit ARM. This makes those that it uses from the ones of
// x86-64 CPUs with AVX2: the same numbers, so all results are the same.
#pragma once
#include <cstdint>
#include <cstring>
#include <immintrin.h>

using int8x16_t = __m128i;
using uint8x16_t = __m128i;
using int16x8_t = __m128i;
using uint16x8_t = __m128i;
using int32x4_t = __m128i;
using uint32x4_t = __m128i;
using int64x2_t = __m128i;
using uint64x2_t = __m128i;
using float32x4_t = __m128;
using float16x8_t = __m128i;
// Halves are in the low part of a register.
using int8x8_t = __m128i;
using uint8x8_t = __m128i;
using int16x4_t = __m128i;
using uint16x4_t = __m128i;
using uint32x2_t = __m128i;
using uint64x1_t = __m128i;
using float32x2_t = __m128;
using float16x4_t = __m128i;
using float16_t = _Float16;

struct int8x16x4_t {
    int8x16_t val[4];
};

struct uint32x4x2_t {
    uint32x4_t val[2];
};

struct float32x4x2_t {
    float32x4_t val[2];
};

#define ARM static inline __attribute__((always_inline))
#define ALL16(p) _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))
#define HALF(p) _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))

// Loads and stores.
ARM __m128i vld1q_u8(const uint8_t* p) { return ALL16(p); }
ARM __m128i vld1q_s8(const int8_t* p) { return ALL16(p); }
ARM __m128i vld1q_s16(const int16_t* p) { return ALL16(p); }
ARM __m128i vld1q_s32(const int32_t* p) { return ALL16(p); }
ARM __m128i vld1q_u32(const uint32_t* p) { return ALL16(p); }
ARM __m128 vld1q_f32(const float* p) { return _mm_loadu_ps(p); }
ARM __m128i vld1_u8(const uint8_t* p) { return HALF(p); }
ARM __m128i vld1_s16(const int16_t* p) { return HALF(p); }
ARM __m128i vld1_f16(const float16_t* p) { return HALF(p); }
ARM void vst1_f16(float16_t* p, __m128i v) { _mm_storel_epi64(reinterpret_cast<__m128i*>(p), v); }
ARM __m128i vld1q_dup_s32(const int32_t* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm_set1_epi32(v);
}
ARM __m128 vld1q_dup_f32(const float* p) { return _mm_broadcast_ss(p); }
ARM int8x16x4_t vld1q_s8_x4(const int8_t* p) { return {{ALL16(p), ALL16(p + 16), ALL16(p + 32), ALL16(p + 48)}}; }
ARM void vst1q_u8(uint8_t* p, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
ARM void vst1q_s8(int8_t* p, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
ARM void vst1q_s32(int32_t* p, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
ARM void vst1q_u32(uint32_t* p, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
ARM void vst1q_f32(float* p, __m128 v) { _mm_storeu_ps(p, v); }

// Constants.
ARM __m128i vdupq_n_u8(uint8_t v) { return _mm_set1_epi8(int8_t(v)); }
ARM __m128i vdupq_n_s8(int8_t v) { return _mm_set1_epi8(v); }
ARM __m128i vdupq_n_u16(uint16_t v) { return _mm_set1_epi16(int16_t(v)); }
ARM __m128i vdupq_n_s16(int16_t v) { return _mm_set1_epi16(v); }
ARM __m128i vdupq_n_u32(uint32_t v) { return _mm_set1_epi32(int32_t(v)); }
ARM __m128i vdupq_n_s32(int32_t v) { return _mm_set1_epi32(v); }
ARM __m128 vdupq_n_f32(float v) { return _mm_set1_ps(v); }
ARM __m128i vdup_n_u8(uint8_t v) { return _mm_set1_epi8(int8_t(v)); }
ARM __m128i vcreate_u64(uint64_t v) { return _mm_cvtsi64_si128(int64_t(v)); }

// Halves.
#define SAME(name) \
    ARM __m128i name(__m128i a) { return a; }
#define HIGH(name) \
    ARM __m128i name(__m128i a) { return _mm_unpackhi_epi64(a, a); }
#define JOIN(name) \
    ARM __m128i name(__m128i a, __m128i b) { return _mm_unpacklo_epi64(a, b); }
SAME(vget_low_u8) SAME(vget_low_s16) SAME(vget_low_u16) SAME(vget_low_u32)
HIGH(vget_high_u8) HIGH(vget_high_u16) HIGH(vget_high_u32)
JOIN(vcombine_s8) JOIN(vcombine_s16) JOIN(vcombine_u32) JOIN(vcombine_u64)
ARM __m128 vget_low_f32(__m128 a) { return a; }
ARM __m128 vget_high_f32(__m128 a) { return _mm_movehl_ps(a, a); }
ARM __m128 vcombine_f32(__m128 a, __m128 b) { return _mm_movelh_ps(a, b); }

// Other names for the same bits.
SAME(vreinterpretq_s8_u8) SAME(vreinterpretq_s8_s16) SAME(vreinterpretq_s8_s32) SAME(vreinterpretq_s8_u32)
SAME(vreinterpretq_s16_u8) SAME(vreinterpretq_s16_u16) SAME(vreinterpretq_s16_s32) SAME(vreinterpretq_s32_s16)
SAME(vreinterpretq_s32_s8) SAME(vreinterpretq_s64_s32) SAME(vreinterpretq_u8_s64)
SAME(vreinterpretq_s32_u32) SAME(vreinterpretq_u8_u16) SAME(vreinterpretq_u8_s16) SAME(vreinterpretq_u8_u32) SAME(vreinterpretq_u8_u64)
SAME(vreinterpretq_u8_s8) SAME(vreinterpretq_u8_s32) SAME(vreinterpretq_s32_u8) SAME(vreinterpretq_u16_s16)
SAME(vreinterpretq_u16_u8) SAME(vreinterpretq_u32_s32) SAME(vreinterpretq_u32_u8) SAME(vreinterpret_u32_u8)
SAME(vreinterpret_u8_u32)
ARM __m128i vreinterpretq_s32_f32(__m128 a) { return _mm_castps_si128(a); }
ARM __m128i vreinterpretq_u32_f32(__m128 a) { return _mm_castps_si128(a); }
ARM __m128 vreinterpretq_f32_s32(__m128i a) { return _mm_castsi128_ps(a); }
ARM __m128 vreinterpretq_f32_u32(__m128i a) { return _mm_castsi128_ps(a); }
#undef SAME
#undef HIGH
#undef JOIN

// Operations on two vectors.
#define TWO(name, f) \
    ARM __m128i name(__m128i a, __m128i b) { return f(a, b); }
TWO(vandq_u8, _mm_and_si128) TWO(vandq_s8, _mm_and_si128) TWO(vandq_u16, _mm_and_si128) TWO(vandq_u32, _mm_and_si128)
TWO(vorrq_u8, _mm_or_si128) TWO(vorrq_u16, _mm_or_si128) TWO(vorrq_s32, _mm_or_si128)
TWO(veorq_u8, _mm_xor_si128) TWO(veorq_u32, _mm_xor_si128) TWO(veorq_s32, _mm_xor_si128) TWO(veor_u8, _mm_xor_si128)
TWO(vaddq_u8, _mm_add_epi8) TWO(vaddq_s16, _mm_add_epi16) TWO(vaddq_s32, _mm_add_epi32) TWO(vaddq_u32, _mm_add_epi32)
TWO(vaddq_u64, _mm_add_epi64) TWO(vsubq_u8, _mm_sub_epi8) TWO(vsubq_s16, _mm_sub_epi16) TWO(vsubq_s32, _mm_sub_epi32)
TWO(vqaddq_u8, _mm_adds_epu8) TWO(vqsubq_u8, _mm_subs_epu8) TWO(vminq_u8, _mm_min_epu8) TWO(vceqq_u8, _mm_cmpeq_epi8)
TWO(vcgtq_s8, _mm_cmpgt_epi8) TWO(vcgtq_s16, _mm_cmpgt_epi16) TWO(vminq_s16, _mm_min_epi16) TWO(vmaxq_s16, _mm_max_epi16)
TWO(vqrdmulhq_s16, _mm_mulhrs_epi16) // but not for -32768 times itself
TWO(vqaddq_u16, _mm_adds_epu16) TWO(vminq_u16, _mm_min_epu16) TWO(vpaddq_s16, _mm_hadd_epi16)
TWO(vzip1q_u8, _mm_unpacklo_epi8) TWO(vzip2q_u8, _mm_unpackhi_epi8) TWO(vzip1q_s16, _mm_unpacklo_epi16)
TWO(vzip2q_s16, _mm_unpackhi_epi16) TWO(vzip1q_s32, _mm_unpacklo_epi32) TWO(vzip2q_s32, _mm_unpackhi_epi32)
TWO(vzip1q_s64, _mm_unpacklo_epi64) TWO(vzip2q_s64, _mm_unpackhi_epi64)
#undef TWO
ARM __m128i vmvnq_u8(__m128i a) { return _mm_xor_si128(a, _mm_set1_epi8(-1)); }
ARM __m128i vbicq_u8(__m128i a, __m128i b) { return _mm_andnot_si128(b, a); }
ARM __m128i vtstq_u8(__m128i a, __m128i b) { return vmvnq_u8(_mm_cmpeq_epi8(_mm_and_si128(a, b), _mm_setzero_si128())); }
ARM __m128i vabsq_s8(__m128i a) { return _mm_abs_epi8(a); }
ARM __m128i vabsq_s16(__m128i a) { return _mm_abs_epi16(a); }
ARM __m128i vshlq_n_s16(__m128i a, int n) { return _mm_slli_epi16(a, n); }
ARM __m128i vshrq_n_s16(__m128i a, int n) { return _mm_srai_epi16(a, n); }
ARM int16_t vmaxvq_s16(__m128i a) {
    a = _mm_max_epi16(a, _mm_unpackhi_epi64(a, a));
    a = _mm_max_epi16(a, _mm_shuffle_epi32(a, 1));
    return int16_t(_mm_extract_epi16(_mm_max_epi16(a, _mm_srli_epi32(a, 16)), 0));
}
ARM int16_t vaddvq_s16(__m128i a) {
    a = _mm_madd_epi16(a, _mm_set1_epi16(1));
    a = _mm_add_epi32(a, _mm_unpackhi_epi64(a, a));
    return int16_t(_mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 1))));
}
ARM __m128i vbslq_u8(__m128i m, __m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b));
}
ARM __m128i vmulq_n_s16(__m128i a, int16_t b) { return _mm_mullo_epi16(a, _mm_set1_epi16(b)); }
ARM __m128i vmulq_n_s32(__m128i a, int32_t b) { return _mm_mullo_epi32(a, _mm_set1_epi32(b)); }
ARM __m128i vmlaq_s32(__m128i a, __m128i b, __m128i c) { return _mm_add_epi32(a, _mm_mullo_epi32(b, c)); }
ARM __m128i vmlaq_n_s32(__m128i a, __m128i b, int32_t c) { return vmlaq_s32(a, b, _mm_set1_epi32(c)); }
ARM __m128i vcltq_s32(__m128i a, __m128i b) { return _mm_cmplt_epi32(a, b); }
ARM __m128i vcgtq_u16(__m128i a, __m128i b) {
    const __m128i t = _mm_set1_epi16(INT16_MIN);
    return _mm_cmpgt_epi16(_mm_xor_si128(a, t), _mm_xor_si128(b, t));
}
// Lanes of 8 bits times lanes of 8 bits, four products per sum.
ARM __m128i vdotq_s32(__m128i a, __m128i b, __m128i c) {
    const __m256i p = _mm256_madd_epi16(_mm256_cvtepi8_epi16(b), _mm256_cvtepi8_epi16(c));
    return _mm_add_epi32(a, _mm_hadd_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1)));
}
ARM __m128i vuzp1q_u8(__m128i a, __m128i b) {
    const __m128i m = _mm_set1_epi16(255);
    return _mm_packus_epi16(_mm_and_si128(a, m), _mm_and_si128(b, m));
}
ARM __m128i vuzp1q_s8(__m128i a, __m128i b) { return vuzp1q_u8(a, b); }
ARM __m128i vuzp2q_u8(__m128i a, __m128i b) { return _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8)); }
ARM __m128i vuzp1q_s16(__m128i a, __m128i b) {
    const __m128i m = _mm_set1_epi32(65535);
    return _mm_packus_epi32(_mm_and_si128(a, m), _mm_and_si128(b, m));
}
ARM __m128i vuzp2q_s16(__m128i a, __m128i b) { return _mm_packus_epi32(_mm_srli_epi32(a, 16), _mm_srli_epi32(b, 16)); }
ARM uint32x4x2_t vtrnq_u32(__m128i a, __m128i b) {
    return {{_mm_blend_epi32(a, _mm_slli_epi64(b, 32), 10), _mm_blend_epi32(_mm_srli_epi64(a, 32), b, 10)}};
}
ARM float32x4x2_t vtrnq_f32(__m128 a, __m128 b) {
    const uint32x4x2_t t = vtrnq_u32(_mm_castps_si128(a), _mm_castps_si128(b));
    return {{_mm_castsi128_ps(t.val[0]), _mm_castsi128_ps(t.val[1])}};
}
// Numbers of the lanes below 16.
ARM __m128i vqtbl1q_u8(__m128i a, __m128i i) { return _mm_shuffle_epi8(a, i); }

// Shifts and others with a constant.
template <int N> ARM __m128i arm_left8(__m128i a) {
    return _mm_and_si128(_mm_slli_epi16(a, N), _mm_set1_epi8(int8_t(255 << N)));
}
template <int N> ARM __m128i arm_right8(__m128i a) {
    return _mm_and_si128(_mm_srli_epi16(a, N), _mm_set1_epi8(int8_t(255 >> N)));
}
template <int N> ARM __m128i arm_insert_left8(__m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(a, _mm_set1_epi8(int8_t((1 << N) - 1))), arm_left8<N>(b));
}
template <int N> ARM __m128i arm_insert_right8(__m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(a, _mm_set1_epi8(int8_t(~(255 >> N)))), arm_right8<N>(b));
}
template <int N> ARM __m128i arm_join(__m128i a, __m128i b) { return _mm_alignr_epi8(b, a, N); }
template <int N> ARM __m128i arm_narrow(__m128i a) { // 16 to 8 bits
    const __m128i v = _mm_and_si128(_mm_srli_epi16(a, N), _mm_set1_epi16(255));
    return _mm_packus_epi16(v, v);
}
#define vshlq_n_u8(a, n) arm_left8<n>(a)
#define vshrq_n_u8(a, n) arm_right8<n>(a)
#define vshr_n_u8(a, n) arm_right8<n>(a)
#define vsliq_n_u8(a, b, n) arm_insert_left8<n>(a, b)
#define vsriq_n_u8(a, b, n) arm_insert_right8<n>(a, b)
#define vshlq_n_s16(a, n) _mm_slli_epi16(a, n)
#define vshlq_n_u16(a, n) _mm_slli_epi16(a, n)
#define vshlq_n_s32(a, n) _mm_slli_epi32(a, n)
#define vshrq_n_s32(a, n) _mm_srai_epi32(a, n)
#define vrshrq_n_s16(a, n) _mm_srai_epi16(_mm_add_epi16(a, _mm_set1_epi16(1 << ((n) - 1))), n) // far from the limits
#define vshrn_n_s16(a, n) arm_narrow<n>(a)
#define vshrn_high_n_s16(r, a, n) _mm_unpacklo_epi64(r, arm_narrow<n>(a))
#define vextq_u8(a, b, n) arm_join<n>(a, b)
#define vdupq_lane_u32(a, n) _mm_shuffle_epi32(a, (n) * 0x55)
#define vld1_lane_u32(p, a, n) _mm_insert_epi32(a, int32_t(arm_word(p)), n)
#define vst1_lane_u32(p, a, n) arm_word(p, uint32_t(_mm_extract_epi32(a, n)))
#define vgetq_lane_f32(a, n) _mm_cvtss_f32(_mm_shuffle_ps(a, a, n))
ARM uint32_t arm_word(const uint32_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
ARM void arm_word(uint32_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
// a << n for every lane, up to the limits. n: 0 to 7.
ARM __m128i vqshlq_s8(__m128i a, __m128i n) {
    const __m128i f = _mm_shuffle_epi8(_mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0), n);
    const __m256i p = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(a), _mm256_cvtepu8_epi16(f));
    return _mm_packs_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
}

// Two vectors side by side.
ARM __m256i vandq_u8(__m256i a, __m256i b) { return _mm256_and_si256(a, b); }
ARM __m256i veorq_u8(__m256i a, __m256i b) { return _mm256_xor_si256(a, b); }
template <int N> ARM __m256i arm_left8(__m256i a) {
    return _mm256_and_si256(_mm256_slli_epi16(a, N), _mm256_set1_epi8(int8_t(255 << N)));
}
template <int N> ARM __m256i arm_right8(__m256i a) {
    return _mm256_and_si256(_mm256_srli_epi16(a, N), _mm256_set1_epi8(int8_t(255 >> N)));
}
template <int N> ARM __m256i arm_insert_right8(__m256i a, __m256i b) {
    return _mm256_or_si256(_mm256_and_si256(a, _mm256_set1_epi8(int8_t(~(255 >> N)))), arm_right8<N>(b));
}
template <int N> ARM __m256i arm_join(__m256i a, __m256i b) { return _mm256_alignr_epi8(b, a, N); }
#if defined(__AVX512BW__) // and four
ARM __m512i vandq_u8(__m512i a, __m512i b) { return _mm512_and_si512(a, b); }
template <int N> ARM __m512i arm_left8(__m512i a) {
    return _mm512_and_si512(_mm512_slli_epi16(a, N), _mm512_set1_epi8(int8_t(255 << N)));
}
template <int N> ARM __m512i arm_right8(__m512i a) {
    return _mm512_and_si512(_mm512_srli_epi16(a, N), _mm512_set1_epi8(int8_t(255 >> N)));
}
template <int N> ARM __m512i arm_insert_right8(__m512i a, __m512i b) { // the lower bits from b
    return _mm512_ternarylogic_epi64(_mm512_set1_epi8(int8_t(255 >> N)), _mm512_srli_epi16(b, N), a, 0xca);
}
#endif

// Wider and narrower lanes.
ARM __m128i vmovl_u8(__m128i a) { return _mm_cvtepu8_epi16(a); }
ARM __m128i vmovl_s16(__m128i a) { return _mm_cvtepi16_epi32(a); }
ARM __m128i vmovl_high_s16(__m128i a) { return _mm_cvtepi16_epi32(_mm_unpackhi_epi64(a, a)); }
ARM __m128i vmovn_s16(__m128i a) { return arm_narrow<0>(a); }
ARM __m128i vqmovn_s16(__m128i a) { return _mm_packs_epi16(a, a); }
ARM __m128i vqmovn_s32(__m128i a) { return _mm_packs_epi32(a, a); }
ARM __m128i vqmovun_s16(__m128i a) { return _mm_packus_epi16(a, a); }
ARM __m128i vqmovun_high_s16(__m128i r, __m128i a) { return _mm_unpacklo_epi64(r, _mm_packus_epi16(a, a)); }
ARM __m128i vsubl_u8(__m128i a, __m128i b) { return _mm_sub_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b)); }
ARM __m128i vsubw_s8(__m128i a, __m128i b) { return _mm_sub_epi16(a, _mm_cvtepi8_epi16(b)); }
ARM __m128i vsubl_u16(__m128i a, __m128i b) { return _mm_sub_epi32(_mm_cvtepu16_epi32(a), _mm_cvtepu16_epi32(b)); }
ARM __m128i vsubl_high_u16(__m128i a, __m128i b) {
    return vsubl_u16(_mm_unpackhi_epi64(a, a), _mm_unpackhi_epi64(b, b));
}
ARM __m128i vpaddlq_s8(__m128i a) { return _mm_maddubs_epi16(_mm_set1_epi8(1), a); }
ARM __m128i vpaddlq_s16(__m128i a) { return _mm_madd_epi16(a, _mm_set1_epi16(1)); }
ARM uint32_t vmaxvq_u32(__m128i a) {
    a = _mm_max_epu32(a, _mm_shuffle_epi32(a, 0x4e));
    return uint32_t(_mm_cvtsi128_si32(_mm_max_epu32(a, _mm_shuffle_epi32(a, 0xb1))));
}

// Floating point numbers. A maximum with something that is not a number is not a number.
ARM __m128 vaddq_f32(__m128 a, __m128 b) { return _mm_add_ps(a, b); }
ARM __m128 vsubq_f32(__m128 a, __m128 b) { return _mm_sub_ps(a, b); }
ARM __m128 vmulq_f32(__m128 a, __m128 b) { return _mm_mul_ps(a, b); }
ARM __m128 vdivq_f32(__m128 a, __m128 b) { return _mm_div_ps(a, b); }
ARM __m128 vsqrtq_f32(__m128 a) { return _mm_sqrt_ps(a); }
ARM __m128 vabsq_f32(__m128 a) { return _mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(INT32_MAX))); }
ARM __m128 vnegq_f32(__m128 a) { return _mm_xor_ps(a, _mm_set1_ps(-0.f)); }
ARM __m128 vmaxq_f32(__m128 a, __m128 b) { return _mm_blendv_ps(_mm_max_ps(a, b), a, _mm_cmpunord_ps(a, a)); }
ARM __m128 vminq_f32(__m128 a, __m128 b) { return _mm_blendv_ps(_mm_min_ps(a, b), a, _mm_cmpunord_ps(a, a)); }
ARM __m128 vmulq_n_f32(__m128 a, float b) { return _mm_mul_ps(a, _mm_set1_ps(b)); }
ARM __m128 vfmaq_f32(__m128 a, __m128 b, __m128 c) { return _mm_fmadd_ps(b, c, a); }
ARM __m128 vfmsq_f32(__m128 a, __m128 b, __m128 c) { return _mm_fnmadd_ps(b, c, a); }
ARM __m128 vfmaq_n_f32(__m128 a, __m128 b, float c) { return _mm_fmadd_ps(b, _mm_set1_ps(c), a); }
ARM __m128 vfmsq_n_f32(__m128 a, __m128 b, float c) { return _mm_fnmadd_ps(b, _mm_set1_ps(c), a); }
ARM __m128 vcvtq_f32_s32(__m128i a) { return _mm_cvtepi32_ps(a); }
// Numbers beyond the limits become the limits, and what is not a number 0.
ARM __m128i vcvtnq_s32_f32(__m128 a) {
    const __m128i v = _mm_cvtps_epi32(a), high = _mm_castps_si128(_mm_cmpge_ps(a, _mm_set1_ps(2147483648.f)));
    return _mm_and_si128(_mm_xor_si128(v, high), _mm_castps_si128(_mm_cmpord_ps(a, a)));
}
ARM float vmaxvq_f32(__m128 a) {
    a = vmaxq_f32(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(vmaxq_f32(a, _mm_shuffle_ps(a, a, 1)));
}
ARM float vminvq_f32(__m128 a) {
    a = vminq_f32(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(vminq_f32(a, _mm_shuffle_ps(a, a, 1)));
}
ARM float vaddvq_f32(__m128 a) { // (0+1)+(2+3)
    a = _mm_hadd_ps(a, a);
    return _mm_cvtss_f32(_mm_hadd_ps(a, a));
}
ARM int32_t vaddvq_s32(__m128i a) {
    a = _mm_hadd_epi32(a, a);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(a, a));
}
ARM __m128 vcvt_f32_f16(__m128i a) { return _mm_cvtph_ps(a); }
ARM __m128i vcvt_f16_f32(__m128 a) { return _mm_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT); }
ARM __m128i vdup_n_f16(float16_t v) { return _mm_set1_epi16(__builtin_bit_cast(int16_t, v)); }
ARM __m128i vcombine_f16(__m128i a, __m128i b) { return _mm_unpacklo_epi64(a, b); }
#define vgetq_lane_f16(a, n) __builtin_bit_cast(float16_t, int16_t(_mm_extract_epi16(a, n)))
#undef ALL16
#undef HALF
