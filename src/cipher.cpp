// Uses instructions that not every CPU has. usable() and fast() look first.
#include "cipher.hpp"
#include "sha.hpp"
#include "unroll.hpp"
#include "port.hpp"
#include <random>
#if defined(__x86_64__)
#include <cpuid.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
namespace zd {
namespace {
enum Feature { AES = 3, SHA = 6 };

bool has(Feature f) {
#if defined(__x86_64__)
    unsigned a, b, c = 0, d;
    return f == AES && __get_cpuid(1, &a, &b, &c, &d) && c >> 25 & 1;
#elif defined(__linux__)
    return getauxval(AT_HWCAP) >> f & 1;
#else
    return f >= 0;
#endif
}

// Rounds of AES: nine turns, then the last one.
#if defined(__x86_64__)
inline __m128i turn(__m128i b, __m128i k) { return _mm_aesenc_si128(_mm_xor_si128(b, k), _mm_setzero_si128()); }

inline __m128i last(__m128i b, __m128i k, __m128i end) { return _mm_aesenclast_si128(_mm_xor_si128(b, k), end); }
#else
inline uint8x16_t turn(uint8x16_t b, uint8x16_t k) { return vaesmcq_u8(vaeseq_u8(b, k)); }

inline uint8x16_t last(uint8x16_t b, uint8x16_t k, uint8x16_t end) { return veorq_u8(vaeseq_u8(b, k), end); }
#endif
} // namespace

Cipher::Cipher() {
    std::random_device r;
    for (auto& k : key)
        for (int i = 0; i < 16; i += 4) {
            const uint32_t v = uint32_t(r());
            for (int j = 0; j < 4; j++) k[i + j] = uint8_t(v >> (8 * j));
        }
}

bool Cipher::usable() { return has(AES); }

void Cipher::apply(uint64_t number, uint64_t at, const uint8_t* in, uint8_t* out, size_t n) const {
    uint8x16_t k[11];
    for (int i = 0; i < 11; i++) k[i] = vld1q_u8(key[i]);
    uint64x2_t c = vcombine_u64(vcreate_u64(at / 16), vcreate_u64(number));
    const uint64x2_t one = vcombine_u64(vcreate_u64(1), vcreate_u64(0));
    const auto run = [&]<int N>() {
        uint8x16_t b[N];
        UNROLL
        for (int j = 0; j < N; j++) {
            b[j] = vreinterpretq_u8_u64(c);
            c = vaddq_u64(c, one);
        }
        for (int i = 0; i < 9; i++) {
            const uint8x16_t r = k[i];
            UNROLL
            for (int j = 0; j < N; j++) b[j] = turn(b[j], r);
        }
        UNROLL
        for (int j = 0; j < N; j++) vst1q_u8(out + 16 * j, veorq_u8(vld1q_u8(in + 16 * j), last(b[j], k[9], k[10])));
        in += 16 * N;
        out += 16 * N;
        n -= 16 * N;
    };
    while (n >= 128) run.template operator()<8>();
    while (n) run.template operator()<1>();
}

#if defined(__x86_64__)
bool Sha::fast(const uint8_t*, size_t) { return false; }
#else
bool Sha::fast(const uint8_t* p, size_t n) {
    static const bool on = has(SHA);
    if (!on) return false;
    uint32x4_t a = vld1q_u32(h), e = vld1q_u32(h + 4);
    for (; n; n--, p += 64) {
        uint32x4_t w[4];
        for (int i = 0; i < 4; i++) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
        const uint32x4_t a0 = a, e0 = e;
        for (int i = 0; i < 16; i++) {
            const uint32x4_t x = vaddq_u32(w[0], vld1q_u32(K + 4 * i)), t = a;
            a = vsha256hq_u32(a, e, x);
            e = vsha256h2q_u32(e, t, x);
            const uint32x4_t y = vsha256su1q_u32(vsha256su0q_u32(w[0], w[1]), w[2], w[3]);
            w[0] = w[1];
            w[1] = w[2];
            w[2] = w[3];
            w[3] = y;
        }
        a = vaddq_u32(a, a0);
        e = vaddq_u32(e, e0);
    }
    vst1q_u32(h, a);
    vst1q_u32(h + 4, e);
    return true;
}
#endif
} // namespace zd
