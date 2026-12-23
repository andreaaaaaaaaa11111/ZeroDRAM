#include "cipher.hpp"
#include <arm_neon.h>
#include <random>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
namespace zd {
Cipher::Cipher() {
    std::random_device r;
    for (auto& k : key)
        for (int i = 0; i < 16; i += 4) {
            const uint32_t v = uint32_t(r());
            for (int j = 0; j < 4; j++) k[i + j] = uint8_t(v >> (8 * j));
        }
}

bool Cipher::usable() {
#if defined(__linux__)
    return getauxval(AT_HWCAP) >> 3 & 1;
#else
    return true;
#endif
}

void Cipher::apply(uint64_t number, uint64_t at, const uint8_t* in, uint8_t* out, size_t n) const {
    uint8x16_t k[11];
    for (int i = 0; i < 11; i++) k[i] = vld1q_u8(key[i]);
    uint64x2_t c = vcombine_u64(vcreate_u64(at / 16), vcreate_u64(number));
    const uint64x2_t one = vcombine_u64(vcreate_u64(1), vcreate_u64(0));
    const auto run = [&]<int N>() {
        uint8x16_t b[N];
#pragma clang loop unroll(full)
        for (int j = 0; j < N; j++) {
            b[j] = vreinterpretq_u8_u64(c);
            c = vaddq_u64(c, one);
        }
        for (int i = 0; i < 9; i++) {
            const uint8x16_t r = k[i];
#pragma clang loop unroll(full)
            for (int j = 0; j < N; j++) b[j] = vaesmcq_u8(vaeseq_u8(b[j], r));
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < N; j++)
            vst1q_u8(out + 16 * j, veorq_u8(vld1q_u8(in + 16 * j), veorq_u8(vaeseq_u8(b[j], k[9]), k[10])));
        in += 16 * N;
        out += 16 * N;
        n -= 16 * N;
    };
    while (n >= 128) run.template operator()<8>();
    while (n) run.template operator()<1>();
}
} // namespace zd
