// SHA-256 (FIPS 180-4), with the instructions of the CPU where the compiler may use them.
#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace zd {
class Sha {
public:
    void add(const uint8_t* p, size_t n) {
        total += n;
        if (fill) {
            const size_t k = n < 64 - fill ? n : 64 - fill;
            std::memcpy(rest + fill, p, k);
            fill += k;
            p += k;
            n -= k;
            if (fill < 64) return;
            blocks(rest, 1);
            fill = 0;
        }
        blocks(p, n / 64);
        p += n / 64 * 64;
        n %= 64;
        if (n) std::memcpy(rest, p, n);
        fill = n;
    }

    void end(uint8_t* out) {
        const uint64_t bits = total * 8;
        static constexpr uint8_t pad[64] = {128};
        add(pad, (fill < 56 ? 56 : 120) - fill);
        uint8_t n[8];
        for (int i = 0; i < 8; i++) n[i] = uint8_t(bits >> (56 - 8 * i));
        add(n, 8);
        for (int i = 0; i < 32; i++) out[i] = uint8_t(h[i / 4] >> (24 - 8 * (i % 4)));
    }

private:
    static constexpr uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

    void blocks(const uint8_t* p, size_t n) {
#if defined(__ARM_FEATURE_SHA2)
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
#else
        const auto r = [](uint32_t x, int k) { return x >> k | x << (32 - k); };
        for (; n; n--, p += 64) {
            uint32_t w[64], s[8];
            std::memcpy(s, h, 32);
            for (int i = 0; i < 16; i++)
                w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 |
                       p[4 * i + 3];
            for (int i = 16; i < 64; i++)
                w[i] = w[i - 16] + w[i - 7] + (r(w[i - 15], 7) ^ r(w[i - 15], 18) ^ w[i - 15] >> 3) +
                       (r(w[i - 2], 17) ^ r(w[i - 2], 19) ^ w[i - 2] >> 10);
            for (int i = 0; i < 64; i++) {
                const uint32_t x = s[7] + (r(s[4], 6) ^ r(s[4], 11) ^ r(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) +
                                   K[i] + w[i],
                               y = (r(s[0], 2) ^ r(s[0], 13) ^ r(s[0], 22)) +
                                   ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
                std::memmove(s + 1, s, 28);
                s[4] += x;
                s[0] = x + y;
            }
            for (int i = 0; i < 8; i++) h[i] += s[i];
        }
#endif
    }

    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t rest[64];
    size_t fill = 0;
    uint64_t total = 0;
};
} // namespace zd
