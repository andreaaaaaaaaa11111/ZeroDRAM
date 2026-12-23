// The checksum of a file: SHA-256 (FIPS 180-4).
#pragma once
#include "port.hpp"
#include <algorithm>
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

    bool fast(const uint8_t* p, size_t n); // in cipher.cpp. false: the CPU has no instructions for it

    void blocks(const uint8_t* p, size_t n) {
        if (fast(p, n)) return;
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
    }

    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t rest[64];
    size_t fill = 0;
    uint64_t total = 0;
};

// The one of a weight file. For large models it is the SHA-256 of the header and of the CRC-32C of every mebibyte: many
// CPUs have no instructions for SHA-256, and would need seconds for the whole.
class Seal {
public:
    explicit Seal(bool large) : large(large) {}

    // The bytes in the order of the file, first the header.
    void add(const uint8_t* p, size_t n) {
        if (!large || !at) {
            sha.add(p, n);
            at += n;
            return;
        }
        while (n) {
            const size_t k = std::min(n, PART - at % PART);
            sum = crc32c(p, k, sum);
            at += k;
            p += k;
            n -= k;
            if (at % PART == 0) close();
        }
    }

    void end(uint8_t* out) {
        if (large && at % PART) close();
        sha.end(out);
    }

private:
    static constexpr size_t PART = 1 << 20;

    void close() {
        sha.add(reinterpret_cast<const uint8_t*>(&sum), 4);
        sum = 0;
    }

    bool large;
    Sha sha;
    size_t at = 0;
    uint32_t sum = 0;
};
} // namespace zd
