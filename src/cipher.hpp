// AES-128 in counter mode for conversations in a temporary file. Eleven random round keys, which exist only in memory.
#pragma once
#include <cstddef>
#include <cstdint>

namespace zd {
struct Cipher {
    alignas(16) uint8_t key[11][16];
    Cipher();
    static bool usable(); // the CPU has AES instructions
    // out = in xor stream(number, at/16, at/16+1, ..). at and n are multiples of 16. No pair of number and place may be
    // used twice.
    void apply(uint64_t number, uint64_t at, const uint8_t* in, uint8_t* out, size_t n) const;
};
} // namespace zd
