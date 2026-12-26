// Weights that a model was trained with in 4 bits (MXFP4), exactly as they are.
//
// A weight is one of 0 1 2 3 4 6 8 12, with a sign, times a power of two that 32 inputs of a column share. A panel holds 32
// columns. Its inputs come in sections of 32: first the exponents of the columns above the smallest one of each, 4 bits
// each, then 8 blocks of 4 inputs x 32 columns, 64 bytes each. In both the low halves of 16 bytes are 4 columns, and the
// high halves the next 4. So a weight takes 4.125 bits, and what the scale of a column stands for is half of its smallest
// power of two.
#pragma once
#include "kernels.hpp"

namespace zd {
struct Fours {
    static constexpr int INPUTS = 32, BLOCKS = INPUTS / 4, FRONT = 16, BYTES = FRONT + BLOCKS * 64; // of a section
    static constexpr int SHIFT = 10;     // largest exponent
    static constexpr int WHOLE = 21900;  // most that the powers of two of a column can add up to, so that sums have 32 bits
};

// These do for such a tree what the functions of kernels.hpp do for the others.
void fours_dot(const Tree&, int panel, int rows, const Row*, int32_t* acc);
int fours_unfold(const Tree&, int panel, int8_t* first, int32_t* sum, uint16_t* list, int8_t* second);
void fours_rows(const Tree&, int panel, int column, int count, int16_t* out);
bool fours_check(const Tree&, int panel, int64_t from, int64_t to);
} // namespace zd
