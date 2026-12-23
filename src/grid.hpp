// The weights of large models (files of kind 2).
//
// A panel holds 32 columns. Its inputs come in sections of up to 1,024, a section consists of blocks of 4 inputs x 32
// columns. The weights of a block are centred numbers t*(2y+1), in units of a quarter of the step: y has b bits, and t
// is 2 or 3, so the step of a block is 1 or 1.5. The compressor chooses b and t for every block, so that the error and
// the size are in balance. Bit 1 of y follows from its neighbours (see kernels.hpp) and is not stored. Blocks of zeros
// are not stored either.
//
// A section starts with the number of its blocks of every kind, 16 numbers of 2 bytes. The numbers of the groups
// follow, 1 byte each, then, aligned to 16 bytes, the blocks: b-1 vectors of 16 bytes.
#pragma once
#include "kernels.hpp"

namespace zd {
constexpr int KINDS = 16, SECTION = 256; // most blocks of a section

struct Kind {
    int bits, by;
};

// More than 8 bits are rare. Such a block has two digits, 7 bits with a trellis and the rest without one.
constexpr Kind KIND[KINDS] = {{2, 2}, {3, 2}, {4, 2}, {5, 2}, {6, 2}, {7, 2}, {8, 2},  {2, 3},
                              {3, 3}, {4, 3}, {5, 3}, {6, 3}, {7, 3}, {9, 2}, {11, 2}, {13, 2}};

// These do for a grid what the functions of kernels.hpp do for the other trees. The integers are the numbers t*(2y+1).
void grid_dot(const Tree&, int panel, int rows, const Row*, int32_t* acc);
int grid_unfold(const Tree&, int panel, int8_t* first, int32_t* sum, uint16_t* list, int8_t* second);
void grid_row(const Tree&, int panel, int column, int16_t* out);
bool grid_check(const Tree&, int panel, int64_t from, int64_t to);
} // namespace zd
