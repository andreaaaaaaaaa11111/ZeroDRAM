// Kernels. Every set of them uses the same weights and returns identical integers. FP32 kernels keep one fixed order of
// additions, so the CPU, the thread count and the batch cannot change a result. No fast-math.
#pragma once
#include <cstddef>
#include <cstdint>
#include "port.hpp"

namespace zd {
constexpr int R = 32;      // rows per block and columns per weight panel
constexpr int HD = 64;     // attention head dimension; heads of 128 dimensions are two slices of this size
constexpr int WIDE = 128;  // dimensions of the widest heads
constexpr int CHUNK = 256; // inner block of the reference SGEMM, used by the prompt domain

// How a long sum continues: y = sum. y += sum, as the reference adds its blocks. The additions go on from y, as if
// there was one piece.
enum Sum { FIRST, ADD, GO_ON };

// Weight tree. A panel holds 32 columns. Its blocks (4 inputs x 32 columns) are visited sorted by width, so no branch
// depends on the data. Integer addition commutes, so this is exact. A block of b bits holds unsigned lanes v; the
// weight is v-2^(b-1), and the constant leaves through one product per width. Compact files hold trellis integers: with
// the columns of a panel in the order 0 4 .. 28 1 5 .. 31, bit 1 of a weight is the sum of bit 0 of its neighbours -1,
// +2 and +3 (a circle), so it is not stored. The narrowest blocks have 3 bits. Blocks of zeros are not stored either.
// Weights beyond 8 bits are lo+128*hi: a block of 7 bits and a second one without a trellis.
//
// Plain storage. count[0]: blocks of every width, count[1]: second digits. At file offset `at`: the group number of
// every block, then (16-byte aligned) the blocks, 16 bytes per stored bit.
struct Panel {
    int64_t at;
    uint16_t count[2][8];
};

static_assert(sizeof(Panel) == 40);

// Coded storage. The two highest magnitude bits of four weights (the inputs of one column) share a prefix code of at
// most 11 bits; the sign and the bits below stay plain. One of 15 classes per block tells the number of plain bits and
// the code; 0 is a block of zeros. At the panel: this header, the classes (4 bits, 16 low halves, then 16 high halves),
// the plain bits, then one stream of codes for every 4 columns. raw: plain bits, in units of 16 bytes. size: bytes of
// the first streams.
struct Coded {
    uint16_t raw, size[7];
};

static_assert(sizeof(Coded) == 16);
constexpr int CODE = 11, SHAPES = 4, GROUPS = 4095; // longest code, number of codes, most groups in a panel

struct Codes {
    uint32_t table[SHAPES << CODE];
    uint64_t unit[16];
    uint16_t tag[16];
    uint8_t shift[16], low[16];
};

struct Tree {
    const uint8_t* base = nullptr;
    const Panel* dir = nullptr;     // plain storage
    const int64_t* at = nullptr;    // coded storage
    const uint32_t* grid = nullptr; // large models (grid.hpp): places of the panels in units of 16 bytes
    const Codes* codes = nullptr;
    int k = 0, panels = 0;
    bool fours = false; // with a grid: exact weights of 4 bits, see fours.hpp
    int top = 0;        // offset of 8-bit blocks
    bool compact = false;
    bool narrow = false; // group numbers of the plain storage have 1 byte
};

// Rows of a product with packed weights: numbers in -255..255 as x+rest. Few entries need a rest. sum: of every group
// of four.
struct Row {
    const int8_t *x, *rest;
    const int32_t* sum;
};

constexpr int FEW = 8; // most rows of tree_dot

// 32 dot products per row.
void tree_dot(const Tree&, int panel, int rows, const Row*, int32_t* acc);
// first: the first digits, [k/4][32][4]. sum: of all columns. Returns the number of blocks with second digits, puts
// their group numbers into list and the digits into second, [number][32][4].
int tree_unfold(const Tree&, int panel, int8_t* first, int32_t* sum, uint16_t* list, int8_t* second);
// The numbers of some columns, [count][k].
void tree_rows(const Tree&, int panel, int column, int count, int16_t* out);
// The tables of the prefix codes from their lengths [SHAPES][256]. False: these are not prefix codes.
bool tree_table(const uint8_t* lengths, uint32_t* table);
bool tree_codes(const uint8_t* lengths, const uint8_t* classes, bool compact, Codes&);
// Does everything that the panel needs lie in this part of the file?
bool tree_check(const Tree&, int panel, int64_t from, int64_t to);

// The kernels for one kind of CPU.
struct Isa {
    const char* name;
    int bias; // constant that is subtracted from the codes: 0 or 128
    // Up to 32 rows into [k/4][32][4].
    void (*pack)(const uint8_t* x, int rows, size_t k, uint8_t* xp);
    // Products of rows, packed 32 by 32, with panels: acc [panels][rows, a multiple of 32][32].
    void (*tiles)(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc);
    // The same for signed codes, but never -128.
    void (*scores)(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc);
    // Every two of up to 32 rows are the digits of one: 128*first+second, into acc [panels][16][32].
    void (*pairs)(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc);
    // q: [64][32 rows]. keys: [64][16 positions] panels, an even count. s: [32][stride].
    void (*qk)(const float* q, int rows, const float* keys, size_t panels, float* s, size_t stride);
    // p: [16][stride]. v: [n][64], n up to CHUNK. y: [16][64]. tmp: 16*(n+16) floats. Long sums come in pieces, see
    // Sum.
    void (*pv)(const float* p, size_t stride, int rows, const float* v, size_t n, float* y, float* tmp, int sum);
    // The attention of a few rows, or null if neon_scores is the better way. x: [groups][16 rows][4], every two rows are the
    // digits of one, and the unit is busy with 64 columns at once. keys: an even count of panels [groups][32][4], into
    // acc [8][stride]. values: `halves` panels, an even count, `half` bytes apart, are added to acc [16][32*halves].
    void (*keys)(const uint8_t* x, size_t groups, const int8_t* w, size_t panels, int32_t* acc, size_t stride) = nullptr;
    void (*values)(const uint8_t* x, size_t groups, const int8_t* w, size_t half, int halves, int32_t* acc) = nullptr;
    // For the states of a recurrence, see hybrid.hpp, or null. All sums add one product after the other to what was there,
    // each rounded once. o [columns][128] = the sums of s [128][128] times x [128][64], up to 64 columns of it.
    void (*state)(const float* s, const float* x, int columns, float* o) = nullptr;
    // v [128][128] += the sums of key [32][128] times x [32][128].
    void (*renew)(float* v, const float* key, const float* x) = nullptr;
};

// The numbers of one panel. sum null: zeros. scale null: the rows have two scales.
struct Columns {
    const int32_t* sum;
    const float16_t *scale, *bias;
    float unit, base;
};

// out = (or +=) float(acc + sum*shift[r]) * (scale[r]*low), high for the upper 16 columns; with column scales c and
// biases b: base*b + float(..) * (scale[r]*low*unit*c).
void neon_floats(const int32_t* acc, int rows, Columns, const int32_t* shift, const float* scale, float low, float high,
                 float* out, size_t stride, bool add);
// out = acc + sum*shift[r].
void neon_whole(const int32_t* acc, int rows, const int32_t* sum, const int32_t* shift, int32_t* out, size_t stride);
const Isa* scalar_isa();
const Isa* neon_isa();
const Isa* fast_isa(const Isa& other); // x86-64: AVX2, and the rest from the other one
const Isa* sme_isa(); // nullptr without SME2 and 512-bit streaming vectors

// One query, and three queries [3][64] at once with s: [3][stride].
void neon_qk1(const float* q, const float* keys, size_t panels, float* s);
void neon_qk3(const float* q, const float* keys, size_t panels, float* s, size_t stride);

// Compressed cache. A record holds 32 positions of one key/value head: 16 blocks of 4 dimensions x 32 positions. A
// block has a fixed width, packed like the weights, for every position. Decoded bytes are aligned to the top: multiples
// of 2^(8-bits). Lane j of a block holds positions 4j..4j+3, [position][dimension] for keys and [dimension][position]
// for values.
struct Stream {
    uint8_t bits[16]; // of every block
    uint16_t at[16];
    int bytes = 0;
    float limit[16], fine[16]; // 1/largest byte, 2^(bits-8)
    int32_t up[16];            // 8-bits, in all four bytes
};

// Distances of decoded lanes. The number of a block is 8*half+group.
struct Strides {
    size_t half, group, lane;
};

void cache_read(const Stream&, const uint8_t* record, int8_t* out, Strides);
// rows: [count][64].
void cache_write(const Stream&, uint8_t* record, int first, int count, const int8_t* rows, bool value, size_t stride = HD);
// Decoded cache times rows of k signed codes, which are `next` apart: acc[r][32*panel+column] for panels of
// [k/4][32][4].
void neon_scores(const int8_t* x, int rows, size_t k, size_t next, const int8_t* w, size_t step, size_t panels,
                 int32_t* acc, size_t stride);

// Cache of exact files. Keys and values are integer sums times the scale of their row, so the sums are stored: nothing
// is lost, and they need about 15 bits instead of 32. A record holds 32 positions of a layer: this header, then for
// every key/value head a part with its keys and one with its values. A part starts with the widths of its 16 blocks of
// 4 dimensions x 32 positions, 9 to 32 bits. A block has its lowest full bytes first, 128 at a time, then the other
// bits as lanes (lanes.hpp).
struct Exact {
    static constexpr size_t PART = 16 + 16 * 16 * 32; // most bytes of a part

    // Bytes of the header: scales of the rows, places of the parts and of the end, in units of 16 bytes.
    static size_t head(int kv) { return (R * 4 + size_t(2 * kv + 1) * 4 + 15) / 16 * 16; }

    // Most bytes of a record.
    static size_t most(int kv) { return head(kv) + size_t(2 * kv) * PART; }
};

// Raises the 16 widths to what these rows need.
void exact_widths(const int32_t* rows, int count, size_t stride, uint8_t* width);
// Writes 32 rows of 64. The widths are in the part already.
void exact_write(uint8_t* part, const int32_t* rows, size_t stride, bool value);
// rows: [32][64].
void exact_read(const uint8_t* part, int32_t* rows, bool value);
// out: [32][64].
void exact_values(const uint8_t* part, const float* scale, float* out);

// y [64] += sum of p[t]*value[t] for the first n of the 32 positions.
struct Want {
    const float* p;
    size_t n;
    float* y;
};

// Does this for the quarters first..last of the dimensions.
void exact_sums(const uint8_t* part, const float* scale, int first, int last, const Want* want, int count);
// out: [2][64][16], turned by their position. turn: [2][cos, sin][32][16].
void exact_keys(const uint8_t* part, const float* scale, const float* turn, float* out);
} // namespace zd
