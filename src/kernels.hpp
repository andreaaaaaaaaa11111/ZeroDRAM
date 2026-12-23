// Kernels. Every tier consumes the same weights and returns identical integers. FP32 kernels keep one fixed order
// of additions, so tiers, thread counts and batch shapes cannot change a result. No fast-math.
#pragma once
#include <cstddef>
#include <cstdint>
#include <arm_neon.h>
namespace zd {
constexpr int R=32;         // rows per block and columns per weight panel
constexpr int HD=64;        // attention head dimension
constexpr size_t CHUNK=256; // inner block of the reference SGEMM, used by the prompt domain
constexpr size_t WHOLE=size_t(1)<<40;
// Weight tree. A panel holds 32 columns. Its blocks (4 inputs x 32 columns) are visited sorted by width, so no branch
// depends on the data. Integer addition commutes, so this is exact. A block of b bits holds unsigned lanes v; the weight is
// v-2^(b-1), and the constant leaves through one product per width.
// Compact files hold trellis integers: with the columns of a panel in the order 0 4 .. 28 1 5 .. 31, bit 1 of a weight is the
// sum of bit 0 of its neighbours -1, +2 and +3 (a circle), so it is not stored. The narrowest blocks have 3 bits. Blocks of zeros are
// not stored either. Weights beyond 8 bits are lo+128*hi: a block of 7 bits and a second one without a trellis.
//
// Plain storage. count[0]: blocks of every width, count[1]: second digits. At file offset `at`: the group number of every
// block, then (16-byte aligned) the blocks, 16 bytes per stored bit.
struct Panel{int64_t at;uint16_t count[2][8];};
static_assert(sizeof(Panel)==40);
// Coded storage. The two highest magnitude bits of four weights (the inputs of one column) share a prefix code of at most
// 11 bits; the sign and the bits below stay plain. One of 15 classes per block tells the number of plain bits and the code; 0
// is a block of zeros. At the panel: this header, the classes (4 bits, 16 low halves, then 16 high halves), the plain bits,
// then one stream of codes for every 4 columns. raw: plain bits, in units of 16 bytes. size: bytes of the first streams.
struct Coded{uint16_t raw,size[7];};
static_assert(sizeof(Coded)==16);
constexpr int CODE=11,SHAPES=4,GROUPS=4095; // longest code, number of codes, most groups in a panel
struct Codes{uint32_t table[SHAPES<<CODE];uint64_t unit[16];uint16_t tag[16];uint8_t shift[16],low[16];};
struct Tree{ // narrow: group numbers of the plain storage have 1 byte. top: offset of 8-bit blocks
    const uint8_t* base=nullptr;const Panel* dir=nullptr;const int64_t* at=nullptr;const Codes* codes=nullptr;int k=0,panels=0,top=0;bool compact=false,narrow=false;
};
// Rows of a product with packed weights: numbers in -255..255 as x+rest. Few entries need a rest. sum: of every group of four.
struct Row{const int8_t *x,*rest;const int32_t* sum;};
void tree_dot(const Tree&,int panel,int rows,const Row*,int32_t* acc); // 32 dot products per row, 1 to 3 rows
// first: the first digits, [k/4][32][4]. sum: of all columns. Returns the number of blocks with second digits, puts their group
// numbers into list and the digits into second, [number][32][4].
int tree_unfold(const Tree&,int panel,int8_t* first,int32_t* sum,uint16_t* list,int8_t* second);
void tree_row(const Tree&,int panel,int column,int16_t* out);
bool tree_table(const uint8_t* lengths,uint32_t* table);                           // code lengths [SHAPES][256]; false: not prefix codes
bool tree_codes(const uint8_t* lengths,const uint8_t* classes,bool compact,Codes&);
bool tree_check(const Tree&,int panel,int64_t from,int64_t to);                    // everything lies in this part of the file
struct Isa{
    const char* name;int bias;                                    // constant that is subtracted from the codes: 0 or 128
    void (*pack)(const uint8_t* x,int rows,size_t k,uint8_t* xp); // up to 32 rows into [k/4][32][4]
    // Products of rows, packed 32 by 32, with panels: acc [panels][rows, a multiple of 32][32].
    void (*tiles)(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc);
    void (*scores)(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc); // the same for signed codes
    // q: [64][32 rows]. keys: [64][16 positions] panels, an even count. s: [32][stride].
    void (*qk)(const float* q,int rows,const float* keys,size_t panels,float* s,size_t stride);
    // p: [16][stride]. v: [n][64]. y: [16][64]. tmp: 16*(n+16) floats.
    void (*pv)(const float* p,size_t stride,int rows,const float* v,size_t n,float* y,float* tmp,size_t chunk);
};
struct Columns{const int32_t* sum;const float16_t *scale,*bias;float unit,base;}; // of one panel. sum null: zeros. scale null: use the two row scales
// out = (or +=) float(acc + sum*shift[r]) * (scale[r]*low), high for the upper 16 columns; with column scales c and biases b:
// base*b + float(..) * (scale[r]*low*unit*c).
void neon_floats(const int32_t* acc,int rows,Columns,const int32_t* shift,const float* scale,float low,float high,float* out,size_t stride,bool add);
const Isa* scalar_isa();
const Isa* neon_isa();
const Isa* sme_isa();       // nullptr without SME2 and 512-bit streaming vectors
void neon_qk1(const float* q,const float* keys,size_t panels,float* s);
void neon_pv1(const float* p,const float* v,size_t n,float* y);
// Three queries that share one key/value head, one pass over the cache. q: [3][64], s, p: [3][stride], y: [3][64].
void neon_qk3(const float* q,const float* keys,size_t panels,float* s,size_t stride);
void neon_pv3(const float* p,size_t stride,const float* v,size_t n,float* y);
// Compressed cache. A record holds 32 positions of one key/value head: 16 blocks of 4 dimensions x 32 positions. A block has
// a fixed width, packed like the weights, for every position. Decoded bytes are aligned to the top: multiples of 2^(8-bits).
// Lane j of a block holds positions 4j..4j+3, [position][dimension] for keys and [dimension][position] for values.
struct Stream{uint8_t bits[16];uint16_t at[16];int bytes=0;float limit[16],fine[16];int32_t up[16];}; // of every block. limit: 1/largest byte, fine: 2^(bits-8), up: 8-bits, in all four bytes
struct Strides{size_t half,group,lane;};                                                       // of decoded lanes, for groups (8*half+group)
void cache_read(const Stream&,const uint8_t* record,int8_t* out,Strides);
void cache_write(const Stream&,uint8_t* record,int first,int count,const int8_t* rows,bool value); // rows: [count][64]
// Decoded cache times rows of k signed codes, which are `next` apart: acc[r][32*panel+column] for panels of [k/4][32][4].
void neon_scores(const int8_t* x,int rows,size_t k,size_t next,const int8_t* w,size_t step,size_t panels,int32_t* acc,size_t stride);
}
