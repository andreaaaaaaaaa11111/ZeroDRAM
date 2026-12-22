// Kernels. Every tier consumes the same weights and returns identical integers. FP32 kernels keep one fixed order
// of additions, so tiers, thread counts and batch shapes cannot change a result. No fast-math.
#pragma once
#include <cstddef>
#include <cstdint>
namespace zd {
constexpr int R=32;         // rows per block and columns per weight panel
constexpr int HD=64;        // attention head dimension
constexpr size_t CHUNK=256; // inner block of the reference SGEMM, used by the prompt domain
constexpr size_t WHOLE=size_t(1)<<40;
// Weight tree. A panel holds 32 columns. Its blocks (4 inputs x 32 columns) are sorted by width, 1 to 8 bits, so no
// branch depends on the data. count[0]: blocks of every width; count[1]: second digits, worth 128 times the first.
// At file offset `at`: the group number of every block, then (16-byte aligned) the blocks, 16 bytes per bit of width.
struct Panel{int64_t at;uint16_t count[2][8];};
static_assert(sizeof(Panel)==40);
struct Tree{ // how to read a panel: group numbers have 1 or 2 bytes. odd: values are 2v-(2^b-1), otherwise v-2^(b-1)
    const uint8_t* base=nullptr;const Panel* dir=nullptr;int k=0,panels=0,top=0;bool odd=false,narrow=false; // top: offset of 8-bit blocks
};
// Packed panel -> 32 dot products per row. x: codes-128, xs: their sums over groups of four.
void tree_dot1(const Tree&,int panel,const int8_t* x,const int32_t* xs,int32_t* acc);
void tree_dot2(const Tree&,int panel,const int8_t* x,const int8_t* y,const int32_t* xs,const int32_t* ys,int32_t* acc);
void tree_unfold(const Tree&,int panel,int8_t* out);                                     // first digits, [k/4][32][4]
void tree_second(const Tree&,int panel,const int16_t* slot,int slots,int8_t* out);       // second digits, [slots][32][4]
void tree_row(const Tree&,int panel,int column,int16_t* out);
struct Isa{
    const char* name;int bias;                             // constant already subtracted from the codes: 0 or 128
    void (*pack)(const uint8_t* x,int rows,size_t k,uint8_t* xp);
    void (*tiles)(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc);  // acc: [panels][32][32]
    void (*scores)(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc); // the same for signed codes
    // q: [64][32 rows]. keys: [64][16 positions] panels, an even count. s: [32][stride].
    void (*qk)(const float* q,int rows,const float* keys,size_t panels,float* s,size_t stride);
    // p: [16][stride]. v: [n][64]. y: [16][64]. tmp: 16*(n+16) floats.
    void (*pv)(const float* p,size_t stride,int rows,const float* v,size_t n,float* y,float* tmp,size_t chunk);
};
struct Columns{const int32_t* sum;const float *scale,*bias;}; // of one panel. scale null: use the two row scales
// out = (or +=) float(acc + sum*shift[r]) * scale[r], high[r] for the upper 16 columns; with column scales c and biases b:
// b + float(..) * (scale[r]*c).
void neon_floats(const int32_t* acc,int rows,Columns,const int32_t* shift,const float* scale,const float* high,float* out,size_t stride,bool add);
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
struct Stream{uint8_t bits[16];uint16_t at[16];int bytes=0;float limit[HD],fine[HD];int8_t up[HD];}; // limit: 1/largest byte, fine: 2^(bits-8), up: 8-bits
struct Strides{size_t half,group,lane;};                                                       // of decoded lanes, for groups (8*half+group)
void cache_read(const Stream&,const uint8_t* record,int8_t* out,Strides);
void cache_write(const Stream&,uint8_t* record,int first,int count,const int8_t* rows,bool value); // rows: [count][64]
// Decoded cache, 1 to 6 rows of signed codes at once: acc[r][32*panel+column] for panels of [k/4][32][4].
void neon_scores(const int8_t* x,int rows,size_t k,const int8_t* w,size_t step,size_t panels,int32_t* acc,size_t stride);
}
