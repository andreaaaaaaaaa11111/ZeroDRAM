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
struct Panel{int64_t index,at;uint16_t count[5],pad[3];}; // file offsets, blocks per width 4..8
static_assert(sizeof(Panel)==32);
// Packed panel -> 32 dot products per row. x: codes-128, xs: their sums over groups of four. top: offset of 8-bit blocks.
void tree_dot1(const uint8_t* base,const Panel&,const int8_t* x,const int32_t* xs,int top,int32_t* acc);
void tree_dot2(const uint8_t* base,const Panel&,const int8_t* x,const int8_t* y,const int32_t* xs,const int32_t* ys,int top,int32_t* acc);
void tree_unfold(const uint8_t* base,const Panel&,int top,int8_t* out); // [k/4][32][4]
void tree_row(const uint8_t* base,const Panel&,int column,int top,int8_t* out);
struct Isa{
    const char* name;int bias;                             // constant already subtracted from the codes: 0 or 128
    void (*pack)(const uint8_t* x,int rows,size_t k,uint8_t* xp);
    void (*tiles)(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc); // acc: [panels][32][32]
    // The same products as FP32: out[r][32p+c] = (or +=) float(acc + sum[32p+c]*shift[r]) * scale[r],
    // with high[r] in place of scale[r] for the upper 16 columns of a panel.
    void (*floats)(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,const int32_t* sum,const int32_t* shift,const float* scale,const float* high,float* out,size_t stride,bool add);
    // q: [64][32 rows]. keys: [64][16 positions] panels, an even count. s: [32][stride].
    void (*qk)(const float* q,int rows,const float* keys,size_t panels,float* s,size_t stride);
    // p: [16][stride]. v: [n][64]. y: [16][64]. tmp: 16*(n+16) floats.
    void (*pv)(const float* p,size_t stride,int rows,const float* v,size_t n,float* y,float* tmp,size_t chunk);
};
void neon_floats(const int32_t* acc,int rows,const int32_t* sum,const int32_t* shift,const float* scale,const float* high,float* out,size_t stride,bool add); // one panel
const Isa* scalar_isa();
const Isa* neon_isa();
const Isa* sme_isa();       // nullptr without SME2 and 512-bit streaming vectors
void neon_qk1(const float* q,const float* keys,size_t panels,float* s);
void neon_pv1(const float* p,const float* v,size_t n,float* y);
// Three queries that share one key/value head, one pass over the cache. q: [3][64], s, p: [3][stride], y: [3][64].
void neon_qk3(const float* q,const float* keys,size_t panels,float* s,size_t stride);
void neon_pv3(const float* p,size_t stride,const float* v,size_t n,float* y);
}
