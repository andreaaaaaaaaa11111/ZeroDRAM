// Large models on NVIDIA GPUs. Weights stay packed in the memory of the GPU and are unpacked while they are multiplied, as
// on the CPU. All products are exact integers, and every step in FP32 is one of the CPU, in the same order, so the
// results have the same bits. Compile without contraction and with exact division (see build.sh).
//
// The memory consists of the dense weights, the working space of a pass, and a pool of chunks of equal size. A chunk
// holds a part of an expert, or the cache of a conversation for one layer and 256 positions. Experts come when they are
// needed, and those that are used least make room.
#include "gpu.hpp"
#include "uses.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef ZD_EMULATE
#include ZD_EMULATE
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

using namespace zd;
typedef unsigned char byte;
typedef unsigned int word;

namespace {
constexpr int R = 32, SEG = 256, T = 128; // columns of a panel, positions of a chunk, threads of most blocks
constexpr word ONE = 0x01010101;          // in every byte

// ------------------------------------------------------------------------------------------- numbers, as in math.hpp
__device__ inline float power(float v) {
    v = fmaxf(v, -100.f);
    const float r = 12582912.f, b = v + r, x = v - (b - r);
    float p = fmaf(0x1.3a02ccp-7f, x, 0x1.c9fc46p-5f);
    p = fmaf(p, x, 0x1.ec0378p-3f);
    p = fmaf(p, x, 0x1.62e12cp-1f);
    p = fmaf(p, x, 1.f);
    return __int_as_float(__float_as_int(p) + int(word(__float_as_int(b)) << 23));
}

__device__ inline float sigmoid(float v) {
    v = fmaxf(fminf(v, 18.f), -18.f);
    const float s = v * v;
    float p = fmaf(4.37031012579801e-11f, s, 1.15627324459942e-07f);
    p = fmaf(p, s, 6.08574864600143e-05f);
    p = fmaf(p, s, 8.51377133304701e-03f);
    p = fmaf(p, s, 2.48287947061529e-01f);
    p = p * v;
    float q = fmaf(6.10247389755681e-13f, s, 5.76102136993427e-09f);
    q = fmaf(q, s, 6.29106785017040e-06f);
    q = fmaf(q, s, 1.70198817374094e-03f);
    q = fmaf(q, s, 1.16817656904453e-01f);
    q = fmaf(q, s, 9.93151921023180e-01f);
    return p / q + .5f;
}

// Sixteen sums, as four vectors of four.
__device__ inline float merged(const float* s) {
    float m[4];
    for (int i = 0; i < 4; i++) m[i] = (s[i] + s[4 + i]) + (s[8 + i] + s[12 + i]);
    return (m[0] + m[1]) + (m[2] + m[3]);
}

__device__ inline float squares(const float* x, int n, float* part) {
    if (threadIdx.x < 16) {
        float s = 0;
        for (int i = threadIdx.x; i < n; i += 16) s = fmaf(x[i], x[i], s);
        part[threadIdx.x] = s;
    }
    __syncthreads();
    return merged(part);
}

// The largest number of all threads of a block. room: one for every warp.
__device__ inline float most(float v, float* room) {
    for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, d));
    if (blockDim.x == 32) return v;
    if (threadIdx.x % 32 == 0) room[threadIdx.x / 32] = v;
    __syncthreads();
    for (int i = 0; i < int(blockDim.x) / 32; i++) v = fmaxf(v, room[i]);
    __syncthreads();
    return v;
}

struct Quant {
    float scale, inverse;
    int zero;
};

// low: the smallest number times -1.
__device__ inline Quant quant(float low, float high) {
    const float lo = -low, s = high == lo ? 1.f : (high - lo) / 255.f;
    return {s, 1.f / s, int(rintf(fmaxf(0.f, fminf(255.f, 0.f - lo / s))))};
}

__device__ inline word coded(float v, const Quant& q) {
    return word(min(max(__float2int_rn(v * q.inverse) + q.zero, 0), 255));
}

// Inputs of a product: [inputs/4][wide rows] with 4 bytes each, scales and zero points of the rows.
struct Codes {
    word* code;
    int wide;
    float* scale;
    int* zero;
};

// number(d): entry d of the row, d < n. Called by all threads of a block.
template <class Fn> __device__ inline void encode(Fn number, int n, Codes to, int row, float* room) {
    const int t = threadIdx.x;
    float low = 0, high = 0;
    for (int g = t; g < n / 4; g += T)
        for (int i = 0; i < 4; i++) {
            const float v = number(4 * g + i);
            low = fmaxf(low, -v);
            high = fmaxf(high, v);
        }
    const Quant q = quant(most(low, room), most(high, room));
    for (int g = t; g < n / 4; g += T) {
        word c = 0;
        for (int i = 0; i < 4; i++) c |= coded(number(4 * g + i), q) << (8 * i);
        to.code[size_t(g) * to.wide + row] = c;
    }
    if (!t) {
        to.scale[row] = q.scale;
        to.zero[row] = q.zero;
    }
}

// Results of experts, which are added to the rows: slot [rows][top], or the numbers row*top+k. share 0: left out.
struct Collect {
    const float *sent, *share;
    const int* slot;
    int top;

    // By all threads of a block.
    __device__ void add(int row, float* x, int D) const {
        for (int d = threadIdx.x; d < D; d += T) {
            float v = x[d];
            for (int k = 0; k < top; k++) {
                const int i = row * top + k;
                if (share[i] != 0) v = fmaf(sent[size_t(slot ? slot[i] : i) * D + d], share[i], v);
            }
            x[d] = v;
        }
    }
};

__global__ void collect(float* x, int D, Collect c) { c.add(blockIdx.x, x + size_t(blockIdx.x) * D, D); }

// x/rms(x)*w-z as inputs of the next product.
__global__ void normalise(float* x, int D, Collect c, const float* w, const float* z, float eps, Codes to) {
    __shared__ float part[16], room[T / 32];
    const int r = blockIdx.x;
    x += size_t(r) * D;
    if (c.sent) {
        c.add(r, x, D);
        __syncthreads();
    }
    const float q = 1.f / sqrtf(squares(x, D, part) / float(D) + eps);
    encode([=](int d) { return x[d] * q * w[d] - z[d]; }, D, to, r, room);
}

// The same for results of the attention, times w and minus z, and for hidden units, without w and z.
__global__ void quantise(const float* x, int stride, int n, const float* w, const float* z, Codes to) {
    __shared__ float room[T / 32];
    const int r = blockIdx.x;
    x += size_t(r) * stride;
    if (w)
        encode([=](int d) { return x[d] * w[d] - z[d]; }, n, to, r, room);
    else
        encode([=](int d) { return x[d]; }, n, to, r, room);
}

// ------------------------------------------------------------------------------------------------- products, see grid.hpp
constexpr int BITS[16] = {2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7, 9, 11, 13},
              BY[16] = {2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 2};

// The inverse of pack() in lanes.hpp for one word of every vector: L words to eight with L bits in every byte.
template <int L> __device__ __forceinline__ void spread(const word* v, word* o) {
    constexpr word M = ((1u << L) - 1) * ONE;
    if constexpr (L == 1)
        for (int j = 0; j < 8; j++) o[j] = v[0] >> j & M;
    else if constexpr (L == 2)
        for (int j = 0; j < 8; j++) o[j] = v[j & 1] >> (j & 6) & M;
    else {
        for (int i = 0; i < L; i++) o[i] = v[i] & M;
        if constexpr (L == 3) {
            for (int i = 0; i < 3; i++) o[3 + i] = v[i] >> 3 & M;
            o[6] = (v[0] >> 5 & 6 * ONE) | (v[2] >> 7 & ONE);
            o[7] = (v[1] >> 5 & 6 * ONE) | (v[2] >> 6 & ONE);
        } else if constexpr (L == 4)
            for (int i = 0; i < 4; i++) o[4 + i] = v[i] >> 4 & M;
        else if constexpr (L == 5) {
            o[5] = (v[0] >> 3 & 28 * ONE) | (v[1] >> 6 & 3 * ONE);
            o[6] = (v[2] >> 3 & 28 * ONE) | (v[3] >> 6 & 3 * ONE);
            o[7] = (v[4] >> 3 & 28 * ONE) | (v[1] >> 4 & 2 * ONE) | (v[3] >> 5 & ONE);
        } else if constexpr (L == 6)
            for (int k = 0; k < 2; k++)
                o[6 + k] = (v[3 * k] >> 2 & 48 * ONE) | (v[3 * k + 1] >> 4 & 12 * ONE) | (v[3 * k + 2] >> 6 & 3 * ONE);
        else
            o[7] = (v[0] >> 1 & 64 * ONE) | (v[1] >> 2 & 32 * ONE) | (v[2] >> 3 & 16 * ONE) | (v[3] >> 4 & 8 * ONE) |
                   (v[4] >> 5 & 4 * ONE) | (v[5] >> 6 & 2 * ONE) | (v[6] >> 7 & ONE);
    }
}

// Four threads share a block: each has the columns w, w+4, .., w+28.
struct Place {
    int lane, w, prev, next; // threads of the warp with the words before and after
    word mask;
};

// What a thread has added up for N rows: numbers times codes, sums of codes times the offset of the numbers, sums of the
// numbers, offsets.
template <int N> struct Sums {
    word a[N][8], b[N], u[8], c;
};

// x: the codes of the rows for the four inputs of a block of kind Q.
template <int Q, int N>
__device__ __forceinline__ void use(const word* p, const word* x, const Place& at, Sums<N>& s) {
    constexpr int B = BITS[Q], K = BY[Q], L = B > 8 ? 6 : B - 1;
    constexpr word OFF = K * ((1u << B) - 1);
    word v[L], f[8];
    for (int i = 0; i < L; i++) v[i] = p[4 * i];
    spread<L>(v, f);
    // The bit that follows from the neighbours in the chain of the trellis.
    const word o = __shfl_sync(at.mask, f[7], at.prev), e0 = __shfl_sync(at.mask, f[0], at.next),
               e1 = __shfl_sync(at.mask, f[1], at.next), e2 = __shfl_sync(at.mask, f[2], at.next);
    const word q[8] = {o ^ f[2] ^ f[3],    f[0] ^ f[3] ^ f[4], f[1] ^ f[4] ^ f[5], f[2] ^ f[5] ^ f[6],
                       f[3] ^ f[6] ^ f[7], f[4] ^ f[7] ^ e0,   f[5] ^ e0 ^ e1,     f[6] ^ e1 ^ e2};
    word h[8];
    if constexpr (B > 8) {
        word more[B - 7];
        for (int i = 0; i < B - 7; i++) more[i] = p[4 * (L + i)];
        spread<B - 7>(more, h);
    }
    for (int r = 0; r < N; r++) s.b[r] += OFF * __dp4a(x[r], ONE, 0u);
    s.c += 4 * OFF;
    const auto add = [&](int j, word y) {
        s.u[j] = __dp4a(y, ONE, s.u[j]);
        for (int r = 0; r < N; r++) s.a[r][j] = __dp4a(y, x[r], s.a[r][j]);
    };
    for (int j = 0; j < 8; j++) {
        const word y = B == 2 ? f[j] | (q[j] ^ ONE) << 1
                              : (f[j] & ONE) | (q[j] & ONE) << 1 | (f[j] & ~ONE) << 1; // y + 2^(B-1)
        if constexpr (K == 3 && B < 7)
            add(j, 3 * y);
        else if constexpr (B == 8) {
            add(j, y);
            add(j, y);
        } else {
            add(j, y << 1);
            if constexpr (K == 3) add(j, y);
        }
        if constexpr (B > 8) {
            s.u[j] += __dp4a(h[j], ONE, 0u) << 8;
            for (int r = 0; r < N; r++) s.a[r][j] += __dp4a(h[j], x[r], 0u) << 8;
        }
    }
}

template <int N> __device__ __forceinline__ void codes(const word* x, word* o) {
    if constexpr (N == 1)
        o[0] = *x;
    else if constexpr (N == 2) {
        const uint2 v = *reinterpret_cast<const uint2*>(x);
        o[0] = v.x;
        o[1] = v.y;
    } else
        for (int i = 0; i < N; i += 4) {
            const uint4 v = *reinterpret_cast<const uint4*>(x + i);
            o[i] = v.x;
            o[i + 1] = v.y;
            o[i + 2] = v.z;
            o[i + 3] = v.w;
        }
}

// The blocks of kind Q and later ones of a section. i: the next block of this thread, counted from the first one of the
// section. begin: number of the first block of the kind, p: where it starts.
template <int Q, int N>
__device__ __forceinline__ void kinds(const unsigned short* count, const byte* group, const byte*& p, int begin, int i,
                                      const word* x, int wide, const Place& at, Sums<N>& s) {
    const int n = count[Q];
    if (n) {
        constexpr int SIZE = 16 * (BITS[Q] - 1);
        const int lanes = blockDim.x / 4;
        for (; i < begin + n; i += lanes) {
            word y[N];
            codes<N>(x + size_t(group[i]) * wide, y);
            use<Q, N>(reinterpret_cast<const word*>(p + size_t(i - begin) * SIZE) + at.w, y, at, s);
        }
        p += size_t(n) * SIZE;
        begin += n;
    }
    if constexpr (Q < 15) kinds<Q + 1, N>(count, group, p, begin, i, x, wide, at, s);
}

constexpr int LANES = 64; // most rows times threads/4 of a block

// The panel at p times N rows of codes, of which `rows` are needed. Thread t < 32 receives the numbers of column t.
template <int N>
__device__ void multiply(const byte* p, int inputs, const word* x, int wide, const int* zero, int rows,
                         int (*room)[R], int* out) {
    const int t = threadIdx.x % 32, lanes = blockDim.x / 4;
    const Place at{int(threadIdx.x) / 4, t % 4, t / 4 * 4 + (t + 3) % 4, t / 4 * 4 + (t + 1) % 4, 15u << (t / 4 * 4)};
    Sums<N> s = {};
    for (int first = 0; first < inputs / 4; first += 256) {
        const uint4 *c = reinterpret_cast<const uint4*>(p), c0 = c[0], c1 = c[1];
        word n = c0.x + c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w; // pairs of numbers
        n = (n & 0xFFFF) + (n >> 16);
        const byte *group = p + 32, *data = group + (n + 15) / 16 * 16;
        kinds<0, N>(reinterpret_cast<const unsigned short*>(p), group, data, 0, at.lane, x + size_t(first) * wide, wide,
                    at, s);
        p = data;
    }
    for (int r = 0; r < N; r++) {
        const word z = r < rows ? word(zero[r]) : 0;
        for (int j = 0; j < 8; j++)
            room[r * lanes + at.lane][4 * j + at.w] = int(2 * s.a[r][j] - s.b[r] - z * (2 * s.u[j] - s.c));
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, warps = lanes / 8;
    for (int r = 0; r < N; r++) {
        int v = 0;
        for (int i = 0; i < 8; i++) v += room[r * lanes + 8 * warp + i][t];
        out[r] = v;
    }
    if (warps == 1) return;
    __syncthreads();
    for (int r = 0; r < N; r++) room[r * warps + warp][t] = out[r];
    __syncthreads();
    for (int r = 0; r < N && !warp; r++) {
        int v = 0;
        for (int i = 0; i < warps; i++) v += room[r * warps + i][t];
        out[r] = v;
    }
}

enum { SET, ADD, GATE }; // what happens with the results

// The numbers of a column for N rows as FP32: times the scales of row and column, plus the bias of the column. GATE: 16
// hidden units, silu(gate)*up*size-mean, from 16 columns each. With sizes the gate and what it multiplies have a limit.
template <int USE>
__device__ inline void finish(const byte* p, float unit, float base, const int* v, int rows, const float* scale,
                              const half* halves, const float* mean, float* out, size_t stride, const half* size = nullptr,
                              float limit = 0) {
    const int t = threadIdx.x;
    const half* side = reinterpret_cast<const half*>(p) - 2 * R;
    const float s = __half2float(side[t]) * unit, b = __half2float(side[R + t]) * base;
    for (int r = 0; r < rows; r++, out += stride) {
        const float f = fmaf(float(v[r]), scale[r] * s, b);
        if constexpr (USE == GATE) {
            float gate = f, up = __shfl_sync(~0u, f, (t + 16) % 32);
            if (t >= 16) continue;
            if (size) {
                gate = fminf(gate, limit);
                up = fmaxf(fminf(up, limit), -limit) * __half2float(size[t]);
            }
            out[t] = gate * sigmoid(gate) * up - (mean ? mean[t] : __half2float(halves[t]));
        } else
            out[t] = USE == ADD ? out[t] + f : f;
    }
}

struct Dense { // a matrix that is always there
    const byte* base;
    const word* tree;
    int inputs;
    float unit, shift;
};

// Block: a panel (x) and N rows (y).
template <int N, int USE>
__global__ void product(Dense m, Codes in, int rows, const float* mean, float* out, int stride) {
    __shared__ int room[LANES][R];
    const int p = blockIdx.x, first = blockIdx.y * N, count = min(N, rows - first);
    const byte* at = m.base + size_t(m.tree[p]) * 16;
    int v[N];
    multiply<N>(at, m.inputs, in.code + first, in.wide, in.zero + first, count, room, v);
    if (threadIdx.x < R)
        finish<USE>(at, m.unit, m.shift, v, count, in.scale + first, nullptr, mean ? mean + p * 16 : nullptr,
                    out + size_t(first) * stride + p * (USE == GATE ? 16 : R), stride);
}

// ------------------------------------------------------------------------------------------------------------- experts
struct Group { // rows that use an expert
    int expert, first, count; // its number, the first result and how many
    int column;               // of the first input
};

// A record for every expert: places of the panels of both matrices, unit and base of both, means of the hidden units in
// half precision, and perhaps their sizes.
struct Experts {
    const byte* pool;
    const word* record;
    int words, panels[2], inputs[2];
    bool sized;
    float limit;
};

// Block: a panel of matrix PART (x) for a group (y).
template <int N, int PART>
__global__ void expert(Experts e, const Group* group, Codes in, float* out, int stride) {
    __shared__ int room[LANES][R];
    const Group g = group[blockIdx.y];
    if (!g.count) return;
    const int p = blockIdx.x, P = e.panels[0] + e.panels[1], column = PART ? g.first : g.column;
    const word* record = e.record + size_t(g.expert) * e.words;
    const byte* at = e.pool + size_t(record[(PART ? e.panels[0] : 0) + p]) * 16;
    const float* unit = reinterpret_cast<const float*>(record + P);
    const half* mean = reinterpret_cast<const half*>(unit + 4) + p * 16;
    int v[N];
    multiply<N>(at, e.inputs[PART], in.code + column, in.wide, in.zero + column, g.count, room, v);
    if (threadIdx.x < R)
        finish<PART ? SET : GATE>(at, unit[PART], unit[2 + PART], v, g.count, in.scale + column, mean, nullptr,
                                  out + size_t(g.first) * stride + p * (PART ? R : 16), stride,
                                  e.sized ? mean + e.inputs[1] : nullptr, e.limit);
}

// The best experts of every row by their number, and their shares. Those with a share below `least` get the number -1 and
// the share 0. With `group`: one for every row and expert.
__global__ void choose(const float* score, int E, int K, float least, int first, int* pick, float* share, Group* group) {
    __shared__ float s[1024], top;
    __shared__ word best[1024 / 32];
    const int r = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < E; e += T) s[e] = score[size_t(r) * E + e];
    if (t < E / 32) best[t] = 0;
    __syncthreads();
    for (int e = t; e < E; e += T) {
        const float v = s[e];
        int rank = 0; // equal scores: the lower number first
        for (int i = 0; i < E; i++) rank += s[i] > v || (s[i] == v && i < e);
        if (rank < K) atomicOr(best + e / 32, 1u << e % 32);
        if (!rank) top = v;
    }
    __syncthreads();
    if (t) return;
    float v[32], sum = 0;
    for (int w = 0, k = 0; w < E / 32; w++)
        for (word b = best[w]; b; b &= b - 1, k++) {
            const int e = 32 * w + __ffs(b) - 1;
            pick[r * K + k] = e;
            v[k] = power((s[e] - top) * 1.44269504f);
            sum += v[k];
        }
    for (int i = r * K, k = 0; k < K; i++, k++) {
        share[i] = v[k] / sum;
        const bool used = share[i] >= least;
        if (group) group[i] = {first + pick[i], i, used, r};
        if (used) continue;
        pick[i] = -1;
        share[i] = 0;
    }
}

// Inputs in the order of the experts. row [slots], -1: empty.
__global__ void gather(Codes from, const int* row, int slots, int groups, Codes to) {
    const int i = blockIdx.x * T + threadIdx.x;
    if (i >= slots || row[i] < 0) return;
    const int r = row[i];
    for (int g = blockIdx.y * 16; g < min(groups, int(blockIdx.y) * 16 + 16); g++)
        to.code[size_t(g) * to.wide + i] = from.code[size_t(g) * from.wide + r];
    if (blockIdx.y) return;
    to.scale[i] = from.scale[r];
    to.zero[i] = from.zero[r];
}

// The same from rows as the computer has them: from [rows][inputs/4], with their scales and zero points.
__global__ void deal(const word* from, const float* scale, const int* zero, const int* row, int slots, int groups, Codes to) {
    const int i = blockIdx.x * T + threadIdx.x;
    if (i >= slots || row[i] < 0) return;
    const int r = row[i];
    for (int g = blockIdx.y * 16; g < min(groups, int(blockIdx.y) * 16 + 16); g++)
        to.code[size_t(g) * to.wide + i] = from[size_t(r) * groups + g];
    if (blockIdx.y) return;
    to.scale[i] = scale[r];
    to.zero[i] = zero[r];
}

// ----------------------------------------------------------------------------------------------------------- attention
struct Row {
    const word* table; // chunks of its cache, [layers][length]
    int length;
    int pos, place, seen;
    int way; // in the list of ways, or -1
};

// A chunk has for every key/value head: keys [8 panels][head/4][32 positions][4 dimensions], values
// [8 panels][8][head][4 positions], FP32 scales of keys and of values [256].
struct Cache {
    byte* pool;
    size_t chunk;
    const Row* row;
    const int* ways;

    __device__ byte* piece(const word* table, int place, int head, int j) const {
        return pool + size_t(table[place / SEG]) * chunk + size_t(j) * SEG * size_t(2 * head + 8);
    }
};

struct Turn {
    float* w; // [rows][width]: queries, keys and values
    int width, heads, group, head, layer;
    const float *nq, *nk, *cos, *sin; // norms [kv][head]
    float eps;
    const float *limit, *fine; // of the cache, [kv][keys, values][head/4]
    const int* up;
    byte* digit; // [rows][heads][2][head]
    float* unit; // [rows][heads]
};

// Keys or values as bytes with one scale, see bytes() in math.hpp. y: the entries t, t+32, .. of the row.
__device__ inline float shrink(const float* y, int n, const float* limit, const float* fine, const int* up, int* o) {
    const int t = threadIdx.x;
    float m = 0;
    for (int b = 0; b < n / 32; b++) m = fmaxf(m, fabsf(y[b]) * limit[(32 * b + t) / 4]);
    m = most(m, nullptr);
    const float h = __half2float(__float2half_rn(m > 1e-4f ? fminf(m, 65504.f) : 1.f)), u = 1.f / h;
    for (int b = 0; b < n / 32; b++) {
        const int g = (32 * b + t) / 4, v = min(max(__float2int_rn(y[b] * u * fine[g]), -128), 127);
        o[b] = min(max(v * (1 << (up[g] & 15)), -128), 127);
    }
    return h;
}

// Block: a query head, or a key/value head after them (x) of a row (y).
__global__ void turn(Turn a, Cache c) {
    __shared__ float x[128], part[16];
    const int r = blockIdx.y, i = blockIdx.x, t = threadIdx.x, n = a.head;
    const bool query = i < a.heads;
    const int j = query ? i / a.group : i - a.heads, B = n / 32;
    const Row v = c.row[r];
    const float* from = a.w + size_t(r) * a.width + i * n;
    const float q = 1.f / sqrtf(squares(from, n, part) / float(n) + a.eps), *w = (query ? a.nq : a.nk) + j * n;
    for (int e = t; e < n; e += 32) x[e] = from[e] * q * w[e];
    __syncthreads();
    float y[4];
    for (int b = 0; b < B; b++) {
        const int d = 16 * b + t % 16;
        const size_t near = size_t(v.pos % 128) * (n / 2) + d, far = size_t(128 + v.pos / 128) * (n / 2) + d;
        const float c0 = a.cos[near], s0 = a.sin[near], c1 = a.cos[far], s1 = a.sin[far], k = c0 * c1 - s0 * s1,
                    l = s0 * c1 + c0 * s1, f = x[32 * b + t % 16], g = x[32 * b + 16 + t % 16];
        y[b] = t < 16 ? f * k + -g * l : g * k + f * l;
    }
    if (query) {
        float m = 0;
        for (int b = 0; b < B; b++) m = fmaxf(m, fabsf(y[b]));
        m = most(m, nullptr);
        const float s = m > 1e-30f ? m / 8127.f : 1.f, u = 1.f / s;
        byte* to = a.digit + (size_t(r) * a.heads + i) * 2 * n;
        for (int b = 0; b < B; b++) {
            const int o = __float2int_rn(y[b] * u), hi = (o + 64) >> 7;
            to[32 * b + t] = byte(hi);
            to[n + 32 * b + t] = byte(o - (hi << 7));
        }
        if (!t) a.unit[size_t(r) * a.heads + i] = s;
        return;
    }
    const int at = v.place % SEG, S = 2 * n / 4;
    byte* to = c.piece(v.table + size_t(a.layer) * v.length, v.place, n, j);
    float* scale = reinterpret_cast<float*>(to + size_t(SEG) * 2 * n);
    int o[4];
    float h = shrink(y, n, a.limit + j * S, a.fine + j * S, a.up + j * S, o);
    if (!t) scale[at] = h;
    for (int b = 0; b < B; b++) {
        const int e = 32 * b + t;
        to[size_t(at / 32) * 32 * n + e / 4 * 128 + at % 32 * 4 + e % 4] = byte(o[b]);
    }
    for (int b = 0; b < B; b++) y[b] = a.w[size_t(r) * a.width + size_t(a.heads * n) + size_t(a.heads / a.group + j) * n + 32 * b + t];
    h = shrink(y, n, a.limit + j * S + S / 2, a.fine + j * S + S / 2, a.up + j * S + S / 2, o);
    if (!t) scale[SEG + at] = h;
    to += size_t(SEG) * n;
    for (int b = 0; b < B; b++)
        to[size_t(at / 32) * 32 * n + size_t(at % 32 / 4) * n * 4 + (32 * b + t) * 4 + at % 4] = byte(o[b]);
}

struct Attend {
    const byte* digit;
    const float* unit;
    float* w;
    int width, heads, group, layer;
    float root;
    float* score; // working space: [rows*heads][stride] and [rows*heads][2][stride]
    byte* weight;
    int stride;
};

// Block: a head (x) of a row (first+y). W: a quarter of the dimensions of a head.
template <int W> __global__ void attend(Attend a, Cache c, int first) {
    __shared__ float part[16], room[T / 32];
    const int r = first + blockIdx.y, h = blockIdx.x, j = h / a.group, t = threadIdx.x, n = 4 * W;
    const Row v = c.row[r];
    const word* table = v.table + size_t(a.layer) * v.length;
    const int P = v.pos + 1, end = (v.place + 4) & ~3, *way = v.way < 0 ? nullptr : c.ways + v.way - v.seen;
    const auto spot = [&](int i) { return !way || i < v.seen ? i : way[i]; };
    const auto scale = [&](int place, int value) {
        return reinterpret_cast<const float*>(c.piece(table, place, n, j) + size_t(SEG) * 2 * n)[value * SEG + place % SEG];
    };
    const size_t at = size_t(blockIdx.y) * a.heads + h;
    float* s = a.score + at * a.stride;
    byte *hi = a.weight + at * 2 * a.stride, *lo = hi + a.stride;
    // Queries times keys.
    int q0[W], q1[W];
    {
        const int* d = reinterpret_cast<const int*>(a.digit + (size_t(r) * a.heads + h) * 2 * n);
        for (int i = 0; i < W; i++) {
            q0[i] = d[i];
            q1[i] = d[W + i];
        }
    }
    float top = -__int_as_float(0x7F800000);
    for (int i = t; i < P; i += T) {
        const int o = spot(i), m = o % SEG;
        const int* k = reinterpret_cast<const int*>(c.piece(table, o, n, j)) + m / 32 * 32 * W + m % 32;
        int x = 0, y = 0;
        for (int d = 0; d < W; d++) {
            const int z = k[32 * d];
            x = __dp4a(q0[d], z, x);
            y = __dp4a(q1[d], z, y);
        }
        s[i] = float(y + 128 * x) * scale(o, 0);
        top = fmaxf(top, s[i]);
    }
    top = most(top, room);
    // Their softmax times the scales of the values, as 14 bits in two digits, see weigh() in math.hpp.
    const float alpha = a.unit[size_t(r) * a.heads + h] * a.root * 1.44269504f, shift = -top * alpha;
    float peak = 0;
    for (int i = t; i < P; i += T) {
        const float p = power(fmaf(s[i], alpha, shift));
        s[i] = p;
        peak = fmaxf(peak, p * scale(spot(i), 1));
    }
    peak = fmaxf(1e-30f, most(peak, room));
    if (t < 16) {
        float u = 0;
        const int full = P & ~15;
        for (int i = t; i < full; i += 16) u += s[i];
        if (t < 4)
            for (int i = full + t; i < P; i += 4) u += s[i];
        part[t] = u;
    }
    for (int i = (way ? v.seen : P) + t; i < end; i += T) hi[i] = lo[i] = 0;
    __syncthreads();
    const float k = 16383.f / peak, unit = peak / 16383.f / merged(part);
    for (int i = t; i < P; i += T) {
        const int o = spot(i), x = __float2int_rn(s[i] * scale(o, 1) * k);
        hi[o] = byte(x >> 7);
        lo[o] = byte(x & 127);
    }
    __syncthreads();
    // Their products with the values, one thread for a dimension.
    if (t >= n) return;
    int x = 0, y = 0;
    for (int p = 0; p < end; p += 32) {
        const int* z = reinterpret_cast<const int*>(c.piece(table, p, n, j) + size_t(SEG) * n) + p % SEG / 32 * 8 * n + t;
        for (int i = 0; i < 8 && p + 4 * i < end; i++) {
            const int u = z[i * n];
            x = __dp4a(reinterpret_cast<const int*>(hi + p)[i], u, x);
            y = __dp4a(reinterpret_cast<const int*>(lo + p)[i], u, y);
        }
    }
    a.w[size_t(r) * a.width + h * n + t] = fmaf(float(x), 128.f, float(y)) * unit;
}

// Moves cache rows to earlier places. Block: a key/value head (x) of a layer (y).
__global__ void move(byte* pool, size_t chunk, const word* table, int length, int n, int seen, const int* row, int rows) {
    const int j = blockIdx.x, t = threadIdx.x;
    const Cache c{pool, chunk, nullptr, nullptr};
    table += size_t(blockIdx.y) * length;
    for (int i = 0; i < rows; i++) {
        const int p = seen + row[i], q = seen + i, f = p % SEG, g = q % SEG;
        if (p == q) continue;
        const byte* from = c.piece(table, p, n, j);
        byte* to = c.piece(table, q, n, j);
        if (t < n / 4)
            reinterpret_cast<word*>(to)[g / 32 * 8 * n + 32 * t + g % 32] =
                reinterpret_cast<const word*>(from)[f / 32 * 8 * n + 32 * t + f % 32];
        if (t < n)
            to[size_t(SEG) * n + size_t(g / 32) * 32 * n + size_t(g % 32 / 4) * 4 * n + 4 * t + g % 4] =
                from[size_t(SEG) * n + size_t(f / 32) * 32 * n + size_t(f % 32 / 4) * 4 * n + 4 * t + f % 4];
        if (t < 2)
            reinterpret_cast<float*>(to + size_t(SEG) * 2 * n)[t * SEG + g] =
                reinterpret_cast<const float*>(from + size_t(SEG) * 2 * n)[t * SEG + f];
    }
}

// --------------------------------------------------------------------------------------------------- the best tokens
struct Bounds { // [queries][tokens]
    float *upper, *lower, *score;
    int* bar; // [queries]: the largest lower bound, as an ordered number
    int tokens;
};

__device__ inline int ordered(float v) {
    const int i = __float_as_int(v);
    return i ^ (i >> 31 & 0x7FFFFFFF);
}

// Block: a panel of the token table (x) and N/2 queries with two digits each (y). See Track::panel in head.cpp.
template <int N>
__global__ void bound(Dense m, int names, Codes in, const GpuQuery* query, int queries, Bounds o) {
    __shared__ int room[LANES][R];
    const int p = blockIdx.x, first = blockIdx.y * N, count = min(N, 2 * queries - first), t = threadIdx.x;
    const byte* at = m.base + size_t(m.tree[p]) * 16;
    int v[N];
    multiply<N>(at, m.inputs, in.code + first, in.wide, in.zero + first, count, room, v);
    if (t >= R) return;
    const half* side = reinterpret_cast<const half*>(at - names);
    const float r = __half2float(side[t]) * m.shift, c = __half2float(side[R + t]) * m.unit;
    for (int i = 0; i < count; i += 2) {
        const int k = (first + i) / 2;
        const GpuQuery q = query[k];
        const float s = fmaf(float(v[i + 1]), q.ratio, float(v[i])), low = (fmaf(-r, q.e, s) - q.base) * c + 0.f;
        const size_t to = size_t(k) * o.tokens + size_t(p) * R + t;
        o.upper[to] = (fmaf(r, q.e, s) + q.base) * c + 0.f; // not -0
        o.score[to] = s * c;
        o.lower[to] = low;
        int best = ordered(low);
        for (int d = 16; d; d >>= 1) best = max(best, __shfl_xor_sync(~0u, best, d));
        if (!t) atomicMax(o.bar + k, best);
    }
}

// The bar is the k-th largest lower bound. Tokens whose upper bound reaches it go to the list.
__global__ void pick(Bounds b, int k, GpuPick* out, int room, int* count) {
    __shared__ int many[256];
    __shared__ int found, left;
    const int q = blockIdx.x, t = threadIdx.x, step = blockDim.x;
    const float *upper = b.upper + size_t(q) * b.tokens, *lower = b.lower + size_t(q) * b.tokens;
    int bar = b.bar[q];
    if (k > 1) { // eight bits at a time
        word prefix = 0;
        if (!t) left = k;
        for (int s = 24; s >= 0; s -= 8) {
            if (t < 256) many[t] = 0;
            __syncthreads();
            for (int i = t; i < b.tokens; i += step) {
                const word y = word(ordered(lower[i])) ^ 0x80000000;
                if (s == 24 || y >> (s + 8) == prefix) atomicAdd(many + (y >> s & 255), 1);
            }
            __syncthreads();
            if (!t) {
                int d = 255;
                for (; d && many[d] < left; d--) left -= many[d];
                found = d;
            }
            __syncthreads();
            prefix = prefix << 8 | word(found);
            __syncthreads();
        }
        bar = int(prefix ^ 0x80000000);
    }
    if (!t) count[q] = 0;
    __syncthreads();
    for (int i = t; i < b.tokens; i += step)
        if (ordered(upper[i]) >= bar) {
            const int at = atomicAdd(count + q, 1);
            if (at < room) out[size_t(q) * room + at] = {upper[i], b.score[size_t(q) * b.tokens + i], word(i)};
        }
}

// ----------------------------------------------------------------------------------------------------------- the host
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("GPU: ") + cudaGetErrorString(e));
}

struct Memory { // of the GPU
    byte* p = nullptr;

    Memory() = default;

    explicit Memory(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p), n)); }

    ~Memory() {
        if (p) cudaFree(p);
    }

    Memory(Memory&& o) noexcept : p(o.p) { o.p = nullptr; }

    Memory& operator=(Memory&& o) noexcept {
        std::swap(p, o.p);
        return *this;
    }
};

struct Pinned { // of the computer, for copies
    byte* p = nullptr;

    Pinned() = default;

    explicit Pinned(size_t n) { check(cudaMallocHost(reinterpret_cast<void**>(&p), n)); }

    ~Pinned() {
        if (p) cudaFreeHost(p);
    }

    Pinned(Pinned&& o) noexcept : p(o.p) { o.p = nullptr; }

    Pinned& operator=(Pinned&& o) noexcept {
        std::swap(p, o.p);
        return *this;
    }
};

struct Stream {
    cudaStream_t s = nullptr;

    ~Stream() {
        if (s) cudaStreamDestroy(s);
    }
};

// Reaches a GPU with this number.
class Worker {
protected:
    int number;
    std::string title;
    Stream stream;

    explicit Worker(int device) : number(device) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= device)
            throw std::runtime_error("there is no NVIDIA GPU with this number, or no driver for it");
        check(cudaSetDevice(device));
        cudaDeviceProp info;
        check(cudaGetDeviceProperties(&info, device));
        title = std::string("cuda (") + info.name + ")";
        check(cudaStreamCreate(&stream.s));
    }

    // Memory that this program can use.
    static size_t free_memory() {
        size_t left, all;
        check(cudaMemGetInfo(&left, &all));
        return left - std::min(left / 16, size_t(512) << 20); // other programs need some, too
    }

    template <class Fn> const char* guard(Fn&& f) const {
        try {
            check(cudaSetDevice(number));
            f();
            return nullptr;
        } catch (const std::exception& e) {
            static thread_local std::string message;
            message = e.what();
            return message.c_str();
        }
    }

    template <class... A, class... B> void launch(void (*kernel)(A...), int x, int y, int threads, const B&... b) {
#ifdef ZD_EMULATE
        emulate(x, y, threads, [&] { kernel(A(b)...); });
#else
        kernel<<<dim3(unsigned(x), unsigned(y)), unsigned(threads), 0, stream.s>>>(A(b)...);
        check(cudaGetLastError());
#endif
    }

    void up(void* to, const void* from, size_t n) {
        check(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, stream.s));
    }

    void down(void* to, const void* from, size_t n) {
        check(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToHost, stream.s));
    }
};

// An expert as the file has it, see struct ExpertHead: units and bases, means and perhaps sizes, places of the panels.
struct Laid {
    const byte* p;
    size_t bytes, head;
    int panels;
    const word* at;

    Laid(const byte* b, size_t size, int dim, int hidden, bool sized)
        : p(b), bytes(size), head(size_t(16 + (sized ? 4 : 2) * hidden)), panels((2 * hidden + dim) / R),
          at(reinterpret_cast<const word*>(b + head)) {}

    size_t start(int i) const { return i < panels ? size_t(at[i]) * 16 - 128 : bytes; }

    // The panels from i on that fit into `room` bytes: the one after them.
    int end(int i, size_t room) const {
        int q = i + 1;
        while (q < panels && start(q + 1) - start(i) <= room) q++;
        return start(q) - start(i) <= room ? q : i;
    }

    // Those from i to q lie at this place of the pool now.
    void place(word* record, int i, int q, size_t to) const {
        for (int j = i; j < q; j++) record[j] = word((to + start(j) + 128 - start(i)) / 16);
    }
};

class Device final : public Gpu, Worker {
public:
    Device(const GpuModel& model, int device);
    ~Device() override;

    const char* name() override { return title.c_str(); }

    int rows() override { return most; }

    void skip(float share) override { m.share = share; }

    void stats(int64_t out[4]) override {
        out[0] = int64_t(used);
        out[1] = 0;
        for (const Expert& e : expert_) out[1] += e.chunks > 0;
        out[2] = uses;
        out[3] = copies;
    }

    const char* open(int positions, int* cache) override {
        return guard([&] {
            Session s;
            s.length = (positions + SEG - 1) / SEG;
            s.table.assign(size_t(s.length) * size_t(m.layers), NONE);
            s.there = Memory(s.table.size() * 4);
            size_t i = 0;
            while (i < session.size() && session[i].length) i++;
            if (i == session.size()) session.emplace_back();
            session[i] = std::move(s);
            *cache = int(i);
        });
    }

    void close(int cache) override {
        Session& s = session[size_t(cache)];
        for (int i = 0; i < s.have; i++)
            for (int l = 0; l < m.layers; l++) free_.push_back(s.table[size_t(l) * size_t(s.length) + size_t(i)]);
        spare += size_t(s.have) * size_t(m.layers);
        guard([&] { s = Session(); });
    }

    int64_t bytes(int positions) override {
        return int64_t((positions + SEG - 1) / SEG) * m.layers * int64_t(size_);
    }

    const char* copy(int from, int to, int positions) override;
    const char* pass(const GpuRow* row, int n, const float* x, const int32_t* cancel) override;
    const char* keep(int cache, int seen, const int32_t* row, int rows) override;
    const char* read(int cache, int layer, int head, bool value, int positions, int8_t* out, float* scale) override;
    const char* select(const int8_t* digits, const GpuQuery* query, int rows, int k, GpuPick* out, int room,
                       int* count) override;

private:
    static constexpr word NONE = ~0u;
    static constexpr int ROOM = 256, PARTS = 24, STAGES = 8, // lanes of a tree, chunks of an expert, experts on their way
        QUERIES = 8, LIST = 4096; // rows for which tokens are selected at once, tokens for each of them
    static constexpr size_t SEND = size_t(32) << 20;

    struct Session {
        int length = 0, have = 0; // chunks of a layer: at most, and now
        std::vector<word> table;
        Memory there;
    };

    struct Expert {
        int chunks = 0;
        word chunk[PARTS];
        bool wanted = false;
    };

    struct Stage {
        cudaEvent_t done = nullptr;
        bool busy = false;

        ~Stage() {
            if (done) cudaEventDestroy(done);
        }
    };

    void wait() {
        check(cudaStreamSynchronize(stream.s));
        sent = 0;
    }

    // Copies numbers to the GPU, between the kernels before and after this call. v can change at once.
    template <class U> const U* send(const U* v, size_t n, void* there) {
        const byte* from = reinterpret_cast<const byte*>(v);
        for (size_t at = 0, all = n * sizeof(U), k; at < all; at += k) {
            if (sent == SEND) wait();
            k = std::min(all - at, SEND - sent);
            std::memcpy(outbox.p + sent, from + at, k);
            up(static_cast<byte*>(there) + at, outbox.p + sent, k);
            sent = std::min(SEND, (sent + k + 63) / 64 * 64);
        }
        return static_cast<const U*>(there);
    }

    struct Matrix {
        Dense w;
        int panels;
    };

    template <int USE> void times(const Matrix& a, const Codes& in, int n, const float* mean, float* out, int stride) {
        if (n == 1)
            launch(product<1, USE>, a.panels, 1, T, a.w, in, n, mean, out, stride);
        else if (n == 2)
            launch(product<2, USE>, a.panels, 1, T, a.w, in, n, mean, out, stride);
        else
            launch(product<8, USE>, a.panels, (n + 7) / 8, 32, a.w, in, n, mean, out, stride);
    }

    size_t plan(int n, byte* p);
    word chunk();
    void bring(int e);
    void room(int positions, int cache);
    void recall(int layer, int n, const Cache& c);
    void crowd(int layer, int n);
    void run(int count, const Group* group, int slots, int N);

    GpuModel m;
    int most = 0;
    size_t used = 0, size_ = 0; // bytes of a chunk
    int D, M, H, G, A, W, E, K; // as in the engine. A: dimensions of all heads, W: of a row with keys and values

    struct LayerPart {
        Matrix m[4];
        const float *n1, *z1, *n2, *z2, *ao, *zo, *zd, *nq, *nk, *limit, *fine;
        const int* up;
    };

    std::vector<LayerPart> layer;
    Matrix table{};
    const float *cos = nullptr, *sin = nullptr;
    Memory dense, small, work, pool, records;
    Pinned outbox, inbox, stages;
    size_t sent = 0; // bytes in the outbox
    std::vector<word> free_;
    size_t spare = 0; // chunks that conversations can still have. The others are for the experts of a row
    std::vector<Session> session;
    // Experts.
    std::vector<Expert> expert_;
    std::vector<int> here; // those on the GPU
    Uses use;
    int words = 0;         // of a record
    size_t largest = 0;
    Stage stage[STAGES];
    int turn_ = 0;
    int64_t uses = 0, copies = 0;
    bool complete = false; // all of them are there
    // Working space of a pass.
    float *x, *w, *unit, *units, *score = nullptr, *share = nullptr, *results = nullptr;
    int *ways, *picks = nullptr, *slots = nullptr, *owner = nullptr;
    byte *digit, *attention;
    size_t space = 0; // of the attention
    Codes in{}, mine{}, inner{}; // inputs of the rows, of the experts, and hidden units
    Row* row_;
    Group* group_ = nullptr;
    std::vector<Row> line;
    std::vector<int> path;
    // For the selection of tokens.
    Bounds bounds{};
    GpuQuery* query_;
    GpuPick* list_;
    int* found_;
    size_t lists = 0; // tokens in list_
};

template <class U> void spot(U*& p, size_t& at, byte* base, size_t n) {
    p = reinterpret_cast<U*>(base + at);
    at += (n * sizeof(U) + 255) / 256 * 256;
}

Device::Device(const GpuModel& model, int device) : Worker(device), m(model) {
    for (Stage& s : stage) check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    D = m.dim;
    M = m.hidden;
    H = m.heads;
    G = m.kv;
    A = H * m.head;
    W = A + 2 * G * m.head;
    E = m.experts;
    K = m.top;
    const size_t space = free_memory();
    size_t limit = m.memory ? std::min(space, size_t(m.memory)) : space;

    // The dense weights, as they are in the file.
    const size_t weights = size_t(m.to - m.from);
    dense = Memory(weights + 1024);
    used = weights + 1024;
    outbox = Pinned(SEND);
    for (size_t at = 0; at < weights; at += SEND) {
        const size_t n = std::min(SEND, weights - at);
        m.read(m.self, m.from + int64_t(at), n, outbox.p);
        up(dense.p + at, outbox.p, n);
        wait();
    }
    // Places of the panels and vectors.
    {
        const size_t V = size_t(4 * D + 2 * A + (E ? 0 : M) + 2 * G * m.head), S = size_t(2 * G) * size_t(m.head) / 4;
        std::vector<byte> b;
        const auto put = [&](const void* p, size_t n) {
            const size_t at = b.size();
            b.resize((at + n + 255) / 256 * 256);
            std::memcpy(b.data() + at, p, n);
            return at;
        };
        std::vector<size_t> at;
        const auto matrix = [&](const GpuMatrix& w) { at.push_back(w.panels ? put(w.tree, size_t(w.panels) * 4) : 0); };
        for (int l = 0; l < m.layers; l++) {
            const GpuLayer& y = m.layer[l];
            for (const auto& w : y.m) matrix(w);
            at.push_back(put(y.vectors, V * 4));
            at.push_back(put(y.limit, S * 4));
            at.push_back(put(y.fine, S * 4));
            at.push_back(put(y.up, S * 4));
        }
        matrix(m.table);
        const size_t turns = size_t(m.turns) * size_t(m.head / 2) * 4, c = put(m.cos, turns), s = put(m.sin, turns);
        small = Memory(b.size());
        used += b.size();
        for (size_t i = 0; i < b.size(); i += SEND) {
            const size_t n = std::min(SEND, b.size() - i);
            std::memcpy(outbox.p, b.data() + i, n);
            up(small.p + i, outbox.p, n);
            wait();
        }
        const auto floats = [&](size_t i) { return reinterpret_cast<const float*>(small.p + i); };
        size_t k = 0;
        const auto there = [&](const GpuMatrix& w) {
            const size_t i = at[k++];
            return Matrix{{dense.p - m.from, reinterpret_cast<const word*>(small.p + i), w.inputs, w.unit, w.base}, w.panels};
        };
        for (int l = 0; l < m.layers; l++) {
            LayerPart y{};
            for (int i = 0; i < 4; i++) y.m[i] = there(m.layer[l].m[i]);
            const float* v = floats(at[k++]);
            const auto take = [&](int n) { return (v += n) - n; };
            y.n1 = take(D);
            y.z1 = take(D);
            y.n2 = take(D);
            y.z2 = take(D);
            y.ao = take(A);
            y.zo = take(A);
            y.zd = E ? nullptr : take(M);
            y.nq = take(G * m.head);
            y.nk = take(G * m.head);
            y.limit = floats(at[k++]);
            y.fine = floats(at[k++]);
            y.up = reinterpret_cast<const int*>(small.p + at[k++]);
            layer.push_back(y);
        }
        table = there(m.table);
        cos = floats(c);
        sin = floats(s);
    }
    // Chunks: the cache of 256 positions and a panel with 13 bits per weight have to fit.
    size_ = std::max({size_t(G) * SEG * size_t(2 * m.head + 8), size_t(std::max(D, M)) * 60, size_t(1) << 18});
    size_ = (size_ + 255) / 256 * 256;
    int64_t experts = 0;
    for (int e = 0; e < E * m.layers; e++) {
        largest = std::max(largest, size_t(m.bytes[e]));
        experts += (m.bytes[e] + int64_t(size_) - 1) / int64_t(size_) + 1;
    }
    // A pass of many rows is faster for each of them, but needs more room. At least the experts of a row have to fit.
    const size_t set = E ? size_t(K + 1) * (largest / size_ + 2) : 0, least = size_t(m.layers) * 2 + set;
    most = 1024;
    while (most > 64 && used + plan(most, nullptr) * 4 + least * size_ > limit) most /= 2;
    const size_t bytes = plan(most, nullptr);
    work = Memory(bytes);
    used += bytes;
    plan(most, work.p);
    inbox = Pinned(std::max(size_t(most) * size_t(D) * 4, lists * sizeof(GpuPick)) + (size_t(1) << 20));
    if (E) {
        words = (2 * M + D) / R + 4 + (M + 1) / 2;
        const size_t n = size_t(E * m.layers) * size_t(words) * 4;
        records = Memory(n);
        used += n;
        expert_.resize(size_t(E * m.layers));
        use = Uses(expert_.size());
        largest = (largest + size_t(words) * 4 + 4095) / 4096 * 4096;
        stages = Pinned(largest * STAGES);
    }
    const size_t floor = used + least * size_;
    if (floor > (m.memory ? space : limit))
        throw std::runtime_error("the GPU does not have enough free memory for this model");
    limit = std::max(limit, floor); // a limit that is too small is raised
    const size_t talk = size_t(m.layers) * size_t((m.positions + SEG - 1) / SEG),
                 chunks = std::min((limit - used) / size_, size_t(experts) + talk);
    spare = chunks - set;
    pool = Memory(chunks * size_);
    used += chunks * size_;
    for (size_t i = chunks; i--;) free_.push_back(word(i));
    // If all experts fit, they are there from the start.
    if (E && chunks >= size_t(experts) + std::min(talk, size_t(m.layers) * 8))
        for (int e = 0; e < E * m.layers; e++) {
            if (e % E == 0 && m.plan) {
                std::vector<int> next(static_cast<size_t>(E));
                for (int i = 0; i < E; i++) next[size_t(i)] = e + i;
                m.plan(m.self, next.data(), E);
            }
            bring(e);
        }
    wait();
    copies = 0;
}

Device::~Device() {
    if (stream.s) cudaStreamSynchronize(stream.s);
}

// Working space for passes of up to n rows, from p on. Returns its size.
size_t Device::plan(int n, byte* p) {
    size_t at = 0;
    const auto codes = [&](Codes& c, int inputs, int columns) {
        c.wide = (columns + 7) / 8 * 8;
        spot(c.code, at, p, size_t(inputs / 4) * size_t(c.wide));
        spot(c.scale, at, p, size_t(c.wide));
        spot(c.zero, at, p, size_t(c.wide));
    };
    const size_t N = size_t(n);
    spot(row_, at, p, N);
    spot(ways, at, p, size_t(ROOM) * (ROOM + 1) / 2);
    spot(x, at, p, N * size_t(D));
    spot(w, at, p, N * size_t(W));
    spot(digit, at, p, N * size_t(2 * A));
    spot(unit, at, p, N * size_t(H));
    codes(in, std::max(D, A), n);
    const int users = E ? n * K + 7 * std::min(E, n * K) : n; // every expert starts at a multiple of eight
    spot(units, at, p, size_t(users) * size_t(M));
    codes(inner, M, users);
    if (E) {
        codes(mine, D, users);
        spot(results, at, p, size_t(users) * size_t(D));
        spot(score, at, p, N * size_t(E));
        spot(share, at, p, N * size_t(K));
        spot(picks, at, p, N * size_t(K));
        spot(slots, at, p, N * size_t(K));
        spot(owner, at, p, size_t(users));
        spot(group_, at, p, size_t(users));
    }
    space = size_t(H) * 6 * std::max(N * 512, size_t(m.turns) * 128);
    spot(attention, at, p, space);
    const size_t V = size_t(m.vocab), Q = QUERIES;
    lists = std::max(V, Q * LIST);
    bounds.tokens = m.vocab;
    spot(bounds.upper, at, p, Q * V);
    spot(bounds.lower, at, p, Q * V);
    spot(bounds.score, at, p, Q * V);
    spot(bounds.bar, at, p, Q);
    spot(query_, at, p, Q);
    spot(found_, at, p, Q);
    spot(list_, at, p, lists);
    return at;
}

// A free chunk. The expert that is used least makes room. What the GPU still has to do with it comes before the copy that
// overwrites it.
word Device::chunk() {
    if (free_.empty()) {
        int* worst = nullptr;
        for (int& e : here)
            if (!expert_[size_t(e)].wanted && (!worst || use[e] < use[*worst])) worst = &e;
        if (!worst) throw std::runtime_error("the memory of the GPU is full");
        Expert& e = expert_[size_t(*worst)];
        free_.insert(free_.end(), e.chunk, e.chunk + e.chunks);
        e.chunks = 0;
        *worst = here.back();
        here.pop_back();
        complete = false;
    }
    const word c = free_.back();
    free_.pop_back();
    return c;
}

// Copies an expert to the GPU. Its panels are not split, so every one lies in one chunk.
void Device::bring(int id) {
    Expert& e = expert_[size_t(id)];
    Stage& s = stage[turn_];
    byte* b = stages.p + size_t(turn_) * largest;
    turn_ = (turn_ + 1) % STAGES;
    if (s.busy) check(cudaEventSynchronize(s.done));
    s.busy = false;
    const size_t bytes = m.bytes[id];
    m.fetch(m.self, id, b);
    const Laid from(b, bytes, D, M, false);
    std::vector<word> record(static_cast<size_t>(words));
    e.chunks = 0;
    try {
        for (int p = 0, q; p < from.panels; p = q) {
            q = from.end(p, size_);
            if (e.chunks == PARTS || q == p) throw std::runtime_error("an expert is too large");
            const word c = chunk();
            e.chunk[e.chunks++] = c;
            up(pool.p + size_t(c) * size_, b + from.start(p), from.start(q) - from.start(p));
            from.place(record.data(), p, q, size_t(c) * size_);
        }
    } catch (...) {
        free_.insert(free_.end(), e.chunk, e.chunk + e.chunks);
        e.chunks = 0;
        throw;
    }
    std::memcpy(&record[size_t(from.panels)], b, from.head);
    // The head of the expert is not needed any more.
    std::memcpy(b, record.data(), size_t(words) * 4);
    up(records.p + size_t(id) * size_t(words) * 4, b, size_t(words) * 4);
    check(cudaEventRecord(s.done, stream.s));
    s.busy = true;
    here.push_back(id);
    copies++;
    complete = here.size() == expert_.size();
}

// Makes room for so many positions in a cache.
void Device::room(int positions, int cache) {
    Session& s = session[size_t(cache)];
    const int need = (positions + SEG - 1) / SEG;
    if (need <= s.have) return;
    const size_t more = size_t(need - s.have) * size_t(m.layers);
    if (need > s.length) throw std::runtime_error("the session is full");
    if (more > spare) throw std::runtime_error("the memory of the GPU is full");
    spare -= more;
    for (; s.have < need; s.have++)
        for (int l = 0; l < m.layers; l++) s.table[size_t(l) * size_t(s.length) + size_t(s.have)] = chunk();
    for (size_t i = 0; i < s.table.size(); i += SEND / 8)
        send(s.table.data() + i, std::min(SEND / 8, s.table.size() - i), s.there.p + i * 4);
}

const char* Device::copy(int from, int to, int positions) {
    return guard([&] {
        room(positions, to);
        const Session &a = session[size_t(from)], &b = session[size_t(to)];
        for (int i = 0; i * SEG < positions; i++)
            for (int l = 0; l < m.layers; l++)
                check(cudaMemcpyAsync(pool.p + size_t(b.table[size_t(l) * size_t(b.length) + size_t(i)]) * size_,
                                      pool.p + size_t(a.table[size_t(l) * size_t(a.length) + size_t(i)]) * size_, size_,
                                      cudaMemcpyDeviceToDevice, stream.s));
        wait();
    });
}

const char* Device::keep(int cache, int seen, const int32_t* row, int rows) {
    return guard([&] {
        const Session& s = session[size_t(cache)];
        const int* there = send(row, size_t(rows), ways);
        launch(move, G, m.layers, T, pool.p, size_, reinterpret_cast<const word*>(s.there.p), s.length, m.head, seen, there,
               rows);
        wait();
    });
}

const char* Device::read(int cache, int l, int j, bool value, int positions, int8_t* out, float* scale) {
    return guard([&] {
        const Session& s = session[size_t(cache)];
        const int n = m.head;
        const size_t part = size_t(SEG) * size_t(2 * n + 8);
        std::vector<byte> b(part);
        for (int i = 0; i < positions; i++) {
            const int p = i % SEG;
            if (!p) {
                const size_t c = s.table[size_t(l) * size_t(s.length) + size_t(i / SEG)];
                check(cudaMemcpy(b.data(), pool.p + c * size_ + size_t(j) * part, part, cudaMemcpyDeviceToHost));
            }
            const byte* from = b.data() + size_t(p / 32) * 32 * size_t(n) + (value ? size_t(SEG) * size_t(n) : 0);
            for (int d = 0; d < n; d++, out++)
                *out = int8_t(value ? from[size_t(p % 32 / 4) * 4 * size_t(n) + size_t(4 * d + p % 4)]
                                    : from[size_t(d / 4 * 128 + p % 32 * 4 + d % 4)]);
            std::memcpy(scale + i, b.data() + size_t(SEG) * 2 * size_t(n) + size_t((value ? SEG : 0) + p) * 4, 4);
        }
    });
}

// The layer's experts for n rows, with the help of the computer: it finds out which ones are needed, copies those that are
// missing and collects the rows of each. The results go to `slots`.
void Device::crowd(int l, int n) {
    int* pick = reinterpret_cast<int*>(inbox.p);
    down(pick, picks, size_t(n * K) * 4);
    wait();
    for (Stage& s : stage) s.busy = false;
    std::vector<int> count(size_t(E) + 1), first(static_cast<size_t>(E));
    for (int i = 0; i < n * K; i++)
        if (pick[i] >= 0) count[size_t(pick[i])]++;
    const int N = n > 2 ? 8 : 1; // rows of a block
    std::vector<int> need;
    int users = 0;
    for (int e = 0; e < E; e++) {
        first[size_t(e)] = users;
        users += (count[size_t(e)] + N - 1) / N * N;
        if (count[size_t(e)]) need.push_back(e);
    }
    std::vector<int> own(size_t(users), -1), slot(static_cast<size_t>(n * K)), next = first;
    for (int i = 0; i < n * K; i++) {
        if (pick[i] < 0) continue;
        const int s = next[size_t(pick[i])]++;
        own[size_t(s)] = i / K;
        slot[size_t(i)] = s;
    }
    send(slot.data(), slot.size(), slots);
    send(own.data(), own.size(), owner);
    launch(gather, (users + T - 1) / T, (D / 4 + 15) / 16, T, in, owner, users, D / 4, mine);
    uses += int64_t(need.size());
    // Those that are there come first. The others as far as they fit, together with the ones that are used with them.
    std::stable_partition(need.begin(), need.end(), [&](int e) { return expert_[size_t(l * E + e)].chunks > 0; });
    std::vector<int> missing;
    for (int e : need)
        if (!expert_[size_t(l * E + e)].chunks) missing.push_back(l * E + e);
    if (!missing.empty() && m.plan) m.plan(m.self, missing.data(), int(missing.size()));
    std::vector<Group> group;
    std::vector<int> wanted;
    const auto go = [&] {
        if (!group.empty()) run(int(group.size()), send(group.data(), group.size(), group_), users, N);
        group.clear();
        for (int e : wanted) expert_[size_t(e)].wanted = false;
        wanted.clear();
    };
    try {
        for (int e : need) {
            const int id = l * E + e;
            Expert& y = expert_[size_t(id)];
            if (!y.chunks) {
                try {
                    bring(id);
                } catch (const std::runtime_error&) {
                    if (group.empty()) throw;
                    go();
                    bring(id);
                }
            }
            y.wanted = true;
            use.add(id, float(count[size_t(e)]));
            wanted.push_back(id);
            for (int i = 0; i < count[size_t(e)]; i += N) {
                const int s = first[size_t(e)] + i;
                group.push_back({id, s, std::min(N, count[size_t(e)] - i), s});
            }
        }
        go();
    } catch (...) {
        for (int e : wanted) expert_[size_t(e)].wanted = false;
        throw;
    }
}

// Both products of some groups, whose results go to the first `slots` places. N: rows of a block. 0: the groups have one row
// each, and its inputs are those of the layer.
void Device::run(int count, const Group* group, int slots, int N) {
    const Experts e{pool.p, reinterpret_cast<const word*>(records.p), words, {2 * M / R, D / R}, {D, M}, false, 0};
    const Codes& from = N ? mine : in;
    if (N > 1)
        launch(expert<8, 0>, e.panels[0], count, 32, e, group, from, units, M);
    else
        launch(expert<1, 0>, e.panels[0], count, T, e, group, from, units, M);
    launch(quantise, slots, 1, T, units, M, M, nullptr, nullptr, inner);
    if (N > 1)
        launch(expert<8, 1>, e.panels[1], count, 32, e, group, inner, results, D);
    else
        launch(expert<1, 1>, e.panels[1], count, T, e, group, inner, results, D);
}

// The attention of n rows, as many at once as there is working space for.
void Device::recall(int l, int n, const Cache& c) {
    for (int r = 0, e; r < n; r = e) {
        int stride = 0;
        for (e = r; e < n; e++) {
            const int longer = std::max(stride, (line[size_t(e)].place + 4) / 4 * 4);
            if (e > r && size_t(e + 1 - r) * size_t(H) * 6 * size_t(longer) > space) break;
            stride = longer;
        }
        const Attend a{digit, unit, w, W, H, H / G, l, 1.f / sqrtf(float(m.head)), reinterpret_cast<float*>(attention),
                       attention + size_t(e - r) * size_t(H) * 4 * size_t(stride), stride};
        if (m.head == 64)
            launch(attend<16>, H, e - r, T, a, c, r);
        else
            launch(attend<32>, H, e - r, T, a, c, r);
    }
}

const char* Device::pass(const GpuRow* row, int n, const float* from, const int32_t* cancel) {
    return guard([&] {
        wait(); // for what an interrupted pass has left
        use.fade(n);
        line.clear();
        path.clear();
        for (int r = 0; r < n; r++) room(row[r].place + 1, row[r].cache);
        for (int r = 0; r < n; r++) {
            const GpuRow& y = row[r];
            const Session& s = session[size_t(y.cache)];
            line.push_back({reinterpret_cast<const word*>(s.there.p), s.length, y.pos, y.place, y.seen,
                            y.way ? int(path.size()) : -1});
            if (y.way) path.insert(path.end(), y.way, y.way + (y.pos + 1 - y.seen));
        }
        send(line.data(), line.size(), row_);
        send(path.data(), path.size(), ways);
        send(from, size_t(n) * size_t(D), x);
        const Cache c{pool.p, size_, row_, ways};
        const bool alone = complete && n <= 4; // the GPU goes on without waiting for the computer
        Collect more{};
        for (int l = 0; l < m.layers; l++) {
            if (cancel && *static_cast<const volatile int32_t*>(cancel)) throw std::runtime_error("cancelled");
            const LayerPart& y = layer[size_t(l)];
            launch(normalise, n, 1, T, x, D, more, y.n1, y.z1, m.eps, in);
            times<SET>(y.m[0], in, n, nullptr, w, W);
            launch(turn, H + G, n, 32,
                   Turn{w, W, H, H / G, m.head, l, y.nq, y.nk, cos, sin, m.eps, y.limit, y.fine, y.up, digit, unit}, c);
            recall(l, n, c);
            launch(quantise, n, 1, T, w, W, A, y.ao, y.zo, in);
            times<ADD>(y.m[1], in, n, nullptr, x, D);
            more = {};
            launch(normalise, n, 1, T, x, D, more, y.n2, y.z2, m.eps, in);
            if (!E) {
                times<GATE>(y.m[2], in, n, y.zd, units, M);
                launch(quantise, n, 1, T, units, M, M, nullptr, nullptr, inner);
                times<ADD>(y.m[3], inner, n, nullptr, x, D);
                continue;
            }
            times<SET>(y.m[2], in, n, nullptr, score, E);
            launch(choose, n, 1, T, score, E, K, m.share, l * E, picks, share, alone ? group_ : nullptr);
            if (alone)
                run(n * K, group_, n * K, 0);
            else
                crowd(l, n);
            more = {results, share, alone ? nullptr : slots, K};
        }
        if (more.sent) launch(collect, n, 1, T, x, D, more);
        float* to = reinterpret_cast<float*>(inbox.p);
        const size_t wide = size_t(D);
        for (int r = 0, e; r < n; r = e) { // neighbours together
            for (e = r + 1; e < n && !row[e].out == !row[r].out;) e++;
            if (row[r].out) down(to + size_t(r) * wide, x + size_t(r) * wide, size_t(e - r) * wide * 4);
        }
        wait();
        for (int r = 0; r < n; r++)
            if (row[r].out) std::memcpy(row[r].out, to + size_t(r) * wide, wide * 4);
    });
}

const char* Device::select(const int8_t* digits, const GpuQuery* query, int rows, int k, GpuPick* out, int room,
                           int* count) {
    return guard([&] {
        wait();
        const int many = int(std::min(size_t(QUERIES), lists / size_t(room)));
        if (room > m.vocab || !many) throw std::runtime_error("invalid selection");
        std::vector<word> code;
        for (int at = 0, n; at < rows; at += n) {
            n = std::min(many, rows - at);
            Codes q = in;
            q.wide = (2 * n + 7) / 8 * 8;
            code.assign(size_t(D / 4) * size_t(q.wide), 0);
            for (int c = 0; c < 2 * n; c++) {
                const int8_t* from = digits + size_t(2 * at + c) * size_t(D);
                for (int d = 0; d < D; d++)
                    code[size_t(d / 4) * size_t(q.wide) + size_t(c)] |= word(from[d] + 128) << (d % 4 * 8);
            }
            send(code.data(), code.size(), q.code);
            const std::vector<int> zero(size_t(q.wide), 128);
            send(zero.data(), zero.size(), q.zero);
            send(query + at, size_t(n), query_);
            const std::vector<int> none(size_t(n), -0x7FFFFFFF);
            send(none.data(), none.size(), bounds.bar);
            if (n == 1)
                launch(bound<2>, table.panels, 1, T, table.w, m.names, q, query_, n, bounds);
            else
                launch(bound<8>, table.panels, (2 * n + 7) / 8, 32, table.w, m.names, q, query_, n, bounds);
            launch(pick, n, 1, 512, bounds, k, list_, room, found_);
            const size_t bytes = size_t(n) * size_t(room) * sizeof(GpuPick);
            down(inbox.p, list_, bytes);
            down(inbox.p + bytes, found_, size_t(n) * 4);
            wait();
            std::memcpy(out + size_t(at) * size_t(room), inbox.p, bytes);
            std::memcpy(count + at, inbox.p + bytes, size_t(n) * 4);
        }
    });
}

// ----------------------------------------------------------------------------------- some experts for a computer, see Aide
class Helper final : public Aide, Worker {
public:
    Helper(const AideModel& model, int device)
        : Worker(device), m(model), sizes(m.bytes, m.bytes + m.count), D(m.dim), M(m.hidden) {
        m.bytes = sizes.data();
        check(cudaStreamCreate(&road.s));
        size_t largest = 0;
        for (int e = 0; e < m.count; e++) largest = std::max(largest, size_t(m.bytes[e]));
        // Chunks: a panel with 13 bits per weight has to fit.
        widest = size_t(std::max(D, M)) * 60;
        size_ = (std::max({4 * widest, size_t(1) << 18}) + 255) / 256 * 256;
        words = (2 * M + D) / R + 4 + (m.sized ? M : M / 2);
        const size_t space = free_memory(), list = size_t(m.count) * size_t(words) * 4;
        const auto fixed = [&](size_t limit) { // everything besides the experts. More rows at once need more
            int n = 2048;
            while (n > 256 && list + plan(n, nullptr) > limit / 8) n /= 2;
            return list + plan(n, nullptr);
        };
        const size_t least = fixed(0) + 8 * parts(largest) * size_, limit = m.memory ? std::max(least, size_t(m.memory)) : space;
        if (space < least) throw std::runtime_error("the GPU does not have enough free memory for experts");
        used = fixed(std::min(limit, space));
        work = Memory(used - list);
        plan(most_, work.p);
        records = Memory(list);
        size_t all = 0;
        for (int e = 0; e < m.count; e++) all += parts(m.bytes[e]);
        const size_t chunks = std::min((std::min(limit, space) - used) / size_, all);
        pool = Memory(chunks * size_);
        used += chunks * size_;
        for (size_t i = chunks; i--;) free_.push_back(word(i));
        there.resize(size_t(m.count));
        outbox = Pinned(sent);
        inbox = Pinned(size_t(most_) * size_t(D) * 4);
        stage = Pinned(largest + size_t(words) * 4);
    }

    ~Helper() override {
        for (const Stream* s : {&stream, &road})
            if (s->s) cudaStreamSynchronize(s->s);
    }

    const char* name() override { return title.c_str(); }

    int most() override { return most_; }

    void stats(int64_t out[2]) override {
        out[0] = int64_t(used);
        out[1] = here;
    }

    bool fits(int id) override { return parts(m.bytes[id]) <= free_.size(); }

    const char* bring(int id, const byte* p) override {
        return guard([&] {
            const Laid from(p, m.bytes[id], D, M, m.sized);
            const auto send = [&](void* to, const void* b, size_t n) {
                check(cudaMemcpyAsync(to, b, n, cudaMemcpyHostToDevice, road.s));
            };
            std::vector<word>& its = there[size_t(id)];
            word* const record = reinterpret_cast<word*>(stage.p);
            byte* const copy = stage.p + size_t(words) * 4;
            try {
                for (int i = 0, q; i < from.panels; i = q) {
                    q = from.end(i, size_);
                    if (q == i || free_.empty()) throw std::runtime_error("the memory of the GPU is full");
                    const size_t c = free_.back(), at = from.start(i), n = from.start(q) - at;
                    its.push_back(word(c));
                    free_.pop_back();
                    std::memcpy(copy + at, p + at, n);
                    send(pool.p + c * size_, copy + at, n);
                    from.place(record, i, q, c * size_);
                }
                std::memcpy(record + from.panels, p, from.head);
                send(records.p + size_t(id) * size_t(words) * 4, record, size_t(words) * 4);
                check(cudaStreamSynchronize(road.s));
            } catch (...) {
                cudaStreamSynchronize(road.s);
                drop(id);
                throw;
            }
            here++;
        });
    }

    void drop(int id) override {
        std::vector<word>& its = there[size_t(id)];
        here -= !its.empty();
        free_.insert(free_.end(), its.begin(), its.end());
        its.clear();
    }

    const char* start(const byte* codes, const float* scale, const int32_t* zero, int rows, AideJob* job, int jobs) override {
        return guard([&] {
            int all = 0, eights = 0;
            for (const AideJob* j = job; j < job + jobs; j++) all += j->count, eights += (j->count + 7) / 8;
            const int N = 2 * eights < all ? 8 : 1; // rows of a block. Blocks that are nearly empty are not worth it
            int places = 0, groups = 0, count = 0;
            const Input to = lay(outbox.p), its = lay(input);
            number_.assign(size_t(rows), -1); // only the rows that somebody needs go there
            const auto send = [&](int row) {
                int& n = number_[size_t(row)];
                if (n < 0) {
                    n = count++;
                    to.scale[n] = scale[row];
                    to.zero[n] = zero[row];
                    std::memcpy(to.code + size_t(n) * size_t(D / 4), codes + size_t(row) * size_t(D), size_t(D));
                }
                return n;
            };
            for (AideJob* j = job; j < job + jobs; j++) {
                j->place = places;
                const int c = (j->count + N - 1) / N * N;
                if (places + c > most_) throw std::runtime_error("too many rows for the GPU");
                for (int k = 0; k < c; k++) to.row[places + k] = k < j->count ? send(j->row[k]) : -1;
                for (int k = 0; k < c; k += N) to.group[groups++] = {j->expert, places + k, std::min(N, j->count - k), places + k};
                places += c;
            }
            up(input, outbox.p, size_t(reinterpret_cast<byte*>(to.code) - outbox.p) + size_t(count) * size_t(D));
            launch(deal, (places + T - 1) / T, (D / 4 + 15) / 16, T, its.code, its.scale, its.zero, its.row, places, D / 4, mine);
            const Experts e{pool.p, reinterpret_cast<const word*>(records.p), words, {2 * M / R, D / R}, {D, M}, m.sized, m.limit};
            if (N > 1)
                launch(expert<8, 0>, e.panels[0], groups, 32, e, its.group, mine, units, M);
            else
                launch(expert<1, 0>, e.panels[0], groups, T, e, its.group, mine, units, M);
            launch(quantise, places, 1, T, units, M, M, nullptr, nullptr, inner);
            if (N > 1)
                launch(expert<8, 1>, e.panels[1], groups, 32, e, its.group, inner, results, D);
            else
                launch(expert<1, 1>, e.panels[1], groups, T, e, its.group, inner, results, D);
            down(inbox.p, results, size_t(places) * size_t(D) * 4);
        });
    }

    const char* finish(const float** out) override {
        *out = reinterpret_cast<const float*>(inbox.p);
        return guard([&] { check(cudaStreamSynchronize(stream.s)); });
    }

private:
    struct Input { // of a call, one after the other. The codes are the last ones
        int* row;
        Group* group;
        float* scale;
        int* zero;
        word* code;
    };

    size_t parts(size_t bytes) const { return bytes / (size_ - widest) + 1; } // so many chunks are enough for an expert

    Input lay(byte* p) {
        Input o;
        size_t at = 0;
        spot(o.row, at, p, size_t(most_));
        spot(o.group, at, p, size_t(most_));
        spot(o.scale, at, p, size_t(most_));
        spot(o.zero, at, p, size_t(most_));
        spot(o.code, at, p, size_t(most_) * size_t(D / 4));
        sent = at;
        return o;
    }

    // Working space for so many places, from p on. Returns its size.
    size_t plan(int n, byte* p) {
        size_t at = 0;
        const auto codes = [&](Codes& c, int inputs) {
            c.wide = n;
            spot(c.code, at, p, size_t(inputs / 4) * size_t(n));
            spot(c.scale, at, p, size_t(n));
            spot(c.zero, at, p, size_t(n));
        };
        most_ = n;
        lay(nullptr);
        spot(input, at, p, sent);
        codes(mine, D);
        spot(units, at, p, size_t(n) * size_t(M));
        codes(inner, M);
        spot(results, at, p, size_t(n) * size_t(D));
        return at;
    }

    AideModel m;
    std::vector<uint32_t> sizes; // its bytes
    int D, M, most_ = 0, words = 0;
    Stream road; // for experts that come while the others are used
    size_t size_ = 0, widest = 0, used = 0, sent = 0; // bytes of a chunk, of a panel at most, in use, of the inputs
    Memory work, records, pool;
    Pinned outbox, inbox, stage;
    std::vector<int> number_; // of a row among those that are sent, or -1
    std::vector<word> free_;
    std::vector<std::vector<word>> there; // chunks of every expert
    std::atomic<int> here{0};
    byte* input = nullptr;
    Codes mine{}, inner{};
    float *units = nullptr, *results = nullptr;
};

template <class U, class Model, class Base> const char* made(const Model* m, int device, Base** out) {
    static std::string message;
    try {
        *out = new U(*m, device);
        return nullptr;
    } catch (const std::exception& e) {
        message = e.what();
        return message.c_str();
    }
}
} // namespace

extern "C" const char* zd_gpu(const GpuModel* m, int device, Gpu** out) { return made<Device>(m, device, out); }
extern "C" const char* zd_aide(const AideModel* m, int device, Aide** out) { return made<Helper>(m, device, out); }
