// The kernels that take most of the time, for x86-64 CPUs. This file is compiled three times: for AVX2, for AVX-VNNI and
// for AVX-512 with VNNI. All give the same numbers. The other kernels are those for 64-bit ARM, see x86.hpp.
#if defined(__x86_64__)
#include "fours.hpp"
#include "grid.hpp"
#include "lanes.hpp"
#include "unroll.hpp"
#include <cstring>
#if defined(__AVX512VNNI__)
#define LEVEL avx512
#elif defined(__AVXVNNI__)
#define LEVEL avxvnni
#else
#define LEVEL avx2
#include <cpuid.h>
#include <cstdlib>
#endif

namespace zd {
struct Kernels {
    const char* name;
    decltype(&grid_dot) dot;
    decltype(&fours_dot) fours;
    decltype(&neon_scores) cache;
    decltype(Isa::tiles) tiles, scores, pairs;
};
extern const Kernels avx2, avxvnni, avx512;

// Nothing in here is visible in other files, because these may run on a CPU without the instructions.
namespace {
constexpr int least(int a, int b) { return a < b ? a : b; }

inline uint32_t word(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline __m128i sixteen(const uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }

#if defined(__AVX512VNNI__)
using V = __m512i;
inline V load(const void* p) { return _mm512_loadu_si512(p); }
inline void store(void* p, V v) { _mm512_storeu_si512(p, v); }
inline V four(const void* p) { return _mm512_set1_epi32(int32_t(word(p))); }
inline V bytes(int v) { return _mm512_set1_epi8(char(v)); }
inline V plus(V a, V b) { return _mm512_add_epi32(a, b); }
inline V twice(V a) { return _mm512_add_epi8(a, a); }
template <int N> inline V left(V a) { return _mm512_slli_epi16(a, N); }
template <int N> inline V right(V a) { return _mm512_srli_epi16(a, N); }
template <int N> inline V turn(V a) { return _mm512_shuffle_epi32(a, _MM_PERM_ENUM(N)); }
inline V both(V a, V b) { return _mm512_and_si512(a, b); }
inline V odd(V a, V b, V c) { return _mm512_ternarylogic_epi64(a, b, c, 0x96); }
inline V with(V a, V b, V mask) { return _mm512_ternarylogic_epi64(a, b, mask, 0xf8); }    // a | (b & mask)
inline V select(V mask, V a, V b) { return _mm512_ternarylogic_epi64(mask, a, b, 0xca); }  // mask ? a : b
inline V inverse(V mask, V a, V b) { return _mm512_ternarylogic_epi64(mask, a, b, 0xc5); } // mask ? a : ~b
inline V lane(V f, V q, V one) {
    const V t = select(one, q, f);
    return select(one, f, twice(t));
}
inline __m256i half(V a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

// 16 bytes from every place, side by side.
inline V side(const uint8_t* const* p, size_t at) {
    V v = _mm512_castsi128_si512(sixteen(p[0] + at));
    v = _mm512_mask_broadcast_i32x4(v, 0x00f0, sixteen(p[1] + at));
    v = _mm512_mask_broadcast_i32x4(v, 0x0f00, sixteen(p[2] + at));
    return _mm512_mask_broadcast_i32x4(v, 0xf000, sixteen(p[3] + at));
}

// The same for 4 bytes, each four times.
inline V words(const int8_t* const* p) {
    const auto at = [&](int i) { return _mm_loadu_si32(p[i]); };
    V v = _mm512_broadcastd_epi32(at(0));
    v = _mm512_mask_broadcastd_epi32(v, 0x00f0, at(1));
    v = _mm512_mask_broadcastd_epi32(v, 0x0f00, at(2));
    return _mm512_mask_broadcastd_epi32(v, 0xf000, at(3));
}

// The inverse of side() for four registers: to[i] has the parts of place i.
inline void apart(const V* v, V* to) {
    const V a = _mm512_shuffle_i32x4(v[0], v[1], 0x88), b = _mm512_shuffle_i32x4(v[0], v[1], 0xdd),
            c = _mm512_shuffle_i32x4(v[2], v[3], 0x88), d = _mm512_shuffle_i32x4(v[2], v[3], 0xdd);
    to[0] = _mm512_shuffle_i32x4(a, c, 0x88);
    to[1] = _mm512_shuffle_i32x4(b, d, 0x88);
    to[2] = _mm512_shuffle_i32x4(a, c, 0xdd);
    to[3] = _mm512_shuffle_i32x4(b, d, 0xdd);
}

inline V size(V a) { return _mm512_abs_epi8(a); }
// a with the sign of b. a is not -128, and it does not matter where b is 0.
inline V sign(V a, V b) { return _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(b), _mm512_setzero_si512(), a); }
inline bool zero(V a) { return !_mm512_test_epi64_mask(a, a); }
inline V most(V a, V b) { return _mm512_max_epu8(a, b); }
#else
using V = __m256i;
inline V load(const void* p) { return _mm256_loadu_si256(static_cast<const V*>(p)); }
inline void store(void* p, V v) { _mm256_storeu_si256(static_cast<V*>(p), v); }
inline V four(const void* p) { return _mm256_set1_epi32(int32_t(word(p))); }
inline V bytes(int v) { return _mm256_set1_epi8(char(v)); }
inline V plus(V a, V b) { return _mm256_add_epi32(a, b); }
inline V twice(V a) { return _mm256_add_epi8(a, a); }
template <int N> inline V left(V a) { return _mm256_slli_epi16(a, N); }
template <int N> inline V right(V a) { return _mm256_srli_epi16(a, N); }
template <int N> inline V turn(V a) { return _mm256_shuffle_epi32(a, N); }
inline V both(V a, V b) { return _mm256_and_si256(a, b); }
inline V odd(V a, V b, V c) { return _mm256_xor_si256(_mm256_xor_si256(a, b), c); }
inline V with(V a, V b, V mask) { return _mm256_or_si256(a, _mm256_and_si256(b, mask)); }
inline V select(V mask, V a, V b) { return _mm256_or_si256(_mm256_and_si256(a, mask), _mm256_andnot_si256(mask, b)); }
inline V inverse(V mask, V a, V b) { // b | mask has no zeros where mask is set
    return _mm256_xor_si256(_mm256_or_si256(mask, b), _mm256_or_si256(_mm256_andnot_si256(a, mask), _mm256_andnot_si256(mask, bytes(-1))));
}
inline V lane(V f, V q, V one) {
    const V t = _mm256_add_epi8(f, both(q, one));
    return _mm256_sub_epi8(twice(t), both(f, one));
}
inline __m256i half(V a) { return a; }

inline V side(const uint8_t* const* p, size_t at) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(sixteen(p[0] + at)), sixteen(p[1] + at), 1);
}

inline V words(const int8_t* const* p) {
    return _mm256_set_m128i(_mm_set1_epi32(int32_t(word(p[1]))), _mm_set1_epi32(int32_t(word(p[0]))));
}

// The inverse of side() for four registers: to[2*i] and to[2*i+1] have the parts of place i.
inline void apart(const V* v, V* to) {
    to[0] = _mm256_permute2x128_si256(v[0], v[1], 0x20);
    to[1] = _mm256_permute2x128_si256(v[2], v[3], 0x20);
    to[2] = _mm256_permute2x128_si256(v[0], v[1], 0x31);
    to[3] = _mm256_permute2x128_si256(v[2], v[3], 0x31);
}

inline V size(V a) { return _mm256_abs_epi8(a); }
inline V sign(V a, V b) { return _mm256_sign_epi8(a, b); }
inline bool zero(V a) { return _mm256_testz_si256(a, a); }
inline V most(V a, V b) { return _mm256_max_epu8(a, b); }
#endif
constexpr int W = sizeof(V) / 16,  // blocks at a time, one in every 128 bits
    M = 128 / sizeof(V),           // registers for 32 columns
    ROWS = sizeof(V) == 64 ? 4 : 2; // rows at a time

// Sums of products of unsigned and signed bytes.
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
constexpr bool WHOLE = true; // in 32 bits
#if defined(__AVX512VNNI__)
inline V add(V sum, V a, V b) { return _mm512_dpbusd_epi32(sum, a, b); }
#else
inline V add(V sum, V a, V b) { return _mm256_dpbusd_avx_epi32(sum, a, b); }
#endif
inline V wide(V sum) { return sum; }
#else
// Two products in 16 bits. These are below 2^15 if a is below 128, or if b is at most 64.
constexpr bool WHOLE = false;
inline V add(V sum, V a, V b) { return _mm256_add_epi16(sum, _mm256_maddubs_epi16(a, b)); }
inline V wide(V sum) { return _mm256_madd_epi16(sum, _mm256_set1_epi16(1)); }
#endif
inline V more(V sum, V a, V b) { return WHOLE ? add(sum, a, b) : plus(sum, wide(add(bytes(0), a, b))); }

// Weights of the large models. The lanes of blocks with more bits than this are split into two digits, the lower one
// with 7 bits.
constexpr int DIGIT = WHOLE ? 8 : 7;
// So many products of one place fit into one sum.
template <int B> constexpr int ROOM = WHOLE ? INT32_MAX : 32767 / (256 * ((1 << (B < 7 ? B : 7)) - 1));
// The sum of x*t*(2y+1) is 2t times that of x*(y+2^(b-1)), plus this times the sum of x.
template <int B, int T> constexpr int64_t REST = -T * ((int64_t(1) << B) - 1);

// y+2^(b-1) of the blocks at p: the lower digits in o, the others in h.
template <int B> inline __attribute__((always_inline)) void lanes(const uint8_t* const* p, V* o, V* h) {
    if constexpr (B == 2) { // the most frequent ones in experts: all parities at once, from the packed bits
        const V a = side(p, 0), before = turn<0x93>(a), after = turn<0x39>(a), x = with(twice(a), right<7>(before), bytes(1)),
                y = select(bytes(0x3f), right<2>(a), left<6>(after)), z = select(bytes(0x1f), right<3>(a), left<5>(after)),
                q = odd(x, y, z), // the parity is the sign
            even = bytes(0x55), three = bytes(3), f[2] = {inverse(even, a, twice(q)), inverse(even, right<1>(a), q)};
        UNROLL
        for (int j = 0; j < 2; j++) {
            o[j] = both(f[j], three);
            o[2 + j] = both(right<2>(f[j]), three);
            o[4 + j] = both(right<4>(f[j]), three);
            o[6 + j] = both(right<6>(f[j]), three);
        }
        return;
    }
    constexpr int L = B > 8 ? 6 : B - 1;
    V v[L], f[8];
    for (int i = 0; i < L; i++) v[i] = side(p, size_t(16 * i));
    spread<L>(v, f);
    const V one = bytes(1), before = turn<0x93>(f[7]), after[3] = {turn<0x39>(f[0]), turn<0x39>(f[1]), turn<0x39>(f[2])};
    UNROLL
    for (int j = 0; j < 8; j++)
        o[j] = lane(f[j], odd(j ? f[j - 1] : before, j < 6 ? f[j + 2] : after[j - 6], j < 5 ? f[j + 3] : after[j - 5]), one);
    if constexpr (B == 8 && DIGIT < 8)
        for (int j = 0; j < 8; j++) {
            h[j] = both(right<7>(o[j]), one);
            o[j] = both(o[j], bytes(127));
        }
    if constexpr (B > 8) {
        V w[B - 7];
        for (int i = 0; i < B - 7; i++) w[i] = side(p, size_t(16 * (L + i)));
        spread<B - 7>(w, h);
    }
}

// The three parts are sums of lanes with t = 2, with t = 3 and of second digits.
inline void close(const __m256i (*sum)[4], uint32_t fix, int32_t* acc) {
    for (int j = 0; j < 4; j++) {
        __m256i v = _mm256_add_epi32(_mm256_slli_epi32(sum[0][j], 2), _mm256_slli_epi32(sum[2][j], 9));
        v = _mm256_add_epi32(v, _mm256_mullo_epi32(sum[1][j], _mm256_set1_epi32(6)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + 8 * j), _mm256_add_epi32(v, _mm256_set1_epi32(int32_t(fix))));
    }
}

void one(const Tree& t, int panel, const Row& x, int32_t* acc, int from, int to) {
    static constexpr int8_t none[4] = {};
    V sum[3][8] = {};
    uint32_t fix = 0;
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        constexpr size_t S = 16 * (B - 1);
        const int8_t *y = x.x + 4 * first, *z = x.rest + 4 * first;
        const int32_t* all = x.sum + first;
        uint32_t s = 0;
        for (int i = 0; i < n;) {
            V part[8] = {};
            const auto step = [&](int c) { // c blocks. The others get zeros.
                const uint8_t* q[W];
                const int8_t *u[W], *r[W];
                uint32_t some = 0;
                UNROLL
                for (int j = 0; j < W; j++) {
                    const bool here = j < c;
                    const size_t g = here ? group[i + j] : 0;
                    q[j] = here ? p + size_t(i + j) * S : p;
                    u[j] = here ? y + 4 * g : none;
                    r[j] = here ? z + 4 * g : none;
                    some |= word(r[j]);
                    s += here ? uint32_t(all[g]) : 0;
                }
                V o[8], h[8];
                lanes<B>(q, o, h);
                const V v = words(u);
                UNROLL
                for (int j = 0; j < 8; j++) part[j] = add(part[j], o[j], v);
                if constexpr (B > DIGIT)
                    for (int j = 0; j < 8; j++) sum[2][j] = more(sum[2][j], h[j], v);
                if (__builtin_expect(some != 0, 0)) {
                    const V w = words(r);
                    for (int j = 0; j < 8; j++) sum[T - 2][j] = more(sum[T - 2][j], o[j], w);
                    if constexpr (B > DIGIT)
                        for (int j = 0; j < 8; j++) sum[2][j] = more(sum[2][j], h[j], w);
                }
            };
            int k = 0;
            for (; k < ROOM<B> && i + W <= n; k++, i += W) step(W);
            if (k < ROOM<B> && i < n) {
                step(n - i);
                i = n;
            }
            UNROLL
            for (int j = 0; j < 8; j++) sum[T - 2][j] = plus(sum[T - 2][j], wide(part[j]));
        }
        fix += s * uint32_t(REST<B, T>);
    }, from, to);
    __m256i own[3][4];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) {
            const __m256i a = half(sum[i][2 * j]), b = half(sum[i][2 * j + 1]);
            own[i][j] = _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
        }
    close(own, fix, acc);
}

// Unpacked blocks times N rows, into sum [rows][32]. all: the sums of the inputs.
template <int N, int K>
void use(const uint8_t* w, const uint8_t* group, int n, int first, const Row* x, int32_t (*sum)[R], uint32_t* all) {
    for (int i = 0; i < n;) {
        V part[N][M] = {};
        for (int k = 0; k < K && i < n; k++, i++, w += 128) {
            const size_t g = size_t(first) + group[i];
            V v[M];
            UNROLL
            for (int j = 0; j < M; j++) v[j] = load(w + sizeof(V) * size_t(j));
            UNROLL
            for (int r = 0; r < N; r++) {
                const V c = four(x[r].x + 4 * g);
                UNROLL
                for (int j = 0; j < M; j++) part[r][j] = add(part[r][j], v[j], c);
                all[r] += uint32_t(x[r].sum[g]);
                if (__builtin_expect(word(x[r].rest + 4 * g) != 0, 0)) {
                    const V u = four(x[r].rest + 4 * g);
                    for (int j = 0; j < M; j++) {
                        int32_t* to = sum[r] + R / M * j;
                        store(to, more(load(to), v[j], u));
                    }
                }
            }
        }
        for (int r = 0; r < N; r++)
            for (int j = 0; j < M; j++) {
                int32_t* to = sum[r] + R / M * j;
                store(to, plus(load(to), wide(part[r][j])));
            }
    }
}

void dot(const Tree& t, int panel, int rows, const Row* x, int32_t* acc, int from, int to) {
    if (rows == 1) {
        one(t, panel, *x, acc, from, to);
        return;
    }
    constexpr int SOME = 64;
    alignas(64) int32_t sum[3][FEW][R];
    uint32_t fix[FEW] = {};
    for (auto& s : sum) std::memset(s, 0, size_t(rows) * sizeof s[0]);
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        constexpr size_t S = 16 * (B - 1);
        uint32_t all[2][FEW] = {}; // the second one is not used
        for (int b = 0; b < n; b += SOME) {
            alignas(64) uint8_t w[2][(SOME + W) * 128];
            const int c = least(SOME, n - b);
            for (int i = 0; i < c; i += W) {
                const uint8_t* q[W];
                for (int j = 0; j < W; j++) q[j] = p + size_t(b + (i + j < c ? i + j : i)) * S;
                V o[8], h[8];
                lanes<B>(q, o, h);
                const auto put = [&](const V* v, uint8_t* to) {
                    V a[4], e[4];
                    apart(v, a);
                    apart(v + 4, e);
                    for (int j = 0; j < 4; j++) {
                        // AVX-512: the halves of block j. AVX2: the quarters of the blocks 0 and 1.
                        const int at = W == 4 ? 128 * j : 128 * (j / 2) + 32 * (j % 2);
                        store(to + at, a[j]);
                        store(to + at + 64, e[j]);
                    }
                };
                put(o, w[0] + 128 * i);
                if constexpr (B > DIGIT) put(h, w[1] + 128 * i);
            }
            for (int r = 0; r < rows; r += ROWS)
                for (int d = 0; d < (B > DIGIT ? 2 : 1); d++) {
                    const auto go = [&]<int N>() {
                        use<N, ROOM<B>>(w[d], group + b, c, first, x + r, sum[d ? 2 : T - 2] + r, all[d] + r);
                    };
                    const int left = rows - r;
                    if (left == 1)
                        go.template operator()<1>();
                    else if (left == 2 || ROWS == 2)
                        go.template operator()<2>();
                    else if (left == 3)
                        go.template operator()<3>();
                    else
                        go.template operator()<ROWS>();
                }
        }
        for (int r = 0; r < rows; r++) fix[r] += all[0][r] * uint32_t(REST<B, T>);
    }, from, to);
    for (int r = 0; r < rows; r++) {
        __m256i own[3][4];
        for (int i = 0; i < 3; i++) std::memcpy(own[i], sum[i][r], sizeof own[i]);
        close(own, fix[r], acc + R * r);
    }
}

// Codes of 8 bits times signed weights. Blocks of zeros are left out. With 16-bit sums those with a weight beyond 64 take
// twice as long.
void tiles(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc) {
    const size_t groups = k / 4;
    alignas(32) uint16_t list[2][GROUPS + 1];
    for (size_t n = 0; n < panels; n++, w += groups * 128) {
        size_t count[2] = {};
        for (size_t g = 0; g < groups; g++) {
            V m = size(load(w + 128 * g));
            for (size_t j = 1; j < M; j++) m = most(m, size(load(w + 128 * g + sizeof(V) * j)));
            bool big = false;
#if !defined(__AVX512VNNI__) && !defined(__AVXVNNI__)
            big = _mm256_movemask_epi8(_mm256_cmpeq_epi8(most(m, bytes(65)), m));
#endif
            list[big][count[big]] = uint16_t(g);
            count[big] += !zero(m);
        }
        for (int r = 0; r < rows; r += R, acc += R * R)
            for (int i = 0; i < least(R, rows - r); i += ROWS) {
                V a[ROWS][M] = {};
                const uint8_t* x = xp + size_t(r) * k + 4 * i;
                for (size_t c = 0; c < count[0]; c++) {
                    const size_t g = size_t(list[0][c]) * 128;
                    V u[ROWS];
                    UNROLL
                    for (int s = 0; s < ROWS; s++) u[s] = four(x + g + 4 * s);
                    UNROLL
                    for (int j = 0; j < M; j++) {
                        const V v = load(w + g + sizeof(V) * size_t(j));
                        UNROLL
                        for (int s = 0; s < ROWS; s++) a[s][j] = more(a[s][j], u[s], v);
                    }
                }
#if !defined(__AVX512VNNI__) && !defined(__AVXVNNI__)
                const V even = _mm256_set1_epi16(255);
                for (size_t c = 0; c < count[1]; c++) {
                    const size_t g = size_t(list[1][c]) * 128;
                    UNROLL
                    for (int s = 0; s < 2; s++) {
                        const V u = four(x + g + 4 * s), e = both(even, u), o = _mm256_andnot_si256(even, u);
                        UNROLL
                        for (int j = 0; j < 4; j++) {
                            const V v = load(w + g + 32 * j);
                            a[s][j] = more(more(a[s][j], e, v), o, v);
                        }
                    }
                }
#endif
                std::memcpy(acc + i * R, a, sizeof a);
            }
    }
}

// Signed digits, never -128, times the bytes of the cache.
template <int N> inline void digits(const int8_t* const* x, size_t step, size_t groups, const int8_t* w, V (*a)[M]) {
    for (size_t g = 0; g < groups; g++, w += 128) {
        V c[N];
        UNROLL
        for (int r = 0; r < N; r++) c[r] = four(x[r] + g * step);
        UNROLL
        for (int j = 0; j < M; j++) {
            const V v = load(w + sizeof(V) * size_t(j)), m = size(v);
            UNROLL
            for (int r = 0; r < N; r++) a[r][j] = more(a[r][j], m, sign(c[r], v));
        }
    }
}

template <bool Pairs>
void scores(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc) {
    for (size_t n = 0; n < panels; n++, w += k * R)
        for (int r = 0; r < rows; r += R, acc += Pairs ? R / 2 * R : R * R)
            for (int i = 0; i < least(R, rows - r); i += ROWS) {
                V a[ROWS][M] = {};
                const int8_t* x[ROWS];
                for (int s = 0; s < ROWS; s++) x[s] = reinterpret_cast<const int8_t*>(xp) + size_t(r) * k + 4 * (i + s);
                digits<ROWS>(x, 128, k / 4, w, a);
                if (!Pairs) {
                    std::memcpy(acc + i * R, a, sizeof a);
                    continue;
                }
                alignas(64) int32_t v[ROWS][R];
                std::memcpy(v, a, sizeof v);
                for (int s = 0; s < ROWS; s += 2)
                    for (int c = 0; c < R; c++) acc[(i + s) / 2 * R + c] = v[s][c] * 128 + v[s + 1][c];
            }
}

// The weights of fours.hpp. A register has the low halves of the bytes or the high ones, so columns 0-3, 8-11 and so on, or 4-7,
// 12-15 and so on.
#if defined(__AVX512VNNI__)
inline V powers(const uint8_t* p) { return _mm512_cvtepu8_epi32(sixteen(p)); }
inline V up(V a, V n) { return _mm512_sllv_epi32(a, n); }
inline V minus(V a, int32_t v) { return _mm512_sub_epi32(a, _mm512_set1_epi32(v)); }
inline V high(V a) { return _mm512_srli_epi32(a, 4); }
inline V pick(__m128i table, V i) { return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(table), i); }
#else
inline V powers(const uint8_t* p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))); }
inline V up(V a, V n) { return _mm256_sllv_epi32(a, n); }
inline V minus(V a, int32_t v) { return _mm256_sub_epi32(a, _mm256_set1_epi32(v)); }
inline V high(V a) { return _mm256_srli_epi32(a, 4); }
inline V pick(__m128i table, V i) { return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table), i); }
#endif

void fours(const Tree& t, int panel, int rows, const Row* x, int32_t* acc) {
    // The numbers plus 12, so that they are not below zero.
    const __m128i table = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    constexpr int H = M / 2, G = Fours::BLOCKS, K = WHOLE ? G : G / 2; // so many blocks before a sum gets wider
    const V low = bytes(15);
    const uint8_t* p = t.base + size_t(t.grid[panel]) * 16;
    V all[FEW][M] = {};
    for (int from = 0; from < t.k; from += Fours::INPUTS, p += Fours::BYTES) {
        V w[G][M], s[M];
        for (int g = 0; g < G; g++)
            for (int i = 0; i < H; i++) {
                const V v = load(p + Fours::FRONT + 64 * g + int(sizeof(V)) * i);
                w[g][2 * i] = pick(table, both(v, low));
                w[g][2 * i + 1] = pick(table, both(right<4>(v), low));
            }
        for (int i = 0; i < H; i++) {
            const V v = powers(p + sizeof(V) / 4 * size_t(i));
            s[2 * i] = both(v, low);
            s[2 * i + 1] = high(v);
        }
        for (int r = 0; r < rows; r++) {
            const int8_t *a = x[r].x + from, *b = x[r].rest + from;
            int32_t sum = 0;
            uint32_t some = 0;
            for (int g = 0; g < G; g++) {
                sum += x[r].sum[from / 4 + g];
                some |= word(b + 4 * g);
            }
            V v[M] = {};
            for (int from8 = 0; from8 < G; from8 += K) {
                V part[M] = {};
                for (int g = from8; g < from8 + K; g++) {
                    const V c = four(a + 4 * g);
                    UNROLL
                    for (int j = 0; j < M; j++) part[j] = add(part[j], w[g][j], c);
                }
                UNROLL
                for (int j = 0; j < M; j++) v[j] = plus(v[j], wide(part[j]));
            }
            if (__builtin_expect(some != 0, 0))
                for (int g = 0; g < G; g++) {
                    const V c = four(b + 4 * g);
                    for (int j = 0; j < M; j++) v[j] = more(v[j], w[g][j], c);
                }
            UNROLL
            for (int j = 0; j < M; j++) all[r][j] = plus(all[r][j], up(minus(v[j], 12 * sum), s[j]));
        }
    }
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < M; j++) {
            alignas(64) int32_t v[sizeof(V) / 4];
            store(v, all[r][j]);
            for (int i = 0; i < W; i++) std::memcpy(acc + R * r + 8 * (W * (j / 2) + i) + 4 * (j % 2), v + 4 * i, 16);
        }
}

void cache(const int8_t* x, int rows, size_t k, size_t next, const int8_t* w, size_t step, size_t panels, int32_t* acc,
           size_t stride) {
    for (size_t p = 0; p < panels; p++)
        for (int r = 0; r < rows; r += ROWS) {
            V a[ROWS][M] = {};
            const int n = least(ROWS, rows - r);
            const int8_t* from[ROWS];
            for (int i = 0; i < ROWS; i++) from[i] = x + size_t(r + least(i, n - 1)) * next;
            (n == 1 ? digits<1> : n == 2 ? digits<2> : digits<ROWS>)(from, 4, k / 4, w + p * step, a);
            for (int i = 0; i < n; i++) std::memcpy(acc + size_t(r + i) * stride + p * R, a[i], sizeof a[i]);
        }
}
#define NAME(x) #x
#define TEXT(x) NAME(x)
} // namespace

const Kernels LEVEL = {TEXT(LEVEL), dot, fours, cache, tiles, scores<false>, scores<true>};

#if !defined(__AVX512VNNI__) && !defined(__AVXVNNI__)
namespace {
const Kernels& best() {
    static const Kernels& chosen = []() -> const Kernels& {
        const char* name = std::getenv("ZERODRAM_CPU"); // for tests: another one than the best
        const auto wanted = [&](const Kernels& k) { return !name || !std::strcmp(name, k.name); };
        uint32_t a = 0, b = 0, c = 0, d = 0;
        if (wanted(avx512) && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl"))
            return avx512;
        if (wanted(avxvnni) && __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a >> 4 & 1)) return avxvnni;
        return avx2;
    }();
    return chosen;
}
} // namespace

void grid_dot(const Tree& t, int panel, int rows, const Row* x, int32_t* acc, int from, int to) {
    best().dot(t, panel, rows, x, acc, from, to);
}

void fours_dot(const Tree& t, int panel, int rows, const Row* x, int32_t* acc) { best().fours(t, panel, rows, x, acc); }

void neon_scores(const int8_t* x, int rows, size_t k, size_t next, const int8_t* w, size_t step, size_t panels,
                 int32_t* acc, size_t stride) {
    best().cache(x, rows, k, next, w, step, panels, acc, stride);
}

const Isa* fast_isa(const Isa& other) {
    static const Isa isa{best().name,   0,            other.pack, best().tiles, best().scores,
                         best().pairs, other.qk, other.pv};
    return &isa;
}
#endif
} // namespace zd
#endif
