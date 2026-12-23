// The kernels that take most of the time, for x86-64 CPUs with AVX2. The others are those for 64-bit ARM, see x86.hpp.
#if defined(__x86_64__)
#include "grid.hpp"
#include "lanes.hpp"
#include "unroll.hpp"
#include <algorithm>
#include <cstring>

namespace zd {
namespace {
using V = __m256i;

inline V load(const void* p) { return _mm256_loadu_si256(static_cast<const V*>(p)); }

// Bytes 0..15 of a register from p, the others from q.
inline V both(const void* p, const void* q) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(static_cast<const __m128i*>(p))),
                                   _mm_loadu_si128(static_cast<const __m128i*>(q)), 1);
}

inline uint32_t word(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline V four(const void* p) { return _mm256_set1_epi32(int32_t(word(p))); }

// Sums of two products in 16 bits. These are below 2^15 if a is below 128, or if b is at most 64.
inline V two(V a, V b) { return _mm256_maddubs_epi16(a, b); }

inline V wide(V sums) { return _mm256_madd_epi16(sums, _mm256_set1_epi16(1)); }

inline V plus(V a, V b) { return _mm256_add_epi32(a, b); }

// Weights of the large models. The lanes of blocks with 8 bits or more are split into two digits.
template <int B> constexpr int LOW = B < 7 ? B : 7;
// So many products of one place fit into 16 bits.
template <int B> constexpr int ROOM = 32767 / (256 * ((1 << LOW<B>) - 1));
// The sum of x*t*(2y+1) is 2t times that of x*(y+2^(b-1)), plus this times the sum of x.
template <int B, int T> constexpr int64_t REST = -T * ((int64_t(1) << B) - 1);

// y+2^(b-1) of two blocks at p and q: the lower digits in o, the others in h.
template <int B> inline __attribute__((always_inline)) void lanes(const uint8_t* p, const uint8_t* q, V* o, V* h) {
    if constexpr (B == 2) { // the most frequent ones in experts: all parities at once, from the packed bits
        const auto part = [](V x, int byte) { return _mm256_and_si256(x, _mm256_set1_epi8(char(byte))); };
        const auto rest = [](V x, int byte) { return _mm256_andnot_si256(x, _mm256_set1_epi8(char(byte))); };
        const V a = both(p, q), before = _mm256_shuffle_epi32(a, 0x93), after = _mm256_shuffle_epi32(a, 0x39),
                x = _mm256_or_si256(_mm256_add_epi8(a, a), part(_mm256_srli_epi16(before, 7), 1)),
                y = _mm256_or_si256(part(_mm256_srli_epi16(a, 2), 0x3f), part(_mm256_slli_epi16(after, 6), 0xc0)),
                z = _mm256_or_si256(part(_mm256_srli_epi16(a, 3), 0x1f), part(_mm256_slli_epi16(after, 5), 0xe0)),
                odd = _mm256_xor_si256(_mm256_xor_si256(x, y), z), // the parity is the sign
            f[2] = {_mm256_or_si256(part(a, 0x55), rest(_mm256_add_epi8(odd, odd), 0xaa)),
                    _mm256_or_si256(part(_mm256_srli_epi16(a, 1), 0x55), rest(odd, 0xaa))};
        UNROLL
        for (int j = 0; j < 2; j++) {
            o[j] = part(f[j], 3);
            o[2 + j] = part(_mm256_srli_epi16(f[j], 2), 3);
            o[4 + j] = part(_mm256_srli_epi16(f[j], 4), 3);
            o[6 + j] = part(_mm256_srli_epi16(f[j], 6), 3);
        }
        return;
    }
    constexpr int L = B > 8 ? 6 : B - 1;
    V v[L], f[8];
    for (int i = 0; i < L; i++) v[i] = both(p + 16 * i, q + 16 * i);
    spread<L>(v, f);
    const V one = _mm256_set1_epi8(1), low = _mm256_set1_epi8(127), before = _mm256_shuffle_epi32(f[7], 0x93),
            after[3] = {_mm256_shuffle_epi32(f[0], 0x39), _mm256_shuffle_epi32(f[1], 0x39),
                        _mm256_shuffle_epi32(f[2], 0x39)};
    UNROLL
    for (int j = 0; j < 8; j++) {
        const V q3 = _mm256_xor_si256(_mm256_xor_si256(j ? f[j - 1] : before, j < 6 ? f[j + 2] : after[j - 6]),
                                      j < 5 ? f[j + 3] : after[j - 5]);
        const V t = _mm256_add_epi8(f[j], _mm256_and_si256(q3, one));
        o[j] = _mm256_sub_epi8(_mm256_add_epi8(t, t), _mm256_and_si256(f[j], one));
        if constexpr (B == 8) {
            h[j] = _mm256_and_si256(_mm256_srli_epi16(o[j], 7), one);
            o[j] = _mm256_and_si256(o[j], low);
        }
    }
    if constexpr (B > 8) {
        V w[B - 7];
        for (int i = 0; i < B - 7; i++) w[i] = both(p + 16 * (L + i), q + 16 * (L + i));
        spread<B - 7>(w, h);
    }
}

// The three parts are sums of lanes with t = 2, with t = 3 and of second digits.
inline void close(const V (*sum)[4], int64_t fix, int32_t* acc) {
    for (int j = 0; j < 4; j++) {
        V v = plus(_mm256_slli_epi32(sum[0][j], 2), _mm256_slli_epi32(sum[2][j], 9));
        v = plus(v, _mm256_mullo_epi32(sum[1][j], _mm256_set1_epi32(6)));
        _mm256_storeu_si256(reinterpret_cast<V*>(acc + 8 * j), plus(v, _mm256_set1_epi32(int32_t(fix))));
    }
}

// Two blocks at a time, one in each half of the registers.
void one(const Tree& t, int panel, const Row& x, int32_t* acc) {
    V sum[3][8] = {};
    int64_t fix = 0;
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        constexpr size_t S = 16 * (B - 1);
        const int8_t *y = x.x + 4 * first, *z = x.rest + 4 * first;
        const int32_t* all = x.sum + first;
        int64_t s = 0;
        for (int i = 0; i < n;) {
            V part[8] = {};
            for (int k = 0; k < ROOM<B> && i < n; k++, i += 2) {
                // The last block may be alone.
                const bool pair = i + 1 < n;
                const size_t g = group[i], e = pair ? group[i + 1] : 0;
                const uint8_t *q = p + size_t(i) * S, *r = pair ? q + S : q;
                V o[8], h[8];
                lanes<B>(q, r, o, h);
                const auto inputs = [&](const int8_t* from) {
                    return _mm256_set_m128i(_mm_set1_epi32(pair ? int32_t(word(from + 4 * e)) : 0),
                                            _mm_set1_epi32(int32_t(word(from + 4 * g))));
                };
                const V v = inputs(y);
                UNROLL
                for (int j = 0; j < 8; j++) part[j] = _mm256_add_epi16(part[j], two(o[j], v));
                if constexpr (B >= 8)
                    for (int j = 0; j < 8; j++) sum[2][j] = plus(sum[2][j], wide(two(h[j], v)));
                if (__builtin_expect((word(z + 4 * g) | (pair ? word(z + 4 * e) : 0)) != 0, 0)) {
                    const V u = inputs(z);
                    for (int j = 0; j < 8; j++) sum[T - 2][j] = plus(sum[T - 2][j], wide(two(o[j], u)));
                    if constexpr (B >= 8)
                        for (int j = 0; j < 8; j++) sum[2][j] = plus(sum[2][j], wide(two(h[j], u)));
                }
                s += all[g] + (pair ? all[e] : 0);
            }
            UNROLL
            for (int j = 0; j < 8; j++) sum[T - 2][j] = plus(sum[T - 2][j], wide(part[j]));
        }
        fix += s * REST<B, T>;
    });
    V own[3][4];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) {
            const V a = sum[i][2 * j], b = sum[i][2 * j + 1];
            own[i][j] = plus(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
        }
    close(own, fix, acc);
}

// Unpacked blocks times N rows, into sum [rows][4].
template <int N, int K> void use(const uint8_t* w, const uint8_t* group, int n, int first, const Row* x, V (*sum)[4]) {
    for (int i = 0; i < n;) {
        V part[N][4] = {};
        for (int k = 0; k < K && i < n; k++, i++, w += 128) {
            const size_t g = 4 * (size_t(first) + group[i]);
            const V v[4] = {load(w), load(w + 32), load(w + 64), load(w + 96)};
            UNROLL
            for (int r = 0; r < N; r++) {
                const V c = four(x[r].x + g);
                UNROLL
                for (int j = 0; j < 4; j++) part[r][j] = _mm256_add_epi16(part[r][j], two(v[j], c));
                if (__builtin_expect(word(x[r].rest + g) != 0, 0)) {
                    const V u = four(x[r].rest + g);
                    for (int j = 0; j < 4; j++) sum[r][j] = plus(sum[r][j], wide(two(v[j], u)));
                }
            }
        }
        for (int r = 0; r < N; r++)
            for (int j = 0; j < 4; j++) sum[r][j] = plus(sum[r][j], wide(part[r][j]));
    }
}
} // namespace

void grid_dot(const Tree& t, int panel, int rows, const Row* x, int32_t* acc) {
    if (rows == 1) {
        one(t, panel, *x, acc);
        return;
    }
    constexpr int SOME = 64;
    V sum[FEW][3][4];
    V part[3][FEW][4];
    int64_t fix[FEW] = {};
    for (auto& s : part) std::memset(s, 0, size_t(rows) * sizeof s[0]);
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        constexpr size_t S = 16 * (B - 1);
        for (int b = 0; b < n; b += SOME) {
            alignas(64) uint8_t w[2][SOME * 128];
            const int c = std::min(SOME, n - b);
            for (int i = 0; i < c; i += 2) {
                const uint8_t* q = p + size_t(b + i) * S;
                V o[8], h[8];
                lanes<B>(q, i + 1 < c ? q + S : q, o, h);
                const auto put = [&](const V* v, uint8_t* to) {
                    for (int j = 0; j < 4; j++) {
                        _mm256_store_si256(reinterpret_cast<V*>(to + 32 * j),
                                           _mm256_permute2x128_si256(v[2 * j], v[2 * j + 1], 0x20));
                        _mm256_store_si256(reinterpret_cast<V*>(to + 128 + 32 * j),
                                           _mm256_permute2x128_si256(v[2 * j], v[2 * j + 1], 0x31));
                    }
                };
                put(o, w[0] + 128 * i);
                if constexpr (B >= 8) put(h, w[1] + 128 * i);
            }
            for (int r = 0; r < rows; r += 2)
                for (int d = 0; d < (B >= 8 ? 2 : 1); d++)
                    (rows - r == 1 ? use<1, ROOM<B>> : use<2, ROOM<B>>)(w[d], group + b, c, first, x + r,
                                                                         part[d ? 2 : T - 2] + r);
            for (int r = 0; r < rows; r++) {
                int64_t s = 0;
                for (int i = 0; i < c; i++) s += x[r].sum[first + group[b + i]];
                fix[r] += s * REST<B, T>;
            }
        }
    });
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < 3; i++) std::memcpy(sum[r][i], part[i][r], sizeof sum[r][i]);
        close(sum[r], fix[r], acc + R * r);
    }
}

namespace {
// Codes of 8 bits times signed weights, two rows at a time. Blocks of zeros are left out. Those with a weight beyond 64
// take twice as long.
void tiles(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc) {
    const size_t groups = k / 4;
    const V even = _mm256_set1_epi16(255);
    alignas(32) uint16_t list[2][GROUPS + 1];
    for (size_t n = 0; n < panels; n++, w += groups * 128) {
        size_t count[2] = {};
        for (size_t g = 0; g < groups; g++) {
            V m = _mm256_abs_epi8(load(w + 128 * g));
            for (size_t j = 1; j < 4; j++) m = _mm256_max_epu8(m, _mm256_abs_epi8(load(w + 128 * g + 32 * j)));
            const bool big = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(m, _mm256_set1_epi8(65)), m));
            list[big][count[big]] = uint16_t(g);
            count[big] += !_mm256_testz_si256(m, m);
        }
        for (int r = 0; r < rows; r += R, acc += R * R)
            for (int i = 0; i < std::min(R, rows - r); i += 2) {
                V a[2][4] = {};
                const uint8_t* x = xp + size_t(r) * k + 4 * i;
                for (size_t c = 0; c < count[0]; c++) {
                    const size_t g = size_t(list[0][c]) * 128;
                    const V u[2] = {four(x + g), four(x + g + 4)};
                    UNROLL
                    for (int j = 0; j < 4; j++) {
                        const V v = load(w + g + 32 * j);
                        a[0][j] = plus(a[0][j], wide(two(u[0], v)));
                        a[1][j] = plus(a[1][j], wide(two(u[1], v)));
                    }
                }
                for (size_t c = 0; c < count[1]; c++) {
                    const size_t g = size_t(list[1][c]) * 128;
                    UNROLL
                    for (int s = 0; s < 2; s++) {
                        const V u = four(x + g + 4 * s), e = _mm256_and_si256(even, u), o = _mm256_andnot_si256(even, u);
                        UNROLL
                        for (int j = 0; j < 4; j++) {
                            const V v = load(w + g + 32 * j);
                            a[s][j] = plus(a[s][j], plus(wide(two(e, v)), wide(two(o, v))));
                        }
                    }
                }
                std::memcpy(acc + i * R, a, sizeof a);
            }
    }
}

// Signed digits, never -128, times the bytes of the cache.
template <int N> inline void digits(const int8_t* const* x, size_t step, size_t groups, const int8_t* w, V (*a)[4]) {
    for (size_t g = 0; g < groups; g++, w += 128) {
        V c[N];
        UNROLL
        for (int r = 0; r < N; r++) c[r] = four(x[r] + g * step);
        UNROLL
        for (int j = 0; j < 4; j++) {
            const V v = load(w + 32 * j), m = _mm256_abs_epi8(v);
            UNROLL
            for (int r = 0; r < N; r++) a[r][j] = plus(a[r][j], wide(two(m, _mm256_sign_epi8(c[r], v))));
        }
    }
}

template <bool Pairs>
void scores(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc) {
    for (size_t n = 0; n < panels; n++, w += k * R)
        for (int r = 0; r < rows; r += R, acc += Pairs ? R / 2 * R : R * R)
            for (int i = 0; i < std::min(R, rows - r); i += 2) {
                V a[2][4] = {};
                const int8_t* x = reinterpret_cast<const int8_t*>(xp) + size_t(r) * k + 4 * i;
                const int8_t* two[2] = {x, x + 4};
                digits<2>(two, 128, k / 4, w, a);
                if (!Pairs) {
                    std::memcpy(acc + i * R, a, sizeof a);
                    continue;
                }
                for (int j = 0; j < 4; j++) a[1][j] = plus(a[1][j], _mm256_slli_epi32(a[0][j], 7));
                std::memcpy(acc + i / 2 * R, a[1], sizeof a[1]);
            }
}
} // namespace

void neon_scores(const int8_t* x, int rows, size_t k, size_t next, const int8_t* w, size_t step, size_t panels,
                 int32_t* acc, size_t stride) {
    for (size_t p = 0; p < panels; p++)
        for (int r = 0; r < rows; r += 2) {
            V a[2][4] = {};
            const int8_t* from[2] = {x + size_t(r) * next, x + size_t(r + 1) * next};
            const int n = std::min(2, rows - r);
            (n == 1 ? digits<1> : digits<2>)(from, 4, k / 4, w + p * step, a);
            for (int i = 0; i < n; i++) std::memcpy(acc + size_t(r + i) * stride + p * R, a[i], sizeof a[i]);
        }
}

const Isa* fast_isa(const Isa& other) {
    static const Isa isa{"avx2", 0, other.pack, tiles, scores<false>, scores<true>, other.qk, other.pv};
    return &isa;
}
} // namespace zd
#endif
