// Reads and writes the weight blocks of large models. grid.hpp describes them.
#include "grid.hpp"
#include "lanes.hpp"
#include "unroll.hpp"
#include "zerodram.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace zd {
namespace {
inline uint8x16_t parity(uint8x16_t a, uint8x16_t b, uint8x16_t c) {
#if defined(__ARM_FEATURE_SHA3)
    return veor3q_u8(a, b, c);
#else
    return veorq_u8(veorq_u8(a, b), c);
#endif
}

// The bits of a where the mask has ones, and those of b elsewhere. In loops, compilers make three instructions of
// vbslq_u8 if they know the mask.
inline uint8x16_t choice(uint8x16_t mask, uint8x16_t a, uint8x16_t b) {
#if defined(__aarch64__)
    __asm__("bif %0.16b, %1.16b, %2.16b" : "+w"(a) : "w"(b), "w"(mask));
    return a;
#else
    return vbslq_u8(mask, a, b);
#endif
}

// y+2^(b-1) of a block, so with 2 bits the parity is the sign. 8 bits: minus 128. More bits: o has the lowest 7, h the
// others.
template <int B> inline __attribute__((always_inline)) void lanes(const uint8_t* p, uint8x16_t* o, uint8x16_t* h) {
    if constexpr (B == 2) { // the most frequent ones in experts: all parities at once, from the packed bits
        const uint8x16_t a = vld1q_u8(p), before = vextq_u8(a, a, 12), after = vextq_u8(a, a, 4),
                         q = parity(vsriq_n_u8(vshlq_n_u8(a, 1), before, 7), vsliq_n_u8(vshrq_n_u8(a, 2), after, 6),
                                    vsliq_n_u8(vshrq_n_u8(a, 3), after, 5)),
                         s = vmvnq_u8(q), even = vdupq_n_u8(0x55), three = vdupq_n_u8(3),
                         f[2] = {vbslq_u8(even, a, vshlq_n_u8(s, 1)), vbslq_u8(even, vshrq_n_u8(a, 1), s)};
        for (int j = 0; j < 2; j++) {
            o[j] = vandq_u8(f[j], three);
            o[2 + j] = vandq_u8(vshrq_n_u8(f[j], 2), three);
            o[4 + j] = vandq_u8(vshrq_n_u8(f[j], 4), three);
            o[6 + j] = vshrq_n_u8(f[j], 6);
        }
        return;
    }
    constexpr int L = B > 8 ? 6 : B - 1;
    unpack<L>(p, o);
    const uint8x16_t f[12] = {vextq_u8(o[7], o[7], 12),
                              o[0],
                              o[1],
                              o[2],
                              o[3],
                              o[4],
                              o[5],
                              o[6],
                              o[7],
                              vextq_u8(o[0], o[0], 4),
                              vextq_u8(o[1], o[1], 4),
                              vextq_u8(o[2], o[2], 4)};
    const uint8x16_t one = vdupq_n_u8(1);
    UNROLL
    for (int j = 0; j < 8; j++)
        o[j] = vsliq_n_u8(f[j + 1], choice(one, parity(f[j], f[j + 3], f[j + 4]), f[j + 1]), 1);
    if constexpr (B == 8)
        for (int j = 0; j < 8; j++) o[j] = veorq_u8(o[j], vdupq_n_u8(128));
    if constexpr (B > 8) unpack<B - 7>(p + 16 * L, h);
}

} // namespace

#if defined(__aarch64__)
namespace {
// The sum of x*t*(2y+1) is 4 (t = 2) or 6 (t = 3) times that of x*v, for v as in lanes(), plus this times the sum of x.
template <int B, int T> constexpr int64_t REST = B == 8 ? 2 * T - T : -T * ((int64_t(1) << B) - 1);

inline void close(const int32x4_t (*sum)[8], int64_t fix, int32_t* acc) {
    for (int j = 0; j < 8; j++) {
        int32x4_t v = vaddq_s32(vshlq_n_s32(sum[0][j], 2), vshlq_n_s32(sum[2][j], 9));
        v = vaddq_s32(v, vmulq_n_s32(sum[1][j], 6));
        vst1q_s32(acc + 4 * j, vaddq_s32(v, vdupq_n_s32(int32_t(fix))));
    }
}

inline int8x16_t four(const int8_t* x) { return vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t*>(x))); }

void one(const Tree& t, int panel, const Row& x, int32_t* acc) {
    int32x4_t sum[3][8] = {};
    int64_t fix = 0;
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        int32x4_t a[8];
        std::memcpy(a, sum[T - 2], sizeof a);
        const int8_t *y = x.x + 4 * first, *z = x.rest + 4 * first;
        const int32_t* all = x.sum + first;
        int64_t s = 0;
        for (int i = 0; i < n; i++, p += 16 * (B - 1)) {
            const size_t g = group[i];
            uint8x16_t o[8], h[8];
            lanes<B>(p, o, h);
            const auto add = [&](const int8_t* from) {
                const int8x16_t v = four(from + 4 * g);
                UNROLL
                for (int j = 0; j < 8; j++) a[j] = vdotq_s32(a[j], vreinterpretq_s8_u8(o[j]), v);
                if constexpr (B > 8)
                    for (int j = 0; j < 8; j++) sum[2][j] = vdotq_s32(sum[2][j], vreinterpretq_s8_u8(h[j]), v);
            };
            add(y);
            uint32_t e;
            std::memcpy(&e, z + 4 * g, 4);
            if (__builtin_expect(e != 0, 0)) add(z);
            s += all[g];
        }
        std::memcpy(sum[T - 2], a, sizeof a);
        fix += s * REST<B, T>;
    });
    close(sum, fix, acc);
}

// Unpacked blocks times two rows (or one), into sum [rows][8].
template <int N> void use(const uint8_t* w, const uint8_t* group, int n, int first, const Row* x, int32x4_t (*sum)[8]) {
    int32x4_t a[N][8];
    std::memcpy(a, sum, sizeof a);
    for (int i = 0; i < n; i++, w += 128) {
        const size_t g = size_t(first) + group[i];
        const int8_t* o = reinterpret_cast<const int8_t*>(w);
        const int8x16x4_t u = vld1q_s8_x4(o), v = vld1q_s8_x4(o + 64);
        UNROLL
        for (int r = 0; r < N; r++) {
            const auto add = [&](const int8_t* from) {
                const int8x16_t c = four(from + 4 * g);
                UNROLL
                for (int j = 0; j < 4; j++) {
                    a[r][j] = vdotq_s32(a[r][j], u.val[j], c);
                    a[r][4 + j] = vdotq_s32(a[r][4 + j], v.val[j], c);
                }
            };
            add(x[r].x);
            uint32_t e;
            std::memcpy(&e, x[r].rest + 4 * g, 4);
            if (__builtin_expect(e != 0, 0)) add(x[r].rest);
        }
    }
    std::memcpy(sum, a, sizeof a);
}
} // namespace

void grid_dot(const Tree& t, int panel, int rows, const Row* x, int32_t* acc) {
    if (rows == 1) {
        one(t, panel, *x, acc);
        return;
    }
    // Some blocks at a time are unpacked into the first level cache and serve all rows.
    constexpr int SOME = 64;
    int32x4_t sum[3][FEW][8];
    int64_t fix[FEW] = {};
    for (auto& s : sum) std::memset(s, 0, size_t(rows) * sizeof s[0]);
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        for (int b = 0; b < n; b += SOME) {
            alignas(64) uint8_t w[2][SOME * 128];
            const int c = std::min(SOME, n - b);
            for (int i = 0; i < c; i++, p += 16 * (B - 1)) {
                uint8x16_t o[8], h[8];
                lanes<B>(p, o, h);
                for (int j = 0; j < 8; j++) vst1q_u8(w[0] + 128 * i + 16 * j, o[j]);
                if constexpr (B > 8)
                    for (int j = 0; j < 8; j++) vst1q_u8(w[1] + 128 * i + 16 * j, h[j]);
            }
            for (int r = 0; r < rows; r += 2)
                for (int d = 0; d < (B > 8 ? 2 : 1); d++)
                    (rows - r == 1 ? use<1> : use<2>)(w[d], group + b, c, first, x + r, sum[d ? 2 : T - 2] + r);
            for (int r = 0; r < rows; r++) {
                int64_t s = 0;
                for (int i = 0; i < c; i++) s += x[r].sum[first + group[b + i]];
                fix[r] += s * REST<B, T>;
            }
        }
    });
    for (int r = 0; r < rows; r++) {
        int32x4_t own[3][8];
        for (int i = 0; i < 3; i++) std::memcpy(own[i], sum[i][r], sizeof own[i]);
        close(own, fix[r], acc + R * r);
    }
}
#endif

int grid_unfold(const Tree& t, int panel, int8_t* first, int32_t* sum, uint16_t* list, int8_t* second) {
    std::memset(first, 0, size_t(t.k) * R);
    int32x4_t s[2][8] = {};
    const int8x16_t unit = vdupq_n_s8(1);
    int count = 0;
    blocks(t, panel, [&]<int B, int T>(int from, const uint8_t* group, int n, const uint8_t* p) {
        constexpr int M = (1 << B) - 1;
        for (int i = 0; i < n; i++, p += 16 * (B - 1)) {
            const int g = from + group[i];
            uint8x16_t o[8], h[8];
            lanes<B>(p, o, h);
            int8_t* to = first + size_t(g) * 128;
            if constexpr (T * M <= 127) {
                UNROLL
                for (int j = 0; j < 8; j++) {
                    const uint8x16_t z = vsubq_u8(vshlq_n_u8(o[j], 1), vdupq_n_u8(uint8_t(M)));
                    const int8x16_t v = vreinterpretq_s8_u8(vaddq_u8(vshlq_n_u8(z, 1), T == 3 ? z : vdupq_n_u8(0)));
                    vst1q_s8(to + 16 * j, v);
                    s[0][j] = vdotq_s32(s[0][j], v, unit);
                }
            } else {
                int8_t* up = second + size_t(count) * 128;
                list[count++] = uint16_t(g);
                for (int j = 0; j < 8; j++) {
                    const uint8x16_t low = B == 8 ? veorq_u8(o[j], vdupq_n_u8(128)) : o[j],
                                     high = B > 8 ? h[j] : vdupq_n_u8(0);
                    const auto number = [&](uint8x8_t a, uint8x8_t b) {
                        const uint16x8_t v = vorrq_u16(vmovl_u8(a), vshlq_n_u16(vmovl_u8(b), 7));
                        return vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vshlq_n_u16(v, 1)), vdupq_n_s16(int16_t(M))), T);
                    };
                    const int16x8_t a = number(vget_low_u8(low), vget_low_u8(high)),
                                    b = number(vget_high_u8(low), vget_high_u8(high));
                    const int8x16_t lo = vandq_s8(vcombine_s8(vmovn_s16(a), vmovn_s16(b)), vdupq_n_s8(127)),
                                    hi = vcombine_s8(vshrn_n_s16(a, 7), vshrn_n_s16(b, 7));
                    vst1q_s8(to + 16 * j, lo);
                    vst1q_s8(up + 16 * j, hi);
                    s[0][j] = vdotq_s32(s[0][j], lo, unit);
                    s[1][j] = vdotq_s32(s[1][j], hi, unit);
                }
            }
        }
    });
    for (int j = 0; j < 8; j++) vst1q_s32(sum + 4 * j, vaddq_s32(s[0][j], vshlq_n_s32(s[1][j], 7)));
    return count;
}

void grid_rows(const Tree& t, int panel, int column, int count, int16_t* out) {
    std::memset(out, 0, size_t(count) * size_t(t.k) * 2);
    blocks(t, panel, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* p) {
        for (int i = 0; i < n; i++, p += 16 * (B - 1)) {
            uint8x16_t o[8], h[8];
            lanes<B>(p, o, h);
            for (int c = column; c < column + count; c++) {
                uint8_t v[2][16] = {};
                vst1q_u8(v[0], B == 8 ? veorq_u8(o[c / 4], vdupq_n_u8(128)) : o[c / 4]);
                if constexpr (B > 8) vst1q_u8(v[1], h[c / 4]);
                int16_t* to = out + size_t(c - column) * size_t(t.k) + 4 * (first + group[i]);
                for (int j = 0; j < 4; j++) {
                    const int y = v[0][4 * (c & 3) + j] + 128 * v[1][4 * (c & 3) + j];
                    to[j] = int16_t(T * (2 * y - (1 << B) + 1));
                }
            }
        }
    });
}

bool grid_check(const Tree& t, int panel, int64_t from, int64_t to) {
    int64_t at = int64_t(t.grid[panel]) * 16;
    if (at < from) return false;
    for (int first = 0; first < t.k / 4; first += SECTION) {
        const int groups = std::min(SECTION, t.k / 4 - first);
        if (at + 2 * KINDS > to) return false;
        const uint16_t* count = reinterpret_cast<const uint16_t*>(t.base + at);
        int64_t n = 0, data = 0;
        for (int i = 0; i < KINDS; i++) {
            n += count[i];
            data += int64_t(count[i]) * 16 * (KIND[i].bits - 1);
        }
        if (n > groups) return false;
        at += 2 * KINDS;
        const int64_t blocks = at + (n + 15) / 16 * 16;
        if (blocks + data > to) return false;
        uint64_t seen[4] = {};
        for (int64_t i = at; i < at + n; i++) {
            const int g = t.base[i];
            if (g >= groups || seen[g / 64] >> (g % 64) & 1) return false;
            seen[g / 64] |= uint64_t(1) << (g % 64);
        }
        at = blocks + data;
    }
    return true;
}
} // namespace zd

using namespace zd;

// w [k][n]: the numbers t*(2y+1), or 0. kind [k/4][n/32]: b and 16*(t-2) of every block, 0 for a block of zeros. side
// [n/32][lead]: bytes before every panel. at [n/32] receives the places of the panels after these bytes, in units of 16
// bytes, if the first one starts at `from`. out needs room for 192 bytes per block and lead+64*(k/1024+1) per panel.
// Every panel is read back with the kernel of the engine. Returns the size, or -1 if a number does not fit.
extern "C" int64_t zd_blocks(const int16_t* w, const uint8_t* kind, int k, int n, const uint8_t* side, int lead,
                             int64_t from, uint8_t* out, uint32_t* at) {
    if (k % 4 || n % R || lead % 16 || from % 16) return -1;
    size_t size = 0;
    const auto put = [&](const void* x, size_t bytes) {
        std::memcpy(out + size, x, bytes);
        size += bytes;
    };
    std::vector<int8_t> unfolded(size_t(k) * R), second(size_t(k) * R);
    std::vector<uint16_t> twice(size_t(k / 4));
    const int panels = n / R;
    for (int p = 0; p < panels; p++) {
        if (lead) put(side + size_t(p) * size_t(lead), size_t(lead));
        at[p] = uint32_t((size_t(from) + size) / 16);
        int64_t most[R] = {};
        for (int first = 0; first < k / 4; first += SECTION) {
            const int groups = std::min(SECTION, k / 4 - first);
            uint16_t count[KINDS] = {};
            std::vector<uint8_t> list[KINDS];
            for (int g = 0; g < groups; g++) {
                const int c = kind[size_t(first + g) * size_t(panels) + size_t(p)], b = c & 15, t = 2 + (c >> 4);
                if (!c) continue;
                int i = 0;
                while (i < KINDS && (KIND[i].by != t || KIND[i].bits < b)) i++;
                if (i == KINDS) return -1;
                list[i].push_back(uint8_t(g));
                count[i]++;
            }
            put(count, sizeof count);
            for (auto& l : list) put(l.data(), l.size());
            while (size % 16) put("", 1);
            for (int i = 0; i < KINDS; i++) {
                const int b = KIND[i].bits, t = KIND[i].by, half = 1 << (b - 1);
                for (const uint8_t g : list[i]) {
                    uint8_t lo[4 * R], hi[4 * R];
                    for (int c = 0; c < R; c++)
                        for (int j = 0; j < 4; j++) {
                            const int v = w[size_t(4 * (first + g) + j) * size_t(n) + size_t(p * R + c)], z = v / t;
                            if (z * t != v || !(z & 1)) return -1;
                            const int y = ((z - 1) >> 1) + half;
                            if (y < 0 || y >= 2 * half) return -1;
                            most[c] += std::abs(v);
                            const int o = b > 8 ? y & 127 : y;
                            lo[4 * c + j] = uint8_t((o >> 2) << 1 | (o & 1));
                            hi[4 * c + j] = uint8_t(y >> 7);
                            // The bit that is not stored.
                            const auto q = [&](int pos) {
                                pos = (pos + R) % R;
                                const int col = 4 * (pos & 7) + (pos >> 3);
                                return (w[size_t(4 * (first + g) + j) * size_t(n) + size_t(p * R + col)] / t - 1) >> 1 & 1;
                            };
                            const int pos = 8 * (c & 3) + (c >> 2), y2 = (z - 1) >> 1;
                            if ((y2 >> 1 & 1) != (q(pos - 1) ^ q(pos + 2) ^ q(pos + 3))) return -1;
                        }
                    const auto planes = [&](int bits, const uint8_t* v) {
                        width(bits, [&]<int B>() {
                            uint8x16_t x[8];
                            uint8_t o[16 * B];
                            for (int j = 0; j < 8; j++) x[j] = vld1q_u8(v + 16 * j);
                            pack<B>(x, o);
                            put(o, sizeof o);
                        });
                    };
                    planes(b > 8 ? 6 : b - 1, lo);
                    if (b > 8) planes(b - 7, hi);
                }
            }
        }
        for (int64_t m : most)
            if (m * 255 > INT32_MAX) return -1;
        Tree t;
        t.base = out - from;
        t.grid = at;
        t.k = k;
        t.panels = panels;
        alignas(16) int32_t sum[R], own[R] = {};
        if (!grid_check(t, p, from, from + int64_t(size))) return -1;
        const int two = grid_unfold(t, p, unfolded.data(), sum, twice.data(), second.data());
        std::vector<int> digit(size_t(k / 4), -1);
        for (int i = 0; i < two; i++) digit[twice[size_t(i)]] = i;
        for (int g = 0; g < k / 4; g++)
            for (int c = 0; c < R; c++)
                for (int j = 0; j < 4; j++) {
                    const size_t o = size_t(c * 4 + j);
                    int v = unfolded[size_t(g) * 128 + o];
                    if (const int i = digit[size_t(g)]; i >= 0) v += 128 * second[size_t(i) * 128 + o];
                    own[c] += v;
                    if (v != w[size_t(4 * g + j) * size_t(n) + size_t(p * R + c)]) return -1;
                }
        if (std::memcmp(sum, own, sizeof sum)) return -1;
    }
    return int64_t(size);
}
