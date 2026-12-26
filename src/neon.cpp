// Kernels for all arm64 CPUs with dot product instructions, and the readers of the weight trees. The scalar kernels are
// the reference for the integers.
#include "fours.hpp"
#include "grid.hpp"
#include "lanes.hpp"
#include "unroll.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace zd {
namespace {
// What must be subtracted from a lane. 8-bit lanes are signed already.
inline int offset(const Tree& t, int b) { return b == 8 ? t.top : 1 << (b - 1); }

// Blocks of one width. The number of a group is in the low 12 bits.
struct Run {
    int digit, n;
    const uint16_t* group;
    const uint8_t *data, *classes;
};

// B: width. C: coded, the class byte has the two top magnitude bits in bits 6 and 7. T: trellis.
template <int B, bool C, bool T> inline __attribute__((always_inline)) void lanes(const Run& r, int i, uint8x16_t* o) {
    constexpr int L = B - (C ? 2 : 0) - (T ? 1 : 0), E = L + T;
    unpack<L>(r.data + 16 * L * i, o);
    if constexpr (T) {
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
                                  vextq_u8(o[2], o[2], 4)},
                         one = vdupq_n_u8(1);
        UNROLL
        for (int j = 0; j < 8; j++) {
#if defined(__ARM_FEATURE_SHA3)
            const uint8x16_t p = veor3q_u8(f[j], f[j + 3], f[j + 4]);
#else
            const uint8x16_t p = veorq_u8(veorq_u8(f[j], f[j + 3]), f[j + 4]);
#endif
            o[j] = vsliq_n_u8(f[j + 1], choice(one, p, f[j + 1]), 1);
        } // bits: the rest, p, bit 0
    }
    // [sign | low bits] plus 3 above the low bits is 011.. or 100.., the class flips the zeros and ones between.
    if constexpr (C) {
        const uint8x16_t m = vdupq_n_u8(uint8_t(3 << (E - 1)));
        UNROLL
        for (int j = 0; j < 8; j++) {
            const uint8x16_t c = vshrq_n_u8(vld1q_u8(r.classes + 128 * i + 16 * j), 7 - E);
#if defined(__ARM_FEATURE_SHA3)
            o[j] = vbcaxq_u8(vaddq_u8(o[j], m), c, vmvnq_u8(m));
#else
            o[j] = veorq_u8(vaddq_u8(o[j], m), vandq_u8(c, m));
#endif
        }
    }
    if constexpr (B == 8 && (C || T))
        for (int j = 0; j < 8; j++) o[j] = veorq_u8(o[j], vdupq_n_u8(128));
}

// Bit streams, least significant bit first. x holds the unread bits of a stream below a mark in the top bit, so the
// number of used bits is the number of leading zeros. One refill serves four codes: 7+4*11 < 63.
struct Reader {
    static constexpr uint64_t TOP = 1ull << 63;
    const uint8_t* p[8];
    uint64_t x[8];

    Reader(const uint8_t* data, const uint16_t* size) {
        for (int j = 0; j < 8; j++) {
            p[j] = data;
            x[j] = TOP;
            if (j < 7) data += size[j];
        }
    }

    static inline __attribute__((always_inline)) void four(uint64_t& v, const uint8_t*& q, const uint32_t* t,
                                                           uint8_t* o) {
        const uint64_t used = uint64_t(__builtin_clzll(v));
        q += used >> 3;
        uint64_t w;
        std::memcpy(&w, q, 8);
        v = (w | TOP) >> (used & 7);
        UNROLL
        for (int i = 0; i < 4; i++) {
            const uint32_t e = t[v & ((1u << CODE) - 1)];
            v >>= (e & 63);
            std::memcpy(o + 4 * i, &e, 4);
        }
    }

    // Class bytes of n blocks, 128 each.
    void next(const uint32_t* code, const uint16_t* block, int n, uint8_t* o) {
        const uint8_t *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3], *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
        uint64_t x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        for (int i = 0; i < n; i++, o += 128) {
            const uint32_t* t = code + (size_t(block[i] >> 12 & 3) << CODE);
            four(x0, p0, t, o);
            four(x1, p1, t, o + 16);
            four(x2, p2, t, o + 32);
            four(x3, p3, t, o + 48);
            four(x4, p4, t, o + 64);
            four(x5, p5, t, o + 80);
            four(x6, p6, t, o + 96);
            four(x7, p7, t, o + 112);
        }
        p[0] = p0;
        p[1] = p1;
        p[2] = p2;
        p[3] = p3;
        p[4] = p4;
        p[5] = p5;
        p[6] = p6;
        p[7] = p7;
        x[0] = x0;
        x[1] = x1;
        x[2] = x2;
        x[3] = x3;
        x[4] = x4;
        x[5] = x5;
        x[6] = x6;
        x[7] = x7;
    }

    // The first byte that is not used.
    const uint8_t* end(int j) const { return p[j] + (__builtin_clzll(x[j]) + 7) / 8; }
};

// Blocks of a coded panel sorted by width: group | tag. n: five counters of 12 bits, the last one for blocks with two
// digits.
struct Order {
    uint64_t n = 0;
    uint16_t list[GROUPS + 1];
    const uint8_t *data, *stream;
    const uint16_t* size;

    Order(const Tree& t, int panel) {
        const Codes& c = *t.codes;
        const uint8_t* h = t.base + t.at[panel];
        const Coded& q = *reinterpret_cast<const Coded*>(h);
        const int groups = t.k / 4;
        alignas(16) uint8_t v[GROUPS + 33];
        h += sizeof(Coded);
        for (int g = 0; g < groups; g += 32, h += 16) {
            const uint8x16_t x = vld1q_u8(h);
            vst1q_u8(v + g, vandq_u8(x, vdupq_n_u8(15)));
            vst1q_u8(v + g + 16, vshrq_n_u8(x, 4));
        }
        for (int g = 0; g < groups; g++) n += c.unit[v[g]];
        uint64_t at = (n * 0x1001001001ull) << 12; // running sums of the counters
        for (int g = 0; g < groups; g++) {
            const int k = v[g];
            list[k ? (at >> c.shift[k]) & 4095 : GROUPS] = uint16_t(g | c.tag[k]);
            at += c.unit[k];
        }
        data = h;
        stream = data + size_t(q.raw) * 16;
        size = q.size;
    }

    int count(int width) const { return int(n >> (12 * width)) & 4095; }
};

// f.operator()<width,coded,trellis>(run) for all blocks of a panel.
template <class Fn> inline void visit(const Tree& t, int p, Fn&& f) {
    if (!t.codes) {
        const Panel& q = t.dir[p];
        int n = 0;
        for (auto& d : q.count)
            for (int v : d) n += v;
        const uint8_t *ix = t.base + q.at,
                      *o = t.base + ((size_t(q.at) + size_t(n) * (t.narrow ? 1 : 2) + 15) & ~size_t(15));
        auto run = [&]<int B, bool T>(int d) {
            // Group numbers of one byte are widened.
            for (int left = q.count[d][B - 1]; left > 0;) {
                alignas(16) uint16_t w[256];
                const int m = t.narrow ? std::min(left, 256) : left;
                if (t.narrow)
                    for (int i = 0; i < m; i++) w[i] = ix[i];
                f.template operator()<B, false, T>(
                    Run{d, m, t.narrow ? w : reinterpret_cast<const uint16_t*>(ix), o, nullptr});
                ix += m * (t.narrow ? 1 : 2);
                o += 16 * (B - T) * m;
                left -= m;
            }
        };
        auto all = [&]<bool T>(int d) {
            if constexpr (!T) {
                run.template operator()<1, T>(d);
                run.template operator()<2, T>(d);
            }
            run.template operator()<3, T>(d);
            run.template operator()<4, T>(d);
            run.template operator()<5, T>(d);
            run.template operator()<6, T>(d);
            run.template operator()<7, T>(d);
            run.template operator()<8, T>(d);
        };
        if (t.compact) {
            all.template operator()<true>(0);
            all.template operator()<false>(1);
        } else
            all.template operator()<false>(0);
        return;
    }
    const Order o(t, p);
    Reader r(o.stream, o.size);
    const uint8_t* data = o.data;
    const uint16_t* g = o.list;
    alignas(64) uint8_t classes[64 * 128];
    auto run = [&]<int L, bool T>() {
        for (int left = o.count(L - 2); left > 0;) {
            const int m = std::min(left, 64);
            r.next(t.codes->table, g, m, classes);
            f.template operator()<L + 2 + T, true, T>(Run{0, m, g, data, classes});
            g += m;
            data += 16 * L * m;
            left -= m;
        }
    };
    if (!t.compact) {
        run.template operator()<2, false>();
        run.template operator()<3, false>();
        run.template operator()<4, false>();
        run.template operator()<5, false>();
        run.template operator()<6, false>();
        return;
    }
    run.template operator()<2, true>();
    run.template operator()<3, true>();
    run.template operator()<4, true>();
    run.template operator()<5, true>();
    for (int left = o.count(4); left > 0;) {
        const int m = std::min(left, 64);
        r.next(t.codes->table, g, m, classes);
        for (int i = 0; i < m; i++, g++) {
            f.template operator()<7, false, true>(Run{0, 1, g, data, nullptr});
            data += 96;
            const Run h{1, 1, g, data, classes + 128 * i};
            switch (*g >> 14) {
            case 0:
                f.template operator()<3, true, false>(h);
                data += 16;
                break;
            case 1:
                f.template operator()<4, true, false>(h);
                data += 32;
                break;
            case 2:
                f.template operator()<5, true, false>(h);
                data += 48;
                break;
            default: f.template operator()<6, true, false>(h); data += 64;
            }
        }
        left -= m;
    }
}

template <int N> void dot(const Tree& t, int p, const Row* x, int32_t* acc) {
    int32x4_t sum[2][N][8] = {};
    int64_t fix[N] = {};
    bool two = false;
    visit(t, p, [&]<int B, bool C, bool T>(const Run& q) {
        int32x4_t a[N][8];
        int64_t s[N] = {};
        std::memcpy(a, sum[q.digit], sizeof a);
        for (int b = 0; b < q.n; b++) {
            const size_t g = q.group[b] & 4095;
            uint8x16_t o[8];
            lanes<B, C, T>(q, b, o);
            UNROLL
            for (int r = 0; r < N; r++) {
                const auto add = [&](const int8_t* y) {
                    const int8x16_t v = vreinterpretq_s8_s32(
                        vld1q_dup_s32(reinterpret_cast<const int32_t*>(y + 4 * g)));
                    UNROLL
                    for (int j = 0; j < 8; j++) a[r][j] = vdotq_s32(a[r][j], vreinterpretq_s8_u8(o[j]), v);
                };
                add(x[r].x);
                uint32_t e;
                std::memcpy(&e, x[r].rest + 4 * g, 4);
                if (__builtin_expect(e != 0, 0)) add(x[r].rest);
                s[r] += x[r].sum[g];
            }
        }
        std::memcpy(sum[q.digit], a, sizeof a);
        two |= q.digit;
        for (int r = 0; r < N; r++) fix[r] += s[r] * offset(t, B) * (q.digit ? 128 : 1);
    });
    for (int r = 0; r < N; r++)
        for (int j = 0; j < 8; j++) {
            const int32x4_t v = two ? vaddq_s32(sum[0][r][j], vshlq_n_s32(sum[1][r][j], 7)) : sum[0][r][j];
            vst1q_s32(acc + R * r + 4 * j, vsubq_s32(v, vdupq_n_s32(int32_t(fix[r]))));
        }
}

// More rows: some blocks at a time are unpacked into the first level cache and serve all rows, two rows at a time.
template <int N>
void use(const uint8_t* w, const uint16_t* group, int n, const Row* x, int32_t* sum, int64_t* fix, int64_t by) {
    int32x4_t a[N][8];
    int64_t s[N] = {};
    for (int r = 0; r < N; r++)
        for (int j = 0; j < 8; j++) a[r][j] = vld1q_s32(sum + R * r + 4 * j);
    for (int i = 0; i < n; i++, w += 128) {
        const size_t g = group[i] & 4095;
        const int8_t* o = reinterpret_cast<const int8_t*>(w);
        const int8x16x4_t u = vld1q_s8_x4(o), v = vld1q_s8_x4(o + 64);
        UNROLL
        for (int r = 0; r < N; r++) {
            const auto add = [&](const int8_t* y) {
                const int8x16_t c = vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t*>(y + 4 * g)));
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
            s[r] += x[r].sum[g];
        }
    }
    for (int r = 0; r < N; r++) {
        for (int j = 0; j < 8; j++) vst1q_s32(sum + R * r + 4 * j, a[r][j]);
        fix[r] += s[r] * by;
    }
}

void dots(const Tree& t, int p, int rows, const Row* x, int32_t* acc) {
    constexpr int SOME = 64;
    alignas(64) int32_t sum[2][FEW * R];
    int64_t fix[FEW] = {};
    bool two = false;
    for (auto& s : sum) std::memset(s, 0, size_t(rows) * R * 4);
    visit(t, p, [&]<int B, bool C, bool T>(const Run& q) {
        two |= q.digit;
        for (int b = 0; b < q.n; b += SOME) {
            alignas(64) uint8_t w[SOME * 128];
            const int n = std::min(SOME, q.n - b);
            for (int i = 0; i < n; i++) {
                uint8x16_t o[8];
                lanes<B, C, T>(q, b + i, o);
                for (int j = 0; j < 8; j++) vst1q_u8(w + 128 * i + 16 * j, o[j]);
            }
            for (int r = 0; r < rows; r += 2)
                (rows - r == 1 ? use<1> : use<2>)(w, q.group + b, n, x + r, sum[q.digit] + R * r, fix + r,
                                                  offset(t, B) * (q.digit ? 128 : 1));
        }
    });
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < R; j += 4) {
            const int32x4_t v = vld1q_s32(sum[0] + R * r + j);
            vst1q_s32(acc + R * r + j, vsubq_s32(two ? vaddq_s32(v, vshlq_n_s32(vld1q_s32(sum[1] + R * r + j), 7)) : v,
                                                 vdupq_n_s32(int32_t(fix[r]))));
        }
}

// f(digit, group, lanes, width) for every block.
template <class Fn> void walk(const Tree& t, int p, Fn&& f) {
    visit(t, p, [&]<int B, bool C, bool T>(const Run& q) {
        for (int b = 0; b < q.n; b++) {
            uint8x16_t o[8];
            lanes<B, C, T>(q, b, o);
            f(q.digit, int(q.group[b] & 4095), o, B);
        }
    });
}

// Lanes to weights. 8-bit blocks of the token table of exact files carry the offset top, so every output has it.
inline int8x16_t value(const Tree& t, uint8x16_t v, int b) {
    return vreinterpretq_s8_u8(vaddq_u8(v, vdupq_n_u8(uint8_t(b == 8 ? 0 : t.top - (1 << (b - 1))))));
}

void turn(const uint8_t* x, int rows, size_t k, uint8_t* xp) {
    for (int i = 0; i < rows; i += 4) {
        const uint8_t* v[4];
        for (int j = 0; j < 4; j++) v[j] = x + size_t(std::min(rows - 1, i + j)) * k;
        size_t g = 0;
        for (; g + 16 <= k; g += 16) {
            const auto f = [&](int j) { return vreinterpretq_u32_u8(vld1q_u8(v[j] + g)); };
            const uint32x4x2_t a = vtrnq_u32(f(0), f(1)), b = vtrnq_u32(f(2), f(3));
            uint8_t* o = xp + 32 * g + 4 * i;
            const auto put = [&](int j, uint32x2_t p, uint32x2_t q) {
                vst1q_u8(o + 128 * j, vreinterpretq_u8_u32(vcombine_u32(p, q)));
            };
            put(0, vget_low_u32(a.val[0]), vget_low_u32(b.val[0]));
            put(1, vget_low_u32(a.val[1]), vget_low_u32(b.val[1]));
            put(2, vget_high_u32(a.val[0]), vget_high_u32(b.val[0]));
            put(3, vget_high_u32(a.val[1]), vget_high_u32(b.val[1]));
        }
        for (; g < k; g += 4)
            for (int j = 0; j < 4; j++) std::memcpy(xp + 32 * g + 4 * (i + j), v[j] + g, 4);
    }
}

// SDOT needs signed operands. x-128 is x with its top bit flipped. The caller adds 128*sum(w) back.
template <bool Signed, bool Pairs = false>
void tiles(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc) {
    const size_t groups = k / 4;
    const uint32x4_t flip = vdupq_n_u32(Signed ? 0 : 0x80808080);
    // Two rows at a time, the second one may be empty.
    for (size_t n = 0; n < panels; n++, w += groups * 128)
        for (int r = 0; r < rows; r += R, acc += Pairs ? R / 2 * R : R * R)
            for (int i = 0; i < std::min(R, rows - r); i += 2) {
                int32x4_t a[8] = {}, b[8] = {};
                const uint8_t* x = xp + size_t(r) * k + 4 * i;
                const int8_t* q = w;
                for (size_t g = 0; g < groups; g++, q += 128, x += 128) {
                    const uint32x2_t y = vreinterpret_u32_u8(vld1_u8(x));
                    const int8x16_t u = vreinterpretq_s8_u32(veorq_u32(vdupq_lane_u32(y, 0), flip)),
                                    v = vreinterpretq_s8_u32(veorq_u32(vdupq_lane_u32(y, 1), flip));
                    UNROLL
                    for (int j = 0; j < 8; j++) {
                        const int8x16_t c = vld1q_s8(q + 16 * j);
                        a[j] = vdotq_s32(a[j], c, u);
                        b[j] = vdotq_s32(b[j], c, v);
                    }
                }
                for (int j = 0; j < 8; j++) {
                    if (Pairs) {
                        vst1q_s32(acc + i / 2 * R + 4 * j, vmlaq_n_s32(b[j], a[j], 128));
                        continue;
                    }
                    vst1q_s32(acc + i * R + 4 * j, a[j]);
                    vst1q_s32(acc + (i + 1) * R + 4 * j, b[j]);
                }
            }
}

// Its millions of private byte loads dominate a TSan run and say nothing about sharing, so TSan skips this loop.
template <bool Signed>
__attribute__((no_sanitize("thread"))) void slow(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels,
                                                 int32_t* acc) {
    for (size_t n = 0; n < panels; n++, w += k * R, acc += size_t(rows + R - 1) / R * R * R)
        for (int i = 0; i < rows; i++)
            for (int c = 0; c < R; c++) {
                const uint8_t* x = xp + size_t(i / R) * R * k + 4 * (i % R);
                int32_t s = 0;
                for (size_t d = 0; d < k; d++) {
                    const uint8_t v = x[d / 4 * 128 + d % 4];
                    s += (Signed ? int32_t(int8_t(v)) : int32_t(v)) * w[(d / 4) * 128 + c * 4 + d % 4];
                }
                acc[i * R + c] = s;
            }
}

void slow_pairs(const uint8_t* xp, int rows, size_t k, const int8_t* w, size_t panels, int32_t* acc) {
    int32_t all[R * R];
    for (size_t n = 0; n < panels; n++, w += k * R, acc += R / 2 * R) {
        slow<true>(xp, rows, k, w, 1, all);
        for (int i = 0; i < rows / 2; i++)
            for (int c = 0; c < R; c++) acc[i * R + c] = 128 * all[2 * i * R + c] + all[(2 * i + 1) * R + c];
    }
}

void qk(const float* qp, int rows, const float* keys, size_t panels, float* s, size_t stride) {
    float q[HD];
    for (int i = 0; i < rows; i++) {
        for (int d = 0; d < HD; d++) q[d] = qp[d * R + i];
        neon_qk1(q, keys, panels, s + i * stride);
    }
}

void product(const float* p, const float* v, size_t n, float* y, int sum) {
    float32x4_t a[16];
    for (int j = 0; j < 16; j++) a[j] = sum == GO_ON ? vld1q_f32(y + 4 * j) : vdupq_n_f32(0);
    for (size_t t = 0; t < n; t++) {
        const float32x4_t x = vdupq_n_f32(p[t]);
        const float* o = v + t * HD;
        UNROLL
        for (int j = 0; j < 16; j++) a[j] = vfmaq_f32(a[j], x, vld1q_f32(o + 4 * j));
    }
    for (int j = 0; j < 16; j++) vst1q_f32(y + 4 * j, sum == ADD ? vaddq_f32(vld1q_f32(y + 4 * j), a[j]) : a[j]);
}

void pv(const float* p, size_t stride, int rows, const float* v, size_t n, float* y, float*, int sum) {
    for (int i = 0; i < rows; i++) product(p + i * stride, v, n, y + i * HD, sum);
}

const Isa fast{"neon", 128, turn, tiles<false>, tiles<true>, tiles<true, true>, qk, pv},
    ref{"scalar", 0, turn, slow<false>, slow<true>, slow_pairs, qk, pv};
} // namespace

#if defined(__aarch64__)
namespace {
template <int N> void score(const int8_t* x, size_t k, size_t next, const int8_t* w, int32_t* acc, size_t stride) {
    // 16 columns at a time keep every sum in a register.
    for (int h = 0; h < 2; h++) {
        int32x4_t a[N][4] = {};
        const int8_t *q = w + 64 * h, *u = x;
        for (size_t g = 0; g < k; g += 4, q += 128, u += 4) {
            const int8x16x4_t v = vld1q_s8_x4(q);
            UNROLL
            for (int r = 0; r < N; r++) {
                const int8x16_t c = vreinterpretq_s8_s32(
                    vld1q_dup_s32(reinterpret_cast<const int32_t*>(u + size_t(r) * next)));
                UNROLL
                for (int j = 0; j < 4; j++) a[r][j] = vdotq_s32(a[r][j], v.val[j], c);
            }
        }
        for (int r = 0; r < N; r++)
            for (int j = 0; j < 4; j++) vst1q_s32(acc + size_t(r) * stride + 16 * h + 4 * j, a[r][j]);
    }
}
} // namespace

void neon_scores(const int8_t* x, int rows, size_t k, size_t next, const int8_t* w, size_t step, size_t panels,
                 int32_t* acc, size_t stride) {
    for (size_t p = 0; p < panels; p++)
        for (int r = 0; r < rows; r += 3) {
            const int n = rows - r;
            (n == 1 ? score<1>
             : n == 2
                 ? score<2>
                 : score<3>)(x + size_t(r) * next, k, next, w + p * step, acc + size_t(r) * stride + p * R, stride);
        }
}
#endif

void cache_read(const Stream& s, const uint8_t* record, int8_t* out, Strides d) {
    for (int g = 0; g < 16; g++) {
        int8_t* o = out + size_t(g / 8) * d.half + size_t(g % 8) * d.group;
        const uint8_t* p = record + s.at[g];
        width(s.bits[g], [&]<int B>() {
            uint8x16_t v[8];
            unpack<B>(p, v);
            const uint8x16_t top = vdupq_n_u8(128);
            for (int j = 0; j < 8; j++)
                vst1q_s8(o + size_t(j) * d.lane, vreinterpretq_s8_u8(veorq_u8(vshlq_n_u8(v[j], 8 - B), top)));
        });
    }
}

void cache_write(const Stream& s, uint8_t* record, int first, int count, const int8_t* rows, bool value,
                 size_t stride) {
    static constexpr uint8_t turn[16] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    const uint8x16_t t = vld1q_u8(turn), top = vdupq_n_u8(128);
    for (int g = 0; g < 16; g++) {
        uint8_t* p = record + s.at[g];
        width(s.bits[g], [&]<int B>() {
            uint8x16_t v[8];
            if (count < R) unpack<B>(p, v);
            for (int j = first / 4; j < (first + count + 3) / 4; j++) {
                uint32_t w[4];
                const uint8x16_t old = count < R ? v[j] : top;
                vst1q_u8(reinterpret_cast<uint8_t*>(w), value ? vqtbl1q_u8(old, t) : old);
                for (int i = 0; i < 4; i++) {
                    const int r = 4 * j + i - first;
                    if (r < 0 || r >= count) continue;
                    uint8x8_t x = vdup_n_u8(0);
                    x = vreinterpret_u8_u32(vld1_lane_u32(reinterpret_cast<const uint32_t*>(rows + size_t(r) * stride + 4 * g),
                                                          vreinterpret_u32_u8(x), 0));
                    x = veor_u8(x, vdup_n_u8(128));
                    if constexpr (B < 8) x = vshr_n_u8(x, 8 - B);
                    vst1_lane_u32(w + i, vreinterpret_u32_u8(x), 0);
                }
                const uint8x16_t n = vld1q_u8(reinterpret_cast<uint8_t*>(w));
                v[j] = value ? vqtbl1q_u8(n, t) : n;
            }
            pack<B>(v, p);
        });
    }
}

void tree_dot(const Tree& t, int p, int rows, const Row* x, int32_t* acc) {
    if (t.grid) return (t.fours ? fours_dot(t, p, rows, x, acc) : grid_dot(t, p, rows, x, acc));
    if (rows == 1)
        dot<1>(t, p, x, acc);
    else
        dots(t, p, rows, x, acc);
}

int tree_unfold(const Tree& t, int p, int8_t* first, int32_t* sum, uint16_t* list, int8_t* second) {
    if (t.grid) return (t.fours ? fours_unfold : grid_unfold)(t, p, first, sum, list, second);
    if (t.compact) std::memset(first, 0, size_t(t.k) * R); // blocks of zeros are not stored
    int32x4_t s[2][8] = {};
    const int8x16_t one = vdupq_n_s8(1);
    int n = 0;
    walk(t, p, [&](int d, int g, const uint8x16_t* o, int b) {
        int8_t* to = first + size_t(g) * 128;
        if (d) {
            to = second + size_t(n) * 128;
            list[n++] = uint16_t(g);
        }
        for (int j = 0; j < 8; j++) {
            const int8x16_t v = value(t, o[j], b);
            vst1q_s8(to + 16 * j, v);
            s[d][j] = vdotq_s32(s[d][j], v, one);
        }
    });
    for (int j = 0; j < 8; j++) vst1q_s32(sum + 4 * j, vaddq_s32(s[0][j], vshlq_n_s32(s[1][j], 7)));
    return n;
}

void tree_rows(const Tree& t, int p, int column, int count, int16_t* out) {
    if (t.grid) return (t.fours ? fours_rows : grid_rows)(t, p, column, count, out);
    std::memset(out, 0, size_t(count) * size_t(t.k) * 2);
    walk(t, p, [&](int d, int g, const uint8x16_t* o, int b) {
        for (int c = column; c < column + count; c++) {
            int8_t v[16];
            vst1q_s8(v, value(t, o[c / 4], b));
            int16_t* to = out + size_t(c - column) * size_t(t.k) + 4 * g;
            for (int j = 0; j < 4; j++) to[j] = int16_t(to[j] + v[4 * (c & 3) + j] * (d ? 128 : 1));
        }
    });
}

void neon_floats(const int32_t* acc, int rows, Columns c, const int32_t* shift, const float* scale, float low,
                 float high, float* out, size_t stride, bool add) {
    int32x4_t t[8];
    float32x4_t w[8], b[8];
    for (int g = 0; g < 8; g++) t[g] = c.sum ? vld1q_s32(c.sum + 4 * g) : vdupq_n_s32(0);
    if (c.scale)
        for (int g = 0; g < 8; g++) {
            w[g] = vmulq_n_f32(vcvt_f32_f16(vld1_f16(c.scale + 4 * g)), c.unit);
            b[g] = vmulq_n_f32(vcvt_f32_f16(vld1_f16(c.bias + 4 * g)), c.base);
        }
    for (int r = 0; r < rows; r++, acc += R, out += stride) {
        const int32x4_t z = vdupq_n_s32(shift[r]);
        const float32x4_t s[2] = {vdupq_n_f32(scale[r] * low), vdupq_n_f32(scale[r] * high)};
        UNROLL
        for (int g = 0; g < 8; g++) {
            const float32x4_t n = vcvtq_f32_s32(vmlaq_s32(vld1q_s32(acc + 4 * g), t[g], z)),
                              v = c.scale ? vfmaq_f32(b[g], n, vmulq_f32(s[0], w[g])) : vmulq_f32(n, s[g / 4]);
            vst1q_f32(out + 4 * g, add ? vaddq_f32(vld1q_f32(out + 4 * g), v) : v);
        }
    }
}

void neon_whole(const int32_t* acc, int rows, const int32_t* sum, const int32_t* shift, int32_t* out, size_t stride) {
    for (int r = 0; r < rows; r++, acc += R, out += stride)
        for (int g = 0; g < R; g += 4) {
            const int32x4_t a = vld1q_s32(acc + g);
            vst1q_s32(out + g, sum ? vmlaq_n_s32(a, vld1q_s32(sum + g), shift[r]) : a);
        }
}

bool tree_table(const uint8_t* lengths, uint32_t* table) {
    // Canonical codes: ordered by length, then by symbol. Entry: length, class of weight i in the top bits of byte i.
    for (int s = 0; s < SHAPES; s++, lengths += 256, table += 1 << CODE) {
        uint32_t next = 0;
        for (int v = 0; v < 256; v++)
            if (!lengths[v] || lengths[v] > CODE) return false;
        for (int l = 1; l <= CODE; l++)
            for (int v = 0; v < 256; v++)
                if (lengths[v] == l) {
                    const uint32_t first = next;
                    next += 1u << (CODE - l);
                    if (next > 1u << CODE) return false;
                    uint32_t c = 0, e = uint32_t(l);
                    for (int i = 0; i < l; i++) c |= (first >> (CODE - 1 - i) & 1) << i;
                    for (int i = 0; i < 4; i++) e |= uint32_t(v >> (2 * i) & 3) << (6 + 8 * i);
                    for (; c < 1u << CODE; c += 1u << l) table[c] = e;
                }
        if (next != 1u << CODE) return false;
    }
    return true;
}

bool tree_codes(const uint8_t* lengths, const uint8_t* classes, bool compact, Codes& c) {
    if (!tree_table(lengths, c.table)) return false;
    c.unit[0] = 0;
    c.tag[0] = 0;
    c.shift[0] = c.low[0] = 0;
    for (int v = 1; v < 16; v++) {
        const int low = classes[v] & 15, shape = classes[v] >> 4;
        const bool wide = compact && low > 6;
        if (shape >= SHAPES || low < 2 || (compact ? low == 6 || low > 10 : low > 6)) return false;
        c.low[v] = uint8_t(low);
        c.shift[v] = uint8_t(12 * (wide ? 4 : low - 2));
        c.unit[v] = 1ull << c.shift[v];
        c.tag[v] = uint16_t(shape << 12 | (wide ? low - 7 : 0) << 14);
    }
    return true;
}

bool tree_check(const Tree& t, int p, int64_t from, int64_t to) {
    if (t.grid) return (t.fours ? fours_check : grid_check)(t, p, from, to);
    const int64_t groups = t.k / 4;
    if (!t.codes) {
        const Panel& q = t.dir[p];
        int64_t c[2] = {0, 0}, b = 0;
        for (int d = 0; d < 2; d++)
            for (int j = 0; j < 8; j++) {
                c[d] += q.count[d][j];
                b += int64_t(q.count[d][j]) * 16 * (j + 1 - (t.compact && !d));
            }
        if (c[0] > groups || c[1] > groups ||
            (t.compact ? q.count[0][0] || q.count[0][1] || q.count[1][7] : c[0] != groups || c[1]))
            return false;
        const int64_t head = ((c[0] + c[1]) * (t.narrow ? 1 : 2) + 15) / 16 * 16;
        if (q.at < from || q.at % 16 || q.at > to - head - b) return false;
        std::vector<uint8_t> seen(static_cast<size_t>(groups));
        for (int64_t j = 0; j < c[0] + c[1]; j++) {
            const int64_t g = t.narrow ? t.base[q.at + j] : reinterpret_cast<const uint16_t*>(t.base + q.at)[j];
            const uint8_t bit = j < c[0] ? 1 : 2;
            if (g >= groups || (seen[size_t(g)] & bit)) return false;
            seen[size_t(g)] |= bit;
        }
        return true;
    }
    // Damaged codes read less than 6 bytes per block of a batch beyond the end, see SPARE.
    const int64_t at = t.at[p], head = int64_t(sizeof(Coded)) + (groups + 31) / 32 * 16;
    if (at < from || at % 16 || at > to - head) return false;
    const Order o(t, p);
    const uint8_t *classes = t.base + at + sizeof(Coded), *limit = t.base + to;
    int64_t raw = 0, used = 0;
    for (int64_t g = 0; g < (groups + 31) / 32 * 32; g++) {
        const int v = classes[g / 32 * 16 + g % 16] >> (g & 16 ? 4 : 0) & 15;
        if (!v) continue;
        if (g >= groups) return false;
        raw += t.codes->low[v];
        used++;
    }
    if (raw != (o.stream - o.data) / 16 || o.data > limit || o.stream - o.data > limit - o.data) return false;
    int64_t total = 0;
    for (int j = 0; j < 7; j++) total += o.size[j];
    if (total > limit - o.stream) return false;
    Reader r(o.stream, o.size);
    const uint8_t* start[9];
    for (int j = 0; j < 8; j++) start[j] = r.p[j];
    start[8] = limit;
    alignas(64) uint8_t buffer[64 * 128];
    for (const uint16_t* g = o.list; used > 0; used -= 64, g += 64) {
        r.next(t.codes->table, g, int(std::min<int64_t>(used, 64)), buffer);
        for (int j = 0; j < 8; j++)
            if (r.end(j) > start[j + 1]) return false;
    }
    for (int j = 0; j < 7; j++)
        if (r.end(j) != start[j + 1]) return false;
    return true;
}

void neon_qk1(const float* q, const float* keys, size_t panels, float* s) {
    size_t n = 0;
    for (; n + 4 <= panels; n += 4, keys += 4 * HD * 16) {
        float32x4_t a[16] = {};
        for (int d = 0; d < HD; d++) {
            const float32x4_t x = vdupq_n_f32(q[d]);
            UNROLL
            for (int j = 0; j < 16; j++)
                a[j] = vfmaq_f32(a[j], x, vld1q_f32(keys + (j / 4) * HD * 16 + d * 16 + (j % 4) * 4));
        }
        for (int j = 0; j < 16; j++) vst1q_f32(s + n * 16 + 4 * j, a[j]);
    }
    for (; n < panels; n++, keys += HD * 16) {
        float32x4_t a[4] = {};
        for (int d = 0; d < HD; d++) {
            const float32x4_t x = vdupq_n_f32(q[d]);
            for (int j = 0; j < 4; j++) a[j] = vfmaq_f32(a[j], x, vld1q_f32(keys + d * 16 + j * 4));
        }
        for (int j = 0; j < 4; j++) vst1q_f32(s + n * 16 + 4 * j, a[j]);
    }
}

void neon_qk3(const float* q, const float* keys, size_t panels, float* s, size_t stride) {
    for (size_t n = 0; n < panels; n++, keys += HD * 16) {
        float32x4_t a[12] = {};
        for (int d = 0; d < HD; d++) {
            const float32x4_t k[4] = {vld1q_f32(keys + d * 16), vld1q_f32(keys + d * 16 + 4),
                                      vld1q_f32(keys + d * 16 + 8), vld1q_f32(keys + d * 16 + 12)};
            UNROLL
            for (int i = 0; i < 3; i++) {
                const float32x4_t x = vld1q_dup_f32(q + i * HD + d);
                UNROLL
                for (int j = 0; j < 4; j++) a[i * 4 + j] = vfmaq_f32(a[i * 4 + j], x, k[j]);
            }
        }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++) vst1q_f32(s + i * stride + n * 16 + 4 * j, a[i * 4 + j]);
    }
}

#if defined(__aarch64__)
const Isa* neon_isa() { return &fast; }
#else
const Isa* neon_isa() { return fast_isa(fast); }
#endif

const Isa* scalar_isa() { return &ref; }
} // namespace zd
