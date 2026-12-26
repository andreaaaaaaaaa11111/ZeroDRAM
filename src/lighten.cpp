// Makes the experts of a large model lighter: every weight is rounded again, to numbers that are further apart. This needs
// neither the original nor samples of texts, and one expert at a time is enough. So a computer can do it with a model that it
// could not store: while the file comes from the network, only the lighter experts are written.
//
// The numbers of a row of a block must follow the trellis of the format (see grid.hpp), a circle of 32 steps through 16 states.
// For every one of them there are four new numbers next to the old one, with different pairs of low bits; which pair it can be
// depends on the way. The rows of four blocks are looked for side by side, in 16 lanes of a vector: once around and a bit more, which
// tells where the best way goes through the start of the circle, and once more from there and back to it. The cost of what is
// written is about 2% above that of the best way. Everything is done with whole numbers, so all computers make the same file.
#include "lighten.hpp"
#include "lanes.hpp"
#include "unroll.hpp"
#include "zerodram.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace zd {
namespace {
constexpr int STATES = 16, LANES = 16, AFTER = 24;
constexpr int64_t FULL = 1 << 20; // the square of the new step, in the choice of a kind
constexpr int FAR = 2047;         // larger numbers are rare, and go through the trellis one row at a time

inline int32x4_t add_squares(int32x4_t sum, int16x8_t v) {
#if defined(__aarch64__)
    return vmlal_high_s16(vmlal_s16(sum, vget_low_s16(v), vget_low_s16(v)), v, v);
#else
    return _mm_add_epi32(sum, _mm_madd_epi16(v, v));
#endif
}

// Bit j of a state is the lowest bit of the number j-2 steps before. label: the two lowest bits of the number on the way from a
// state p with the new bit q.
constexpr int label(int p, int q) { return 2 * ((p >> 3 ^ p ^ q) & 1) + (p >> 2 & 1); }

// The column of a step of the circle.
constexpr int column(int i) { return 4 * (i & 7) + (i >> 3); }

// A kind of blocks with the new step.
struct Fit {
    int32_t factor;  // of a number in quarters of the old step: gives 16 times the new number, in units of 2^-11
    int low, high;   // where the first of four neighbours can be
    int last;        // the largest number, in quarters of the old step
    int64_t in, out; // what a number loses on average, and for the square of its distance from the largest one
    int near;        // up to this distance it is the first of them
    int64_t price;   // of a block

    Fit() = default;
    Fit(int kind, float step, float bit) {
        const int half = 1 << (KIND[kind].bits - 1), t = KIND[kind].by;
        const double full = double(FULL), width = double(step) * t;
        factor = int32_t(std::nearbyint(16384 / width));
        low = -half;
        high = half - 4;
        last = int(std::nearbyint(width * (2 * half - 1)));
        in = int64_t(std::nearbyint((half == 2 ? .33 : .28) * t * t / 4 * full));
        out = int64_t(std::nearbyint(full / (16. * double(step) * double(step))));
        near = int(std::sqrt(double(in) / double(out)));
        price = int64_t(std::nearbyint(double(bit) * full * (128 * (half == 2 ? 1 : KIND[kind].bits - 1) + 8))) + 128 * in;
    }
};

struct Fits {
    Fit fit[KINDS];

    Fits(float step, float bit) {
        for (int i = 0; i < KINDS; i++) fit[i] = Fit(i, step, bit);
    }
};

// The kind for a block with these numbers. -1: it becomes zero. most: the largest one.
int choose(const Fits& f, const int16_t* v, int& most) {
    int16x8_t a[16], top = vdupq_n_s16(0);
    int32x4_t all = vdupq_n_s32(0);
    for (int i = 0; i < 16; i++) {
        a[i] = vabsq_s16(vld1q_s16(v + 8 * i));
        top = vmaxq_s16(top, a[i]);
        all = add_squares(all, a[i]);
    }
    most = vmaxvq_s16(top);
    if (!most) return -1;
    int64_t best = f.fit[0].out * vaddvq_s32(all);
    int kind = -1;
    // The smallest kind with a certain step that has room for all numbers, and those below it.
    static constexpr int SORT[2][10] = {{0, 1, 2, 3, 4, 5, 6, 13, 14, 15}, {7, 8, 9, 10, 11, 12, -1}};
    for (const auto& sort : SORT) {
        int i = 0;
        while (i < 9 && sort[i + 1] >= 0 && most > f.fit[sort[i]].last + f.fit[sort[i]].near) i++;
        for (; i >= 0; i--) {
            const Fit& x = f.fit[sort[i]];
            int64_t more = 0;
            if (most > x.last + x.near) {
                const int16x8_t last = vdupq_n_s16(int16_t(x.last)), near = vdupq_n_s16(int16_t(x.near));
                int32x4_t sum = vdupq_n_s32(0);
                int16x8_t count = vdupq_n_s16(0);
                UNROLL
                for (int j = 0; j < 16; j++) {
                    const int16x8_t z = vsubq_s16(a[j], last);
                    const uint16x8_t outside = vcgtq_s16(z, near);
                    sum = add_squares(sum, vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_s16(z), outside)));
                    count = vaddq_s16(count, vreinterpretq_s16_u16(outside));
                }
                more = x.out * vaddvq_s32(sum) + x.in * vaddvq_s16(count);
                if (more >= best) break; // with fewer bits it is even more
            }
            if (x.price + more < best) {
                best = x.price + more;
                kind = sort[i];
            }
        }
    }
    return kind;
}

// The four neighbours of a number: the first one, and what each of them costs, in 1/16 of the square of its step, by its two
// lowest bits.
int neighbours(const Fit& f, int v, int* cost) {
    const int u = int((int64_t(v) * f.factor + 1024) >> 11), from = std::clamp(((u - 8) >> 4) - 1, f.low, f.high),
              a = std::clamp(u - 32 - 16 * from, -4000, 4000);
    int least = 1 << 30;
    for (int j = 0; j < 4; j++) {
        const int d = 2 * j - 3; // half steps from the middle of the four
        cost[(from + j) & 3] = 4 * d * d - d * a;
        least = std::min(least, 4 * d * d - d * a);
    }
    for (int j = 0; j < 4; j++) cost[j] -= least;
    return from;
}

// The best way of a row that begins where the best way without this condition ends.
void one(const Fit& f, const int16_t* v, int row, int* y) {
    int cost[R][4], from[R];
    uint8_t up[R][STATES];
    for (int i = 0; i < R; i++) from[i] = neighbours(f, v[4 * column(i) + row], cost[i]);
    int64_t m[STATES] = {}, n[STATES];
    int end = 0;
    for (int lap = 0; lap < 2; lap++) {
        if (lap)
            for (int s = 0; s < STATES; s++) m[s] = s == end ? 0 : int64_t(1) << 40;
        for (int i = 0; i < R; i++) {
            for (int s = 0; s < STATES; s++) {
                const int p = s >> 1;
                const int64_t a = m[p] + cost[i][label(p, s & 1)], b = m[p | 8] + cost[i][label(p | 8, s & 1)];
                up[i][s] = b < a;
                n[s] = std::min(a, b);
            }
            std::memcpy(m, n, sizeof m);
        }
        if (!lap) end = int(std::min_element(m, m + STATES) - m);
    }
    for (int i = R - 1, s = end; i >= 0; i--) {
        const int p = s >> 1 | up[i][s] << 3;
        y[i] = from[i] + ((label(p, s & 1) - from[i]) & 3);
        s = p;
    }
}

// The rows of four blocks.
class Rows {
public:
    // out: the digits without bit 1, in the order of a block
    void find(const Fit* const* f, const int16_t* const* v, uint8_t (*out)[128]) {
        int16x8_t factor[2], low[2], high[2];
        for (int h = 0; h < 2; h++) {
            const auto pair = [&](int a, int b) { return vcombine_s16(vget_low_s16(vdupq_n_s16(int16_t(a))), vget_low_s16(vdupq_n_s16(int16_t(b)))); };
            const Fit &a = *f[2 * h], &b = *f[2 * h + 1];
            factor[h] = pair(a.factor, b.factor);
            low[h] = pair(a.low, b.low);
            high[h] = pair(a.high, b.high);
        }
        const uint8x16_t half = vmvnq_u8(vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(vsubq_s16(low[0], vdupq_n_s16(1))),
                                                                       vmovn_s16(vsubq_s16(low[1], vdupq_n_s16(1)))))); // -low
        for (int i = 0; i < R; i++) {
            const int at = 4 * column(i);
            int16x8_t first[2], a[2];
            for (int h = 0; h < 2; h++) {
                const int16x8_t x = vcombine_s16(vld1_s16(v[2 * h] + at), vld1_s16(v[2 * h + 1] + at)),
                                u = vqrdmulhq_s16(vshlq_n_s16(x, 4), factor[h]);
                first[h] = vminq_s16(vmaxq_s16(vsubq_s16(vshrq_n_s16(vsubq_s16(u, vdupq_n_s16(8)), 4), vdupq_n_s16(1)), low[h]), high[h]);
                a[h] = vsubq_s16(vsubq_s16(u, vdupq_n_s16(32)), vshlq_n_s16(first[h], 4));
            }
            const int8x16_t side = vcombine_s8(vqmovn_s16(a[0]), vqmovn_s16(a[1]));
            const uint8x16_t f8 = vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(first[0]), vmovn_s16(first[1])));
            neighbours(side, f8, cost[i]);
            turn[i] = f8;
            from[i] = vaddq_u8(f8, half);
        }
        // What lies before and after the start of the circle tells where the best way goes through it.
        uint8x16_t m[STATES], y[R];
        for (auto& x : m) x = vdupq_n_u8(0);
        lap<false>(m, R);
        lap<true>(m, AFTER);
        const uint8x16_t end = back(best(m), AFTER, y);
        for (int s = 0; s < STATES; s++) m[s] = vmvnq_u8(vceqq_u8(end, vdupq_n_u8(uint8_t(s))));
        lap<true>(m, R);
        const uint8x16_t start = back(end, R, y);
        for (int w = 0; w < 8; w++) {
            const auto word = [&](int h) { return vreinterpretq_s32_u8(y[w + 8 * h]); };
            const int32x4_t a = vzip1q_s32(word(0), word(2)), b = vzip2q_s32(word(0), word(2)), c = vzip1q_s32(word(1), word(3)),
                            d = vzip2q_s32(word(1), word(3));
            vst1q_u8(out[0] + 16 * w, vreinterpretq_u8_s32(vzip1q_s32(a, c)));
            vst1q_u8(out[1] + 16 * w, vreinterpretq_u8_s32(vzip2q_s32(a, c)));
            vst1q_u8(out[2] + 16 * w, vreinterpretq_u8_s32(vzip1q_s32(b, d)));
            vst1q_u8(out[3] + 16 * w, vreinterpretq_u8_s32(vzip2q_s32(b, d)));
        }
        if (!same_bytes(start, end)) { // some costs were too large for a byte
            uint8_t s[LANES], e[LANES];
            vst1q_u8(s, start);
            vst1q_u8(e, end);
            for (int l = 0; l < LANES; l++)
                if (s[l] != e[l]) {
                    int z[R];
                    one(*f[l / 4], v[l / 4], l % 4, z);
                    for (int i = 0; i < R; i++) out[l / 4][4 * column(i) + l % 4] = digit(z[i] - f[l / 4]->low);
                }
        }
    }

    // Without bit 1.
    static uint8_t digit(int y) { return uint8_t((y >> 2) << 1 | (y & 1)); }

private:
    static bool same_bytes(uint8x16_t a, uint8x16_t b) { return !vmaxvq_u32(vreinterpretq_u32_u8(veorq_u8(a, b))); }

    // As above. a: 16 times the distance from the middle of the four.
    static void neighbours(int8x16_t a, uint8x16_t from, uint8x16_t* cost) {
        const uint8x16_t right = vcgtq_s8(a, vdupq_n_s8(0)), n = vminq_u8(vreinterpretq_u8_s8(vabsq_s8(a)), vdupq_n_u8(60)), t = vaddq_u8(n, n),
                         wide = vdupq_n_u8(32), near3 = vqsubq_u8(wide, t), near1 = vqsubq_u8(t, wide), far1 = vqaddq_u8(t, near1),
                         far3 = vqaddq_u8(near3, vqaddq_u8(t, vqaddq_u8(t, t)));
        const uint8x16_t c[4] = {vbslq_u8(right, far3, near3), vbslq_u8(right, far1, near1), vbslq_u8(right, near1, far1),
                                 vbslq_u8(right, near3, far3)};
        const uint8x16_t odd = vtstq_u8(from, vdupq_n_u8(1)), two = vtstq_u8(from, vdupq_n_u8(2));
        uint8x16_t b[4];
        UNROLL
        for (int l = 0; l < 4; l++) b[l] = vbslq_u8(odd, c[(l + 3) & 3], c[l]);
        UNROLL
        for (int l = 0; l < 4; l++) cost[l] = vbslq_u8(two, b[(l + 2) & 3], b[l]);
    }

    // Bit 7-s of a lane is set if it is set in x[s].
    static uint8x16_t bits(const uint8x16_t* x) {
        uint8x16_t o = vsriq_n_u8(x[0], x[1], 1);
        o = vsriq_n_u8(o, x[2], 2);
        o = vsriq_n_u8(o, x[3], 3);
        o = vsriq_n_u8(o, x[4], 4);
        o = vsriq_n_u8(o, x[5], 5);
        o = vsriq_n_u8(o, x[6], 6);
        return vsriq_n_u8(o, x[7], 7);
    }

    static void rest(uint8x16_t* m) {
        uint8x16_t least = m[0];
        UNROLL
        for (int s = 1; s < STATES; s++) least = vminq_u8(least, m[s]);
        UNROLL
        for (int s = 0; s < STATES; s++) m[s] = vqsubq_u8(m[s], least);
    }

    // The first n steps of the circle. NOTE: keep the ways.
    template <bool NOTE> void lap(uint8x16_t* m, int n) {
        for (int i = 0; i < n; i++) {
            const uint8x16_t* const c = cost[i];
            uint8x16_t next[STATES], lower[STATES];
            UNROLL
            for (int p = 0; p < 8; p++) {
                const uint8x16_t x = c[label(p, 0)], y = c[label(p, 1)], a = m[p], b = m[p + 8], a0 = vqaddq_u8(a, x), b0 = vqaddq_u8(b, y),
                                 a1 = vqaddq_u8(a, y), b1 = vqaddq_u8(b, x);
                next[2 * p] = vminq_u8(a0, b0);
                next[2 * p + 1] = vminq_u8(a1, b1);
                if constexpr (NOTE) {
                    lower[2 * p] = vceqq_u8(next[2 * p], a0);
                    lower[2 * p + 1] = vceqq_u8(next[2 * p + 1], a1);
                }
            }
            if constexpr (NOTE) {
                way[i][0] = bits(lower);
                way[i][1] = bits(lower + 8);
            }
            if (i % 8 == 7) rest(next);
            UNROLL
            for (int s = 0; s < STATES; s++) m[s] = next[s];
        }
    }

    // The state with the lowest cost.
    static uint8x16_t best(const uint8x16_t* m) {
        uint8x16_t least = m[0], s = vdupq_n_u8(0);
        UNROLL
        for (int i = 1; i < STATES; i++) {
            const uint8x16_t n = vminq_u8(least, m[i]);
            s = vbslq_u8(vceqq_u8(n, least), s, vdupq_n_u8(uint8_t(i)));
            least = n;
        }
        return s;
    }

    // Goes back from the states after n steps to the start of the circle. y: the digits without bit 1.
    uint8x16_t back(uint8x16_t s, int n, uint8x16_t* y) const {
        static const uint8_t BIT[16] = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
        const uint8x16_t bit = vld1q_u8(BIT), eight = vdupq_n_u8(8), one = vdupq_n_u8(1), three = vdupq_n_u8(3);
        for (int i = n - 1; i >= 0; i--) {
            const uint8x16_t all = vbslq_u8(vtstq_u8(s, eight), way[i][1], way[i][0]), lower = vtstq_u8(all, vqtbl1q_u8(bit, s)),
                             shifted = vshrq_n_u8(s, 1), p = vorrq_u8(shifted, vbicq_u8(eight, lower)),
                             odd = vandq_u8(veorq_u8(veorq_u8(vshrq_n_u8(p, 3), shifted), s), one),
                             low = vorrq_u8(vaddq_u8(odd, odd), vshrq_n_u8(s, 3)),
                             o = vaddq_u8(from[i], vandq_u8(vsubq_u8(low, turn[i]), three));
            y[i] = vorrq_u8(vshlq_n_u8(vshrq_n_u8(o, 2), 1), vandq_u8(o, one));
            s = p;
        }
        return s;
    }

    uint8x16_t cost[R][4], from[R], turn[R], way[R][2];
};

// Writes the bits of a block [32][4].
uint8_t* planes(int bits, const uint8_t* v, uint8_t* out) {
    width(bits, [&]<int B>() {
        uint8x16_t x[8];
        for (int j = 0; j < 8; j++) x[j] = vld1q_u8(v + 16 * j);
        pack<B>(x, out);
    });
    return out + 16 * bits;
}

struct Work {
    std::vector<int8_t> first, second;
    std::vector<uint16_t> list;
    std::vector<int16_t> wide; // the numbers of a panel, [groups][32][4]
    std::vector<uint8_t> data[KINDS];
    uint8_t group[KINDS][SECTION];
    Rows rows;
};

// The blocks of a section.
void section(Work& w, const Fits& f, const int16_t* v, size_t groups, std::vector<uint8_t>& out) {
    uint16_t count[KINDS] = {};
    uint8_t* end[KINDS];
    for (int i = 0; i < KINDS; i++) {
        if (w.data[i].empty()) w.data[i].resize(size_t(SECTION) * 16 * size_t(KIND[i].bits - 1));
        end[i] = w.data[i].data();
    }
    alignas(16) static const int16_t ZERO[128] = {};
    int waiting = 0, kind[4];
    size_t place[4];
    const auto put = [&](int k, size_t g, const uint8_t* lo, const uint8_t* hi) {
        const int b = KIND[k].bits;
        w.group[k][count[k]++] = uint8_t(g);
        end[k] = planes(b > 8 ? 6 : b - 1, lo, end[k]);
        if (b > 8) end[k] = planes(b - 7, hi, end[k]);
    };
    const auto flush = [&] {
        if (!waiting) return;
        const Fit* fit[4];
        const int16_t* from[4];
        for (int i = 0; i < 4; i++) {
            fit[i] = &f.fit[i < waiting ? kind[i] : 0];
            from[i] = i < waiting ? v + 128 * place[i] : ZERO;
        }
        alignas(16) uint8_t lo[4][128];
        w.rows.find(fit, from, lo);
        for (int i = 0; i < waiting; i++) put(kind[i], place[i], lo[i], nullptr);
        waiting = 0;
    };
    for (size_t g = 0; g < groups; g++) {
        int most;
        const int k = choose(f, v + 128 * g, most);
        if (k < 0) continue;
        if (KIND[k].bits <= 8 && most <= FAR) {
            kind[waiting] = k;
            place[waiting++] = g;
            if (waiting == 4) flush();
            continue;
        }
        flush();
        uint8_t lo[128], hi[128];
        const Fit& x = f.fit[k];
        for (int r = 0; r < 4; r++) {
            int y[R];
            one(x, v + 128 * g, r, y);
            for (int i = 0; i < R; i++) {
                const int o = y[i] - x.low, n = 4 * column(i) + r;
                lo[n] = Rows::digit(KIND[k].bits > 8 ? o & 127 : o);
                hi[n] = uint8_t(o >> 7);
            }
        }
        put(k, g, lo, hi);
    }
    flush();
    const auto add = [&](const void* p, size_t n) {
        const uint8_t* const b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    add(count, sizeof count);
    for (int i = 0; i < KINDS; i++) add(w.group[i], count[i]);
    out.resize((out.size() + 15) / 16 * 16);
    for (int i = 0; i < KINDS; i++) add(w.data[i].data(), size_t(end[i] - w.data[i].data()));
}
} // namespace

std::vector<uint8_t> lighten(const Tight::Form& f, const uint8_t* p, size_t bytes, float step, float price) {
    const size_t front = f.front();
    if (bytes < front || !(step >= 1 && step <= 16)) return {};
    const Expert x(p, f.dim, f.hidden, f.sized);
    const Fits fits(step, price);
    static thread_local std::unique_ptr<Work> own(new Work);
    Work& w = *own;
    std::vector<uint8_t> out(front);
    out.reserve(bytes);
    std::memcpy(out.data(), p, front);
    size_t entry = sizeof(ExpertHead) + size_t(f.hidden) * (f.sized ? 4 : 2); // of the next panel in the list of their places
    for (int part = 0; part < 2; part++) {
        const Tree& t = x.t[part];
        const size_t k = size_t(t.k), groups = k / 4;
        w.first.resize(k * R);
        w.second.resize(k * R);
        w.list.resize(groups);
        w.wide.resize(k * R);
        for (int panel = 0; panel < t.panels; panel++, entry += 4) {
            alignas(16) int32_t sum[R];
            const int two = grid_unfold(t, panel, w.first.data(), sum, w.list.data(), w.second.data());
            for (size_t i = 0; i < k * R; i++) w.wide[i] = w.first[i];
            for (int j = 0; j < two; j++) {
                int16_t* const v = w.wide.data() + size_t(w.list[size_t(j)]) * 128;
                for (size_t i = 0; i < 128; i++) v[i] = int16_t(v[i] + 128 * w.second[size_t(j) * 128 + i]);
            }
            const uint8_t* const side = t.base + size_t(t.grid[panel]) * 16 - sizeof(Side);
            out.insert(out.end(), side, side + sizeof(Side));
            const uint32_t at = uint32_t(out.size() / 16);
            std::memcpy(out.data() + entry, &at, 4);
            for (size_t from = 0; from < groups; from += SECTION)
                section(w, fits, w.wide.data() + 128 * from, std::min<size_t>(groups - from, SECTION), out);
        }
        const float unit = x.h->unit[part] * step;
        std::memcpy(out.data() + 4 * part, &unit, 4);
    }
    return out;
}
} // namespace zd

using namespace zd;

extern "C" int64_t zd_lighten(int64_t dim, int64_t hidden, int sized, float step, float price, const void* in, int64_t bytes, void* out,
                              int64_t room) {
    const std::vector<uint8_t> a = lighten({int(dim), int(hidden), sized != 0}, static_cast<const uint8_t*>(in), size_t(bytes), step, price);
    if (a.empty() || int64_t(a.size()) > room) return -1;
    std::memcpy(out, a.data(), a.size());
    return int64_t(a.size());
}
