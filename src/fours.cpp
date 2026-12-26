// The weights of fours.hpp.
#include "fours.hpp"
#include "port.hpp"
#include "unroll.hpp"
#include <algorithm>
#include <cstring>

namespace zd {
namespace {
constexpr int8_t NUMBER[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

uint8x16_t table() { return vreinterpretq_u8_s8(vld1q_s8(NUMBER)); }

const uint8_t* place(const Tree& t, int panel) { return t.base + size_t(t.grid[panel]) * 16; }

// The 8 x 16 numbers of a block.
inline __attribute__((always_inline)) void numbers(const uint8_t* p, uint8x16_t table, int8x16_t* w) {
    const uint8x16_t low = vdupq_n_u8(15);
    UNROLL
    for (int i = 0; i < 4; i++) {
        const uint8x16_t v = vld1q_u8(p + 16 * i);
        w[2 * i] = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(v, low)));
        w[2 * i + 1] = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8(v, 4)));
    }
}

int exponent(const uint8_t* p, int column) {
    const int i = 4 * (column / 8) + column % 4;
    return column % 8 < 4 ? p[i] & 15 : p[i] >> 4;
}

#if defined(__aarch64__)
// The exponents of a section, for the same 8 x 4 columns.
inline __attribute__((always_inline)) void exponents(const uint8_t* p, int32x4_t* s) {
    const uint8x16_t v = vld1q_u8(p), half[2] = {vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8(v, 4)};
    UNROLL
    for (int i = 0; i < 2; i++) {
        const uint16x8_t a = vmovl_u8(vget_low_u8(half[i])), b = vmovl_u8(vget_high_u8(half[i]));
        s[i] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a)));
        s[2 + i] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(a)));
        s[4 + i] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b)));
        s[6 + i] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(b)));
    }
}

bool any(const int8_t* x) { // of the 32 inputs of a section
    return vmaxvq_u8(vorrq_u8(vreinterpretq_u8_s8(vld1q_s8(x)), vreinterpretq_u8_s8(vld1q_s8(x + 16)))) != 0;
}

inline int8x16_t four(const int8_t* x) {
    int32_t v;
    std::memcpy(&v, x, 4);
    return vreinterpretq_s8_s32(vdupq_n_s32(v));
}
#endif
} // namespace

#if defined(__aarch64__)
void fours_dot(const Tree& t, int panel, int rows, const Row* x, int32_t* acc) {
    const uint8x16_t number = table();
    const uint8_t* p = place(t, panel);
    int32x4_t all[FEW][8] = {};
    for (int from = 0; from < t.k; from += Fours::INPUTS, p += Fours::BYTES) {
        int32x4_t s[8];
        exponents(p, s);
        const uint8_t* q = p + Fours::FRONT;
        if (rows == 1) {
            const int8_t *a = x->x + from, *b = x->rest + from;
            const bool more = __builtin_expect(any(b), 0);
            int32x4_t v[8] = {};
            UNROLL
            for (int g = 0; g < Fours::BLOCKS; g++) {
                int8x16_t w[8];
                numbers(q + 64 * g, number, w);
                const int8x16_t c = four(a + 4 * g);
                UNROLL
                for (int j = 0; j < 8; j++) v[j] = vdotq_s32(v[j], w[j], c);
                if (more) {
                    const int8x16_t d = four(b + 4 * g);
                    UNROLL
                    for (int j = 0; j < 8; j++) v[j] = vdotq_s32(v[j], w[j], d);
                }
            }
            UNROLL
            for (int j = 0; j < 8; j++) all[0][j] = vaddq_s32(all[0][j], vshlq_s32(v[j], s[j]));
            continue;
        }
        int8x16_t w[Fours::BLOCKS][8];
        for (int g = 0; g < Fours::BLOCKS; g++) numbers(q + 64 * g, number, w[g]);
        for (int r = 0; r < rows; r++) {
            const int8_t *a = x[r].x + from, *b = x[r].rest + from;
            const bool more = __builtin_expect(any(b), 0);
            int32x4_t v[8] = {};
            for (int g = 0; g < Fours::BLOCKS; g++) {
                const int8x16_t c = four(a + 4 * g);
                UNROLL
                for (int j = 0; j < 8; j++) v[j] = vdotq_s32(v[j], w[g][j], c);
                if (more) {
                    const int8x16_t d = four(b + 4 * g);
                    UNROLL
                    for (int j = 0; j < 8; j++) v[j] = vdotq_s32(v[j], w[g][j], d);
                }
            }
            UNROLL
            for (int j = 0; j < 8; j++) all[r][j] = vaddq_s32(all[r][j], vshlq_s32(v[j], s[j]));
        }
    }
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < 8; j++) vst1q_s32(acc + R * r + 4 * j, all[r][j]);
}
#endif

int fours_unfold(const Tree& t, int panel, int8_t* first, int32_t* sum, uint16_t* list, int8_t* second) {
    const uint8x16_t number = table();
    const int8x16_t one = vdupq_n_s8(1);
    const uint8_t* p = place(t, panel);
    int32x4_t s[2][8] = {};
    int count = 0;
    for (int from = 0; from < t.k; from += Fours::INPUTS, p += Fours::BYTES) {
        const uint8x16_t e = vld1q_u8(p), half[2] = {vandq_u8(e, vdupq_n_u8(15)), vshrq_n_u8(e, 4)};
        // 12 times 2^3 fits into one digit.
        const bool wide = vmaxvq_u32(vreinterpretq_u32_u8(vandq_u8(vorrq_u8(half[0], half[1]), vdupq_n_u8(12)))) != 0;
        uint8_t each[2][16];
        for (int i = 0; i < 2; i++) vst1q_u8(each[i], half[i]);
        int8x16_t up[8];
        for (int j = 0; j < 8; j++) { // of four columns, once for every input
            uint8_t v[16];
            for (int c = 0; c < 4; c++) std::memset(v + 4 * c, each[j & 1][4 * (j / 2) + c], 4);
            up[j] = vreinterpretq_s8_u8(vld1q_u8(v));
        }
        for (int g = 0; g < Fours::BLOCKS; g++) {
            const int group = from / 4 + g;
            int8_t* to = first + size_t(group) * 128;
            int8x16_t w[8];
            numbers(p + Fours::FRONT + 64 * g, number, w);
            if (!wide) {
                UNROLL
                for (int j = 0; j < 8; j++) {
                    const int8x16_t v = vqshlq_s8(w[j], up[j]);
                    vst1q_s8(to + 16 * j, v);
                    s[0][j] = vdotq_s32(s[0][j], v, one);
                }
                continue;
            }
            int8_t* high = second + size_t(count) * 128;
            list[count++] = uint16_t(group);
            for (int j = 0; j < 8; j++) {
                int8_t v0[16], lo[16], hi[16];
                vst1q_s8(v0, w[j]);
                for (int i = 0; i < 16; i++) {
                    const int v = v0[i] * (1 << each[j & 1][4 * (j / 2) + i / 4]);
                    lo[i] = int8_t(v & 127);
                    hi[i] = int8_t(v >> 7);
                }
                const int8x16_t a = vld1q_s8(lo), b = vld1q_s8(hi);
                vst1q_s8(to + 16 * j, a);
                vst1q_s8(high + 16 * j, b);
                s[0][j] = vdotq_s32(s[0][j], a, one);
                s[1][j] = vdotq_s32(s[1][j], b, one);
            }
        }
    }
    for (int j = 0; j < 8; j++) vst1q_s32(sum + 4 * j, vaddq_s32(s[0][j], vshlq_n_s32(s[1][j], 7)));
    return count;
}

void fours_rows(const Tree& t, int panel, int column, int count, int16_t* out) {
    const uint8_t* p = place(t, panel);
    for (int from = 0; from < t.k; from += Fours::INPUTS, p += Fours::BYTES)
        for (int c = column; c < column + count; c++) {
            const int e = exponent(p, c);
            int16_t* to = out + size_t(c - column) * size_t(t.k) + from;
            for (int i = 0; i < Fours::INPUTS; i++) {
                const uint8_t v = p[Fours::FRONT + 64 * (i / 4) + 16 * (c / 8) + 4 * (c % 4) + i % 4];
                to[i] = int16_t(NUMBER[c % 8 < 4 ? v & 15 : v >> 4] * (1 << e));
            }
        }
}

bool fours_check(const Tree& t, int panel, int64_t from, int64_t to) {
    const int64_t at = int64_t(t.grid[panel]) * 16, sections = t.k / Fours::INPUTS;
    if (t.k % Fours::INPUTS || at < from || at > to || sections * Fours::BYTES > to - at) return false;
    int all[R] = {};
    for (int64_t i = 0; i < sections; i++)
        for (int c = 0; c < R; c++) {
            const int e = exponent(t.base + at + i * Fours::BYTES, c);
            if (e > Fours::SHIFT || (all[c] += 1 << e) > Fours::WHOLE) return false;
        }
    return true;
}
} // namespace zd
