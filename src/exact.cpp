// Cache of exact files: the integers behind keys and values, packed without loss. The format is described in
// kernels.hpp.
#include "kernels.hpp"
#include "lanes.hpp"
#include <algorithm>

namespace zd {
namespace {
// A block in lane order: 32 vectors of 4 integers. Values: vector i holds the 4 dimensions of position i. Keys: vector
// 8*d+q holds positions 4q .. 4q+3 of dimension d. f(i, vector) for all of them.
#define INLINE inline __attribute__((always_inline))

// Reads a block of 8+B bits. Nearly all blocks are of this kind.
template <int B, class Fn> INLINE void usual(const uint8_t* p, Fn&& f) {
    uint8x16_t top[8];
    unpack<B>(p + 128, top);
    const uint16x8_t z = vdupq_n_u16(uint16_t(1u << (B + 7)));
    const auto s = [](uint32x4_t v) { return vreinterpretq_s32_u32(v); };
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; j++) {
        const uint8x16_t a = vld1q_u8(p + 16 * j);
        const uint16x8_t x = vreinterpretq_u16_u8(vzip1q_u8(a, top[j])), y = vreinterpretq_u16_u8(vzip2q_u8(a, top[j]));
        f(4 * j, s(vsubl_u16(vget_low_u16(x), vget_low_u16(z))));
        f(4 * j + 1, s(vsubl_high_u16(x, z)));
        f(4 * j + 2, s(vsubl_u16(vget_low_u16(y), vget_low_u16(z))));
        f(4 * j + 3, s(vsubl_high_u16(y, z)));
    }
}

// Reads a block of 8*full+B bits, full = 2 or 3.
template <int B> void other(const uint8_t* p, int full, int32x4_t* o) {
    const uint8x16_t none = vdupq_n_u8(0);
    const int16x8_t z = vdupq_n_s16(int16_t(uint16_t(1) << (full == 3 ? B + 7 : B - 1)));
    uint8x16_t top[8];
    unpack<B>(p + 128 * full, top);
    for (int j = 0; j < 8; j++) {
        const uint8x16_t a = vld1q_u8(p + 16 * j), b = vld1q_u8(p + 128 + 16 * j),
                         c = full == 3 ? vld1q_u8(p + 256 + 16 * j) : top[j], d = full == 3 ? top[j] : none;
        const int16x8_t l = vreinterpretq_s16_u8(vzip1q_u8(a, b)), m = vreinterpretq_s16_u8(vzip2q_u8(a, b)),
                        h = vsubq_s16(vreinterpretq_s16_u8(vzip1q_u8(c, d)), z),
                        i = vsubq_s16(vreinterpretq_s16_u8(vzip2q_u8(c, d)), z);
        o[4 * j] = vreinterpretq_s32_s16(vzip1q_s16(l, h));
        o[4 * j + 1] = vreinterpretq_s32_s16(vzip2q_s16(l, h));
        o[4 * j + 2] = vreinterpretq_s32_s16(vzip1q_s16(m, i));
        o[4 * j + 3] = vreinterpretq_s32_s16(vzip2q_s16(m, i));
    }
}

template <class Fn> INLINE void block(const uint8_t* p, int bits, Fn&& f) {
    if (bits <= 16) {
        width(bits - 8, [&]<int B>() __attribute__((always_inline)) { usual<B>(p, f); });
        return;
    }
    int32x4_t x[32];
    const int full = (bits - 1) / 8;
    width(bits - 8 * full, [&]<int B>() { other<B>(p, full, x); });
    for (int i = 0; i < 32; i++) f(i, x[i]);
}

// Writes a block, the inverse of both.
void shut(const int32x4_t* x, int bits, uint8_t* p) {
    const int full = (bits - 1) / 8, rest = bits - 8 * full;
    const uint8x16_t add = vdupq_n_u8(uint8_t(1 << (rest - 1))), mask = vdupq_n_u8(uint8_t((1 << rest) - 1));
    uint8x16_t top[8];
    for (int j = 0; j < 8; j++) {
        const auto s = [&](int i) { return vreinterpretq_s16_s32(x[4 * j + i]); };
        const auto u = [](int16x8_t v) { return vreinterpretq_u8_s16(v); };
        const int16x8_t l = vuzp1q_s16(s(0), s(1)), m = vuzp1q_s16(s(2), s(3)), h = vuzp2q_s16(s(0), s(1)),
                        i = vuzp2q_s16(s(2), s(3));
        const uint8x16_t b[4] = {vuzp1q_u8(u(l), u(m)), vuzp2q_u8(u(l), u(m)), vuzp1q_u8(u(h), u(i)),
                                 vuzp2q_u8(u(h), u(i))};
        for (int k = 0; k < full; k++) vst1q_u8(p + 128 * k + 16 * j, b[k]);
        top[j] = vandq_u8(vaddq_u8(b[full], add), mask);
    }
    width(rest, [&]<int B>() { pack<B>(top, p + 128 * full); });
}

// Swaps rows and columns, 4 x 4.
inline void turned(const int32x4_t* a, int32x4_t* o) {
    const int32x4_t x = vzip1q_s32(a[0], a[2]), y = vzip2q_s32(a[0], a[2]), z = vzip1q_s32(a[1], a[3]),
                    w = vzip2q_s32(a[1], a[3]);
    o[0] = vzip1q_s32(x, z);
    o[1] = vzip2q_s32(x, z);
    o[2] = vzip1q_s32(y, w);
    o[3] = vzip2q_s32(y, w);
}
} // namespace

void exact_widths(const int32_t* rows, int count, size_t stride, uint8_t* width) {
    int32x4_t t[16] = {};
    for (int r = 0; r < count; r++, rows += stride)
        for (int g = 0; g < 16; g++) {
            const int32x4_t x = vld1q_s32(rows + 4 * g);
            t[g] = vorrq_s32(t[g], veorq_s32(x, vshrq_n_s32(x, 31)));
        }
    for (int g = 0; g < 16; g++) {
        const uint32_t m = vmaxvq_u32(vreinterpretq_u32_s32(t[g]));
        width[g] = uint8_t(std::max(int(width[g]), m ? 33 - __builtin_clz(m) : 1));
    }
}

void exact_write(uint8_t* part, const int32_t* rows, size_t stride, bool value) {
    uint8_t* p = part + 16;
    int32x4_t x[32];
    for (int g = 0; g < 16; p += 16 * part[g++]) {
        const auto row = [&](int r) { return vld1q_s32(rows + size_t(r) * stride + 4 * g); };
        if (value)
            for (int r = 0; r < R; r++) x[r] = row(r);
        else
            for (int q = 0; q < 8; q++) {
                const int32x4_t a[4] = {row(4 * q), row(4 * q + 1), row(4 * q + 2), row(4 * q + 3)};
                int32x4_t o[4];
                turned(a, o);
                for (int d = 0; d < 4; d++) x[8 * d + q] = o[d];
            }
        shut(x, part[g], p);
    }
}

void exact_read(const uint8_t* part, int32_t* rows, bool value) {
    const uint8_t* p = part + 16;
    for (int g = 0; g < 16; p += 16 * part[g++]) {
        if (value) {
            block(p, part[g], [&](int i, int32x4_t v) { vst1q_s32(rows + i * HD + 4 * g, v); });
            continue;
        }
        int32x4_t x[32];
        block(p, part[g], [&](int i, int32x4_t v) { x[i] = v; });
        for (int q = 0; q < 8; q++) {
            const int32x4_t a[4] = {x[q], x[8 + q], x[16 + q], x[24 + q]};
            int32x4_t o[4];
            turned(a, o);
            for (int i = 0; i < 4; i++) vst1q_s32(rows + (4 * q + i) * HD + 4 * g, o[i]);
        }
    }
}

void exact_values(const uint8_t* part, const float* scale, float* out) {
    const uint8_t* p = part + 16;
    for (int g = 0; g < 16; p += 16 * part[g++])
        block(p, part[g],
              [&](int i, int32x4_t v) { vst1q_f32(out + i * HD + 4 * g, vmulq_n_f32(vcvtq_f32_s32(v), scale[i])); });
}

// 16 dimensions at a time, so the sums of up to four queries stay in registers. They are added in the order of the
// positions.
void exact_sums(const uint8_t* part, const float* scale, int first, int last, const Want* want, int count) {
    const uint8_t* p = part + 16;
    for (int g = 0; g < 4 * first; g++) p += 16 * part[g];
    float32x4_t s[R];
    for (int i = 0; i < R; i++) s[i] = vdupq_n_f32(scale[i]);
    for (int d = 4 * first; d < 4 * last; d += 4) {
        alignas(64) float32x4_t v[4][R];
        for (int g = 0; g < 4; p += 16 * part[d + g++])
            block(p, part[d + g], [&](int i, int32x4_t x) { v[g][i] = vmulq_f32(vcvtq_f32_s32(x), s[i]); });
        const auto some = [&]<int Q>(const Want* w) {
            float32x4_t a[Q][4];
            for (int q = 0; q < Q; q++)
                for (int j = 0; j < 4; j++) a[q][j] = vld1q_f32(w[q].y + 4 * (d + j));
            for (size_t t = 0; t < w->n; t++) {
#pragma clang loop unroll(full)
                for (int q = 0; q < Q; q++) {
                    const float32x4_t x = vld1q_dup_f32(w[q].p + t);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++) a[q][j] = vfmaq_f32(a[q][j], x, v[j][t]);
                }
            }
            for (int q = 0; q < Q; q++)
                for (int j = 0; j < 4; j++) vst1q_f32(w[q].y + 4 * (d + j), a[q][j]);
        };
        for (int q = 0, k; q < count; q += k) {
            k = 1;
            while (k < 4 && q + k < count && want[q + k].n == want[q].n) k++;
            switch (k) {
            case 1: some.template operator()<1>(want + q); break;
            case 2: some.template operator()<2>(want + q); break;
            case 3: some.template operator()<3>(want + q); break;
            default: some.template operator()<4>(want + q);
            }
        }
    }
}

void exact_keys(const uint8_t* part, const float* scale, const float* turn, float* out) {
    const uint8_t* at[17] = {part + 16};
    for (int g = 0; g < 16; g++) at[g + 1] = at[g] + 16 * part[g];
    float32x4_t s[8];
    for (int q = 0; q < 8; q++) s[q] = vld1q_f32(scale + 4 * q);
    for (int g = 0; g < 8; g++) {
        float32x4_t a[32], b[32];
        block(at[g], part[g], [&](int i, int32x4_t v) { a[i] = vmulq_f32(vcvtq_f32_s32(v), s[i % 8]); });
        block(at[g + 8], part[g + 8], [&](int i, int32x4_t v) { b[i] = vmulq_f32(vcvtq_f32_s32(v), s[i % 8]); });
        // The pair of dimensions 4g+d and 32+4g+d, the operations of rope().
        for (int d = 0; d < 4; d++)
            for (int q = 0; q < 8; q++) {
                const size_t to = size_t(q / 4 * HD + 4 * g + d) * 16 + size_t(q % 4 * 4);
                const float32x4_t c = vld1q_f32(turn + to), t = vld1q_f32(turn + to + 512), u = a[8 * d + q],
                                  v = b[8 * d + q];
                vst1q_f32(out + to, vsubq_f32(vmulq_f32(u, c), vmulq_f32(v, t)));
                vst1q_f32(out + to + 512, vaddq_f32(vmulq_f32(v, c), vmulq_f32(u, t)));
            }
    }
}
} // namespace zd
