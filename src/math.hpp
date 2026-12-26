// FP32 operators. Constants and evaluation order follow the arm64 kernels of ONNX Runtime 1.22 (see NOTICE), so the
// prompt domain reproduces that runtime bit for bit.
#pragma once
#include "kernels.hpp"
#include "unroll.hpp"
#include <algorithm>
#include "port.hpp"
#include <cmath>
#include <limits>

namespace zd {
using F = float32x4_t;

struct Range {
    float lo = 0, hi = 0;
};

struct Quant {
    float scale = 1;
    int zero = 0;
};

// DynamicQuantizeLinear, uint8. Zero belongs to the range.
inline Quant quant(Range r) {
    const float s = r.hi == r.lo ? 1.f : (r.hi - r.lo) / 255.f;
    return {s, int(std::nearbyintf(std::max(0.f, std::min(255.f, 0.f - r.lo / s))))};
}

// The numbers are inside the range of q. Exact files divide as the reference does, the others multiply.
template <bool Exact> void encode(const float* x, uint8_t* y, size_t n, Quant q) {
    const F s = vdupq_n_f32(Exact ? q.scale : 1.f / q.scale);
    const int16x8_t z = vdupq_n_s16(int16_t(q.zero));
    const auto four = [&](const float* p) {
        const F v = vld1q_f32(p);
        return vreinterpretq_s16_s32(vcvtnq_s32_f32(Exact ? vdivq_f32(v, s) : vmulq_f32(v, s)));
    };
    const auto codes = [&](const float* p) { return vaddq_s16(vuzp1q_s16(four(p), four(p + 4)), z); };
    for (size_t i = 0; i < n; i += 16) vst1q_u8(y + i, vqmovun_high_s16(vqmovun_s16(codes(x + i)), codes(x + i + 8)));
}

inline F sigmoid(F v) {
    v = vmaxq_f32(vminq_f32(v, vdupq_n_f32(18)), vdupq_n_f32(-18));
    const F s = vmulq_f32(v, v);
    F p = vfmaq_f32(vdupq_n_f32(1.15627324459942e-07f), vdupq_n_f32(4.37031012579801e-11f), s);
    p = vfmaq_f32(vdupq_n_f32(6.08574864600143e-05f), p, s);
    p = vfmaq_f32(vdupq_n_f32(8.51377133304701e-03f), p, s);
    p = vfmaq_f32(vdupq_n_f32(2.48287947061529e-01f), p, s);
    p = vmulq_f32(p, v);
    F q = vfmaq_f32(vdupq_n_f32(5.76102136993427e-09f), vdupq_n_f32(6.10247389755681e-13f), s);
    q = vfmaq_f32(vdupq_n_f32(6.29106785017040e-06f), q, s);
    q = vfmaq_f32(vdupq_n_f32(1.70198817374094e-03f), q, s);
    q = vfmaq_f32(vdupq_n_f32(1.16817656904453e-01f), q, s);
    q = vfmaq_f32(vdupq_n_f32(9.93151921023180e-01f), q, s);
    return vaddq_f32(vdivq_f32(p, q), vdupq_n_f32(0.5f)); // the reference has no final clamp
}

// Argument already shifted by the row maximum.
inline F expo(F v) {
    v = vmaxq_f32(v, vdupq_n_f32(-88.3762626647949f));
    const F r = vdupq_n_f32(12582912.f), b = vfmaq_f32(r, v, vdupq_n_f32(1.44269504088896341f)), m = vsubq_f32(b, r);
    v = vfmaq_f32(v, m, vdupq_n_f32(-6.93145752e-1f));
    v = vfmaq_f32(v, m, vdupq_n_f32(-1.42860677e-6f));
    const int32x4_t e = vaddq_s32(vshlq_n_s32(vreinterpretq_s32_f32(b), 23), vdupq_n_s32(0x3F800000));
    F p = vfmaq_f32(vdupq_n_f32(0x1.125edcp-7f), vdupq_n_f32(0x1.694000p-10f), v);
    p = vfmaq_f32(vdupq_n_f32(0x1.555b5ap-5f), p, v);
    p = vfmaq_f32(vdupq_n_f32(0x1.555450p-3f), p, v);
    p = vfmaq_f32(vdupq_n_f32(0x1.fffff6p-2f), p, v);
    p = vfmaq_f32(vdupq_n_f32(1), p, v);
    p = vfmaq_f32(vdupq_n_f32(1), p, v);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// Causal softmax of one row, in place: n active columns, total = width of the reference reduction. Masked scores have
// weight exactly zero, so they are never computed. Lanes are summed in the reference order; only latency is hidden.
inline void softmax(float* x, int n, int total, float alpha) {
    const F a = vdupq_n_f32(alpha), low = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    const int pad = (n + 3) & ~3, body = std::min(pad, total & ~3);
    for (int i = n; i < pad; i++) x[i] = -std::numeric_limits<float>::infinity();
    // max(alpha*x) = alpha*max(x) for positive alpha, because rounding is monotonic. The first pass only reads.
    F u[8];
    for (F& v : u) v = low;
    int i = 0;
    for (; i + 32 <= pad; i += 32)
        for (int j = 0; j < 8; j++) u[j] = vmaxq_f32(u[j], vld1q_f32(x + i + 4 * j));
    for (; i < pad; i += 4) u[0] = vmaxq_f32(u[0], vld1q_f32(x + i));
    for (int j = 4; j; j >>= 1)
        for (int k = 0; k < j; k++) u[k] = vmaxq_f32(u[k], u[k + j]);
    const F shift = vnegq_f32(vmulq_f32(vdupq_n_f32(vmaxvq_f32(u[0])), a));
    F s = vdupq_n_f32(0);
    for (i = 0; i + 16 <= body; i += 16) {
        F v[4];
        UNROLL
        for (int j = 0; j < 4; j++) v[j] = expo(vaddq_f32(vmulq_f32(vld1q_f32(x + i + 4 * j), a), shift));
        UNROLL
        for (int j = 0; j < 4; j++) {
            vst1q_f32(x + i + 4 * j, v[j]);
            s = vaddq_f32(s, v[j]);
        }
    }
    for (; i + 4 <= body; i += 4) {
        const F v = expo(vaddq_f32(vmulq_f32(vld1q_f32(x + i), a), shift));
        vst1q_f32(x + i, v);
        s = vaddq_f32(s, v);
    }
    float sum = vaddvq_f32(s);
    if (i < pad) {
        float t[4];
        vst1q_f32(t, expo(vaddq_f32(vmulq_f32(vld1q_f32(x + i), a), shift)));
        for (int j = 0; i + j < n; j++) {
            sum += t[j];
            x[i + j] = t[j];
        }
    }
    const F k = vdupq_n_f32(1.f / sum);
    for (i = 0; i + 32 <= pad; i += 32)
        for (int j = 0; j < 8; j++) vst1q_f32(x + i + 4 * j, vmulq_f32(vld1q_f32(x + i + 4 * j), k));
    for (; i < pad; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), k));
    for (i = n; i < pad; i++) x[i] = 0;
}

inline F load(const float16_t* p) { return vcvt_f32_f16(vld1_f16(p)); }

// Of four.
inline F merged(const F* v, bool most) {
    const auto two = [&](F x, F y) { return most ? vmaxq_f32(x, y) : vaddq_f32(x, y); };
    return two(two(v[0], v[1]), two(v[2], v[3]));
}

// y = x/rms(x)*w. Every row keeps the strictly sequential fused sum of the reference; rows are transposed so that
// independent chains fill the pipelines. range[r] is the range of row r.
inline void norm(const float* x, const float* w, float* y, int rows, int d, float eps, Range* range) {
    for (int r = 0; r < rows; r += 16) {
        const int c = std::min(16, rows - r), v = (c + 3) / 4;
        F s[4];
        for (F& u : s) u = vdupq_n_f32(0);
        for (int j = 0; j < d; j += 4)
            for (int g = 0; g < v; g++) {
                F a[4];
                for (int i = 0; i < 4; i++) a[i] = vld1q_f32(x + size_t(r + std::min(c - 1, 4 * g + i)) * d + j);
                const float32x4x2_t t0 = vtrnq_f32(a[0], a[1]), t1 = vtrnq_f32(a[2], a[3]);
                const F b0 = vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])),
                        b1 = vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1]));
                const F b2 = vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])),
                        b3 = vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1]));
                s[g] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(s[g], b0, b0), b1, b1), b2, b2), b3, b3);
            }
        float rms[16];
        for (int g = 0; g < v; g++)
            vst1q_f32(rms + 4 * g, vsqrtq_f32(vaddq_f32(vdivq_f32(s[g], vdupq_n_f32(float(d))), vdupq_n_f32(eps))));
        for (int i = 0; i < c; i++) {
            const F q = vdupq_n_f32(rms[i]);
            const float* a = x + size_t(r + i) * d;
            float* o = y + size_t(r + i) * d;
            F lo[2] = {vdupq_n_f32(0), vdupq_n_f32(0)}, hi[2] = {lo[0], lo[0]};
            for (int j = 0; j < d; j += 8)
                for (int k = 0; k < 2; k++) {
                    const F t = vmulq_f32(vdivq_f32(vld1q_f32(a + j + 4 * k), q), vld1q_f32(w + j + 4 * k));
                    vst1q_f32(o + j + 4 * k, t);
                    lo[k] = vminq_f32(lo[k], t);
                    hi[k] = vmaxq_f32(hi[k], t);
                }
            range[r + i] = {vminvq_f32(vminq_f32(lo[0], lo[1])), vmaxvq_f32(vmaxq_f32(hi[0], hi[1]))};
        }
    }
}

// Compact files: y = x/rms(x)*w - z.
inline void norm(const float* x, const float16_t* w, const float16_t* z, float* y, int rows, int d, float eps,
                 Range* range) {
    for (int r = 0; r < rows; r++, x += d, y += d) {
        F s[4], lo[4], hi[4];
        for (int k = 0; k < 4; k++) s[k] = lo[k] = hi[k] = vdupq_n_f32(0);
        for (int j = 0; j < d; j += 16)
            for (int k = 0; k < 4; k++) {
                const F a = vld1q_f32(x + j + 4 * k);
                s[k] = vfmaq_f32(s[k], a, a);
            }
        const F q = vdupq_n_f32(1.f / std::sqrt(vaddvq_f32(merged(s, false)) / float(d) + eps));
        for (int j = 0; j < d; j += 16)
            UNROLL
            for (int k = 0; k < 4; k++) {
                const int i = j + 4 * k;
                const F t = vsubq_f32(vmulq_f32(vmulq_f32(vld1q_f32(x + i), q), load(w + i)), load(z + i));
                vst1q_f32(y + i, t);
                lo[k] = vminq_f32(lo[k], t);
                hi[k] = vmaxq_f32(hi[k], t);
            }
        for (int k = 0; k < 4; k++) lo[k] = vnegq_f32(lo[k]);
        range[r] = {-vmaxvq_f32(merged(lo, true)), vmaxvq_f32(merged(hi, true))};
    }
}

// Zero always belongs to the range.
inline Range span(const float* p, int n) {
    F lo[4], hi[4];
    for (int j = 0; j < 4; j++) lo[j] = hi[j] = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++) {
            const F v = vld1q_f32(p + i + 4 * j);
            lo[j] = vminq_f32(lo[j], v);
            hi[j] = vmaxq_f32(hi[j], v);
        }
    return {vminvq_f32(vminq_f32(vminq_f32(lo[0], lo[1]), vminq_f32(lo[2], lo[3]))),
            vmaxvq_f32(vmaxq_f32(vmaxq_f32(hi[0], hi[1]), vmaxq_f32(hi[2], hi[3])))};
}

// half: distance between the two coordinates of a pair. 32, or 16 where fast and slow frequencies have their own
// panels.
inline void rope(const float* in, float* o, const float* c, const float* s, int half, int n = HD) {
    for (int b = 0; b < n; b += 2 * half, c += half, s += half)
        for (int d = 0; d < half; d += 4) {
            const F u = vld1q_f32(in + b + d), v = vld1q_f32(in + b + half + d), k = vld1q_f32(c + d),
                    j = vld1q_f32(s + d);
            vst1q_f32(o + b + d, vaddq_f32(vmulq_f32(u, k), vmulq_f32(vnegq_f32(v), j)));
            vst1q_f32(o + b + half + d, vaddq_f32(vmulq_f32(v, k), vmulq_f32(u, j)));
        }
}

// Queries and keys of large models: y = x/rms(x)*w.
inline void unit(const float* x, const float16_t* w, float* y, int n, float eps) {
    F s[4];
    for (int k = 0; k < 4; k++) s[k] = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 16)
        for (int k = 0; k < 4; k++) {
            const F a = vld1q_f32(x + i + 4 * k);
            s[k] = vfmaq_f32(s[k], a, a);
        }
    const F q = vdupq_n_f32(1.f / std::sqrt(vaddvq_f32(merged(s, false)) / float(n) + eps));
    for (int i = 0; i < n; i += 4) vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), q), load(w + i)));
}

// Compressed cache: a row of keys or values becomes bytes that are multiples of 2^up, and one half precision scale for
// all slices of the head.
inline float16_t bytes(const float* x, const Stream* s, int slices, int8_t* y) {
    F m = vdupq_n_f32(0);
    for (int j = 0; j < slices; j++)
        for (int i = 0; i < HD; i += 4)
            m = vmaxq_f32(m, vmulq_n_f32(vabsq_f32(vld1q_f32(x + j * HD + i)), s[j].limit[i / 4]));
    const float peak = vmaxvq_f32(m);
    const float16_t h = vgetq_lane_f16(
        vcombine_f16(vcvt_f16_f32(vdupq_n_f32(peak > 1e-4f ? std::min(peak, 65504.f) : 1.f)), vdup_n_f16(0)), 0);
    const F u = vdupq_n_f32(1.f / float(h));
    for (int j = 0; j < slices; j++, x += HD, y += HD, s++) {
        auto f = [&](int i) {
            return vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vmulq_f32(vld1q_f32(x + i), u), s->fine[i / 4])));
        };
        for (int i = 0; i < HD; i += 16)
            vst1q_s8(y + i, vqshlq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(f(i), f(i + 4))),
                                                  vqmovn_s16(vcombine_s16(f(i + 8), f(i + 12)))),
                                      vreinterpretq_s8_s32(vld1q_s32(s->up + i / 4))));
    }
    return h;
}

// A query as 14-bit integers in two signed digits, 128*hi+lo.
inline float digits(const float* x, int8_t* hi, int8_t* lo, int n) {
    F m = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + i)));
    const float peak = vmaxvq_f32(m), s = peak > 1e-30f ? peak / 8127.f : 1.f;
    const F u = vdupq_n_f32(1.f / s);
    auto f = [&](int i) { return vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), u))); };
    for (int i = 0; i < n; i += 16) {
        const int16x8_t a = vcombine_s16(f(i), f(i + 4)), b = vcombine_s16(f(i + 8), f(i + 12)), p = vrshrq_n_s16(a, 7),
                        q = vrshrq_n_s16(b, 7);
        vst1q_s8(hi + i, vcombine_s8(vmovn_s16(p), vmovn_s16(q)));
        vst1q_s8(lo + i,
                 vcombine_s8(vmovn_s16(vsubq_s16(a, vshlq_n_s16(p, 7))), vmovn_s16(vsubq_s16(b, vshlq_n_s16(q, 7)))));
    }
    return s;
}

// y = x*s.
inline void rescale(const int32_t* x, const float* s, float* y, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(y + i, vmulq_f32(vcvtq_f32_s32(vld1q_s32(x + i)), vld1q_f32(s + i)));
}

// 2^v for v up to 0. The relative error is below 3e-6, and 0 gives exactly 1.
inline F power(F v) {
    v = vmaxq_f32(v, vdupq_n_f32(-100));
    const F r = vdupq_n_f32(12582912.f), b = vaddq_f32(v, r), x = vsubq_f32(v, vsubq_f32(b, r));
    F p = vfmaq_f32(vdupq_n_f32(0x1.c9fc46p-5f), vdupq_n_f32(0x1.3a02ccp-7f), x);
    p = vfmaq_f32(vdupq_n_f32(0x1.ec0378p-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(0x1.62e12cp-1f), p, x);
    p = vfmaq_f32(vdupq_n_f32(1), p, x);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vreinterpretq_s32_f32(b), 23)));
}

// y = f(i)*s for n positions. Returns the largest of the first m.
template <class Fn> inline float rescale(Fn&& f, const float* s, float* y, int n, int m) {
    F t[2] = {vdupq_n_f32(-std::numeric_limits<float>::infinity()), vdupq_n_f32(-std::numeric_limits<float>::infinity())};
    const auto four = [&](int i) { return vmulq_f32(vcvtq_f32_s32(f(i)), vld1q_f32(s + i)); };
    int i = 0;
    for (; i + 8 <= std::min(n, m); i += 8) {
        const F u = four(i), v = four(i + 4);
        vst1q_f32(y + i, u);
        vst1q_f32(y + i + 4, v);
        t[0] = vmaxq_f32(t[0], u);
        t[1] = vmaxq_f32(t[1], v);
    }
    float top = vmaxvq_f32(vmaxq_f32(t[0], t[1]));
    const int rest = i;
    for (; i < n; i += 4) vst1q_f32(y + i, four(i));
    for (i = rest; i < std::min(n, m); i++) top = std::max(top, y[i]);
    return top;
}

inline float rescale(const int32_t* x, const float* s, float* y, int n, int m) {
    return rescale([&](int i) { return vld1q_s32(x + i); }, s, y, n, m);
}

// The same for two digits.
inline float rescale(const int32_t* hi, const int32_t* lo, const float* s, float* y, int n, int m) {
    return rescale([&](int i) { return vmlaq_n_s32(vld1q_s32(lo + i), vld1q_s32(hi + i), 128); }, s, y, n, m);
}

// Up to 16 rows of n bytes, a multiple of 16, into [n/4][16][4].
inline void beside(const int8_t* x, int rows, int n, uint8_t* to) {
    static constexpr int8_t none[16] = {};
    for (int r = 0; r < 16; r += 4)
        for (int c = 0; c < n; c += 16) {
            const auto row = [&](int i) { return vreinterpretq_s32_s8(vld1q_s8(r + i < rows ? x + (r + i) * n + c : none)); };
            const int32x4_t a = row(0), b = row(1), d = row(2), e = row(3);
            const int64x2_t p = vreinterpretq_s64_s32(vzip1q_s32(a, b)), q = vreinterpretq_s64_s32(vzip2q_s32(a, b)),
                            u = vreinterpretq_s64_s32(vzip1q_s32(d, e)), v = vreinterpretq_s64_s32(vzip2q_s32(d, e));
            uint8_t* o = to + c * 16 + r * 4;
            vst1q_u8(o, vreinterpretq_u8_s64(vzip1q_s64(p, u)));
            vst1q_u8(o + 64, vreinterpretq_u8_s64(vzip2q_s64(p, u)));
            vst1q_u8(o + 128, vreinterpretq_u8_s64(vzip1q_s64(q, v)));
            vst1q_u8(o + 192, vreinterpretq_u8_s64(vzip2q_s64(q, v)));
        }
}

// Compact files: the softmax of the first n numbers of alpha*x times the scales v of the values, as 14-bit integers in
// two 7-bit digits. Several threads can share the first and the last step, 16 positions or a multiple for each.
// 1. e to the power of alpha*(x-top) in place of x, zeros up to the next multiple of 16. Returns the largest one times v.
inline float powers(float* x, const float* v, int n, float top, float alpha) {
    F t[4] = {};
    alpha *= 1.44269504f; // logarithm of e
    const F a = vdupq_n_f32(alpha), shift = vdupq_n_f32(-top * alpha);
    const auto exps = [&](int at) { return power(vfmaq_f32(shift, vld1q_f32(x + at), a)); };
    int i = 0;
    for (; i + 16 <= n; i += 16)
        UNROLL
        for (int j = 0; j < 4; j++) {
            const F p = exps(i + 4 * j);
            t[j] = vmaxq_f32(t[j], vmulq_f32(p, vld1q_f32(v + i + 4 * j)));
            vst1q_f32(x + i + 4 * j, p);
        }
    static const int32_t lane[4] = {0, 1, 2, 3};
    for (const int e = (n + 15) & ~15; i < e; i += 4) {
        const uint32x4_t in = vcltq_s32(vld1q_s32(lane), vdupq_n_s32(n - i));
        // Not only the power: the scale of a place without a token can be anything, also no number.
        const auto seen = [&](F y) { return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(y), in)); };
        const F p = seen(exps(i));
        t[0] = vmaxq_f32(t[0], seen(vmulq_f32(p, vld1q_f32(v + i))));
        vst1q_f32(x + i, p);
    }
    return vmaxvq_f32(merged(t, true));
}

// A vector of zeros with a score of its own in the softmax: what the powers are relative to then, and its power.
inline float over(float top, float sink, float alpha) { return std::max(top, sink / std::max(alpha, 1e-30f)); }
inline float nothing(float top, float sink, float alpha) {
    return vgetq_lane_f32(power(vdupq_n_f32((sink - top * alpha) * 1.44269504f)), 0);
}

// 2. Their sum. The order is part of the result.
inline float added(const float* x, int n) {
    F s[4] = {};
    int i = 0;
    for (; i + 16 <= n; i += 16)
        for (int j = 0; j < 4; j++) s[j] = vaddq_f32(s[j], vld1q_f32(x + i + 4 * j));
    for (; i < n; i += 4) s[0] = vaddq_f32(s[0], vld1q_f32(x + i));
    return vaddvq_f32(merged(s, false));
}

// 3. x*v*scale as two digits, zeros in n..m. m is a multiple of 16.
inline void whole(const float* x, const float* v, int n, int m, float scale, int8_t* hi, int8_t* lo) {
    const F k = vdupq_n_f32(scale);
    const auto codes = [&](int at) {
        const auto four = [&](int g) {
            return vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(x + g), vld1q_f32(v + g)), k)));
        };
        return vuzp1q_s16(four(at), four(at + 4));
    };
    int i = 0;
    for (; i < n; i += 16) {
        const int16x8_t c = codes(i), d = codes(i + 8);
        vst1q_s8(hi + i, vshrn_high_n_s16(vshrn_n_s16(c, 7), d, 7));
        vst1q_s8(lo + i, vandq_s8(vuzp1q_s8(vreinterpretq_s8_s16(c), vreinterpretq_s8_s16(d)), vdupq_n_s8(127)));
    }
    for (; i < m; i += 16) {
        vst1q_s8(hi + i, vdupq_n_s8(0));
        vst1q_s8(lo + i, vdupq_n_s8(0));
    }
}

// The first numbers do not count. Returns the largest of the others below n.
inline float hide(float* x, int hidden, int n) {
    constexpr float NONE = -std::numeric_limits<float>::infinity();
    std::fill_n(x, std::min(hidden, n), NONE);
    float top = NONE;
    for (int i = hidden; i < n; i++) top = std::max(top, x[i]);
    return top;
}

// All steps. m need not be a multiple of 16. x is used up, and it has room for a multiple of 16. The first `hidden` places do
// not count. Returns what one unit stands for.
inline float weigh(float* x, const float* v, int n, int m, float alpha, int8_t* hi, int8_t* lo, int hidden = 0,
                   const float16_t* sink = nullptr) {
    if (const int skip = hidden & ~15; skip) {
        std::memset(hi, 0, size_t(skip));
        std::memset(lo, 0, size_t(skip));
        x += skip, v += skip, hi += skip, lo += skip;
        n -= skip, m -= skip, hidden -= skip;
    }
    hide(x, hidden, hidden);
    F u[4];
    for (int j = 0; j < 4; j++) u[j] = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int i = 0;
    for (; i + 16 <= n; i += 16)
        for (int j = 0; j < 4; j++) u[j] = vmaxq_f32(u[j], vld1q_f32(x + i + 4 * j));
    float top = vmaxvq_f32(merged(u, true));
    for (; i < n; i++) top = std::max(top, x[i]);
    if (sink) top = over(top, float(*sink), alpha);
    const float peak = std::max(1e-30f, powers(x, v, n, top, alpha)), k = 16383.f / peak;
    std::fill_n(x, hidden, 0.f);
    const int full = m & ~15;
    whole(x, v, std::min(n, full), full, k, hi, lo);
    if (full < m) {
        int8_t end[2][16];
        whole(x + full, v + full, n - full, 16, k, end[0], end[1]);
        std::copy_n(end[0], m - full, hi + full);
        std::copy_n(end[1], m - full, lo + full);
    }
    return peak / 16383.f / (added(x, n) + (sink ? nothing(top, float(*sink), alpha) : 0));
}

inline void merge(const int32_t* hi, const int32_t* lo, float s, float* y, int n) {
    for (int i = 0; i < n; i += 4)
        vst1q_f32(
            y + i,
            vmulq_n_f32(vfmaq_n_f32(vcvtq_f32_s32(vld1q_s32(lo + i)), vcvtq_f32_s32(vld1q_s32(hi + i)), 128.f), s));
}
} // namespace zd
