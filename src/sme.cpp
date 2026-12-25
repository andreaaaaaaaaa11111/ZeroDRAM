// Kernels for the matrix unit (SME2). They are compiled alone, so that no other code gets instructions of this mode.
#include "kernels.hpp"
#include <algorithm>
#if defined(__ARM_FEATURE_SME2) && defined(__APPLE__)
#include <arm_sme.h>
#include <sys/sysctl.h>

namespace zd {
namespace {
// Loads and stores of four vectors: with single ones the unit waits most of the time if a product is short.

__arm_locally_streaming __arm_new("za") void pack(const uint8_t* x, int rows, size_t k, uint8_t* xp) {
    const svcount_t all = svptrue_c32();
    for (size_t c = 0; c < k; c += 64) {
        const svbool_t p = svwhilelt_b8_u64(c, k);
        const size_t groups = std::min<size_t>(16, (k - c + 3) / 4);
        if (rows < R) svzero_za();
        for (int i = 0; i < std::min(rows, 16); i++) svld1_hor_za32(0, i, p, x + i * k + c);
        for (int i = 16; i < rows; i++) svld1_hor_za32(1, i - 16, p, x + i * k + c);
        for (size_t g = 0; g < groups; g += 4) {
            const svuint32x4_t a = svread_ver_za32_u32_vg4(0, g), b = svread_ver_za32_u32_vg4(1, g);
            uint32_t* o = reinterpret_cast<uint32_t*>(xp + (c / 4 + g) * 128);
            svst1(all, o, svcreate4(svget4(a, 0), svget4(b, 0), svget4(a, 1), svget4(b, 1)));
            if (g + 2 < groups) svst1(all, o + 64, svcreate4(svget4(a, 2), svget4(b, 2), svget4(a, 3), svget4(b, 3)));
        }
    }
}

template <bool Signed> inline void add(svuint8_t x, svint8_t v, svint8_t w) __arm_streaming __arm_inout("za") {
    const svbool_t p = svptrue_b8();
    if constexpr (Signed) {
        svmopa_za32_m(0, p, p, svreinterpret_s8(x), v);
        svmopa_za32_m(1, p, p, svreinterpret_s8(x), w);
    } else {
        svusmopa_za32_m(0, p, p, x, v);
        svusmopa_za32_m(1, p, p, x, w);
    }
}

template <bool Signed> inline void below(svuint8_t x, svint8_t v, svint8_t w) __arm_streaming __arm_inout("za") {
    const svbool_t p = svptrue_b8();
    if constexpr (Signed) {
        svmopa_za32_m(2, p, p, svreinterpret_s8(x), v);
        svmopa_za32_m(3, p, p, svreinterpret_s8(x), w);
    } else {
        svusmopa_za32_m(2, p, p, x, v);
        svusmopa_za32_m(3, p, p, x, w);
    }
}

// One panel into the four ZA tiles: rows 0-15 in 0 and 1, rows 16-31 in 2 and 3.
template <bool Signed>
inline void multiply(const uint8_t* xp, int rows, size_t groups, const int8_t* w) __arm_streaming __arm_inout("za") {
    const svcount_t c = svptrue_c8();
    const bool both = rows > 16;
    svzero_za();
    size_t g = 0;
    for (; g + 2 <= groups; g += 2) {
        const svuint8x4_t x = svld1_u8_x4(c, xp + g * 128);
        const svint8x4_t v = svld1_s8_x4(c, w + g * 128);
        add<Signed>(svget4(x, 0), svget4(v, 0), svget4(v, 1));
        if (both) below<Signed>(svget4(x, 1), svget4(v, 0), svget4(v, 1));
        add<Signed>(svget4(x, 2), svget4(v, 2), svget4(v, 3));
        if (both) below<Signed>(svget4(x, 3), svget4(v, 2), svget4(v, 3));
    }
    if (g < groups) {
        const svuint8x2_t x = svld1_u8_x2(c, xp + g * 128);
        const svint8x2_t v = svld1_s8_x2(c, w + g * 128);
        add<Signed>(svget2(x, 0), svget2(v, 0), svget2(v, 1));
        if (both) below<Signed>(svget2(x, 1), svget2(v, 0), svget2(v, 1));
    }
}

template <bool Signed>
__arm_locally_streaming __arm_new("za") void tiles(const uint8_t* xp, int rows, size_t k, const int8_t* w,
                                                   size_t panels, int32_t* acc) {
    const svcount_t q = svptrue_c32();
    const size_t groups = (k + 3) / 4;
    for (size_t n = 0; n < panels; n++, w += groups * 128)
        for (int r = 0; r < rows; r += R, acc += R * R) {
            const int c = std::min(R, rows - r);
            multiply<Signed>(xp + size_t(r) * 4 * groups, c, groups, w);
            // Rows beyond the last one stay inside the 32 rows.
            for (int h = 0; h < c; h += 16)
                for (int i = 0; i < std::min(16, c - h); i += 4) {
                    const svint32x4_t a = h ? svread_hor_za32_s32_vg4(2, i) : svread_hor_za32_s32_vg4(0, i),
                                      b = h ? svread_hor_za32_s32_vg4(3, i) : svread_hor_za32_s32_vg4(1, i);
                    int32_t* o = acc + (h + i) * R;
                    svst1(q, o, svcreate4(svget4(a, 0), svget4(b, 0), svget4(a, 1), svget4(b, 1)));
                    svst1(q, o + 2 * R, svcreate4(svget4(a, 2), svget4(b, 2), svget4(a, 3), svget4(b, 3)));
                }
        }
}

// Two digits of a number. Without __arm_preserves every use would save and restore the unit, in calls that cost more than all
// products.
inline svint32_t both(svbool_t p, svint32_t hi, svint32_t lo) __arm_streaming __arm_preserves("za") {
    return svmla_x(p, lo, hi, 128);
}

__arm_locally_streaming __arm_new("za") void pairs(const uint8_t* xp, int rows, size_t k, const int8_t* w,
                                                   size_t panels, int32_t* acc) {
    const svcount_t q = svptrue_c32();
    const svbool_t p = svptrue_b32();
    const size_t groups = (k + 3) / 4;
    for (size_t n = 0; n < panels; n++, w += groups * 128, acc += R / 2 * R) {
        multiply<true>(xp, rows, groups, w);
        for (int h = 0; h < rows; h += 16)
            for (int i = 0; i < std::min(16, rows - h); i += 4) {
                const svint32x4_t a = h ? svread_hor_za32_s32_vg4(2, i) : svread_hor_za32_s32_vg4(0, i),
                                  b = h ? svread_hor_za32_s32_vg4(3, i) : svread_hor_za32_s32_vg4(1, i);
                svst1(q, acc + (h + i) / 2 * R,
                      svcreate4(both(p, svget4(a, 0), svget4(a, 1)), both(p, svget4(b, 0), svget4(b, 1)),
                                both(p, svget4(a, 2), svget4(a, 3)), both(p, svget4(b, 2), svget4(b, 3))));
            }
    }
}

__arm_locally_streaming __arm_new("za") void qk(const float* qp, int rows, const float* keys, size_t panels, float* s,
                                                size_t stride) {
    const svbool_t p = svptrue_b32();
    const svcount_t c = svptrue_c32();
    for (size_t n = 0; n < panels; n += 2, keys += 2 * HD * 16) {
        svzero_za();
        const float *k0 = keys, *k1 = keys + HD * 16;
        // Two dimensions per iteration: every load moves two vectors.
        for (int d = 0; d < HD; d += 2) {
            const svfloat32x4_t q = svld1_x4(c, qp + d * R);
            const svfloat32x2_t a = svld1_x2(c, k0 + d * 16), b = svld1_x2(c, k1 + d * 16);
            svmopa_za32_m(0, p, p, svget4(q, 0), svget2(a, 0));
            svmopa_za32_m(1, p, p, svget4(q, 0), svget2(b, 0));
            svmopa_za32_m(2, p, p, svget4(q, 1), svget2(a, 0));
            svmopa_za32_m(3, p, p, svget4(q, 1), svget2(b, 0));
            svmopa_za32_m(0, p, p, svget4(q, 2), svget2(a, 1));
            svmopa_za32_m(1, p, p, svget4(q, 2), svget2(b, 1));
            svmopa_za32_m(2, p, p, svget4(q, 3), svget2(a, 1));
            svmopa_za32_m(3, p, p, svget4(q, 3), svget2(b, 1));
        }
        float* o = s + n * 16;
        for (int h = 0; h < 2; h++)
            for (int i = 0; i < 16 && 16 * h + i < rows; i += 4) {
                const svfloat32x4_t u = h ? svread_hor_za32_f32_vg4(2, i) : svread_hor_za32_f32_vg4(0, i),
                                    v = h ? svread_hor_za32_f32_vg4(3, i) : svread_hor_za32_f32_vg4(1, i);
                float* w = o + (16 * h + i) * stride; // rows beyond the last one stay inside the 32-row score buffer
                svst1(c, w, svcreate2(svget4(u, 0), svget4(v, 0)));
                svst1(c, w + stride, svcreate2(svget4(u, 1), svget4(v, 1)));
                svst1(c, w + 2 * stride, svcreate2(svget4(u, 2), svget4(v, 2)));
                svst1(c, w + 3 * stride, svcreate2(svget4(u, 3), svget4(v, 3)));
            }
    }
}

__arm_locally_streaming __arm_new("za") void pv(const float* pr, size_t stride, int rows, const float* v, size_t n,
                                                float* y, float* tmp, int sum) {
    const svbool_t p = svptrue_b32();
    const svcount_t c = svptrue_c32();
    for (size_t t = 0; t < n; t += 16) {
        const svbool_t in = svwhilelt_b32_u64(t, n);
        if (rows < 16) svzero_za();
        for (int i = 0; i < rows; i++) svld1_hor_za32(0, i, in, pr + i * stride + t);
        for (int g = 0; g < 16; g += 4) svst1(c, tmp + (t + g) * 16, svread_ver_za32_f32_vg4(0, g));
    }
    svzero_za();
    if (sum == GO_ON)
        for (int i = 0; i < rows; i++) {
            svld1_hor_za32(0, i, p, y + i * HD);
            svld1_hor_za32(1, i, p, y + i * HD + 16);
            svld1_hor_za32(2, i, p, y + i * HD + 32);
            svld1_hor_za32(3, i, p, y + i * HD + 48);
        }
    size_t t = 0;
    for (; t + 4 <= n; t += 4) {
        const svfloat32x4_t a = svld1_x4(c, tmp + t * 16);
#define ROW(k)                                                 \
    {                                                          \
        const svfloat32x4_t o = svld1_x4(c, v + (t + k) * HD); \
        svmopa_za32_m(0, p, p, svget4(a, k), svget4(o, 0));    \
        svmopa_za32_m(1, p, p, svget4(a, k), svget4(o, 1));    \
        svmopa_za32_m(2, p, p, svget4(a, k), svget4(o, 2));    \
        svmopa_za32_m(3, p, p, svget4(a, k), svget4(o, 3));    \
    }
        ROW(0) ROW(1) ROW(2) ROW(3)
    }
    for (; t < n; t++) {
        const svfloat32_t a = svld1(p, tmp + t * 16);
        const svfloat32x4_t o = svld1_x4(c, v + t * HD);
        svmopa_za32_m(0, p, p, a, svget4(o, 0));
        svmopa_za32_m(1, p, p, a, svget4(o, 1));
        svmopa_za32_m(2, p, p, a, svget4(o, 2));
        svmopa_za32_m(3, p, p, a, svget4(o, 3));
    }
    for (int i = 0; i < rows; i += 4) {
        const svfloat32x4_t a = svread_hor_za32_f32_vg4(0, i), b = svread_hor_za32_f32_vg4(1, i),
                            d = svread_hor_za32_f32_vg4(2, i), f = svread_hor_za32_f32_vg4(3, i);
#define OUT(k)                                                                                  \
    if (i + k < rows) {                                                                         \
        float* o = y + (i + k) * HD;                                                            \
        svfloat32_t r0 = svget4(a, k), r1 = svget4(b, k), r2 = svget4(d, k), r3 = svget4(f, k); \
        if (sum == ADD) {                                                                       \
            r0 = svadd_x(p, r0, svld1(p, o));                                                   \
            r1 = svadd_x(p, r1, svld1(p, o + 16));                                              \
            r2 = svadd_x(p, r2, svld1(p, o + 32));                                              \
            r3 = svadd_x(p, r3, svld1(p, o + 48));                                              \
        }                                                                                       \
        svst1(c, o, svcreate4(r0, r1, r2, r3));                                                 \
    }
        OUT(0) OUT(1) OUT(2) OUT(3)
    }
}

// 16 rows and 64 columns: v has the first 32, w the others.
inline void sixteen(const uint8_t* x, size_t groups, const int8_t* v, const int8_t* w) __arm_streaming __arm_inout("za") {
    const svcount_t c = svptrue_c8();
    const svbool_t p = svptrue_b8();
    svzero_za();
    const auto one = [&](svuint8_t row, svint8_t v0, svint8_t v1, svint8_t w0, svint8_t w1)
                         __arm_streaming __arm_inout("za") {
        const svint8_t r = svreinterpret_s8(row);
        svmopa_za32_m(0, p, p, r, v0);
        svmopa_za32_m(1, p, p, r, v1);
        svmopa_za32_m(2, p, p, r, w0);
        svmopa_za32_m(3, p, p, r, w1);
    };
    for (size_t g = 0; g < groups; g += 4) {
        const svuint8x4_t r = svld1_u8_x4(c, x + g * 64);
        const svint8x4_t a = svld1_s8_x4(c, v + g * 128), b = svld1_s8_x4(c, w + g * 128);
        one(svget4(r, 0), svget4(a, 0), svget4(a, 1), svget4(b, 0), svget4(b, 1));
        one(svget4(r, 1), svget4(a, 2), svget4(a, 3), svget4(b, 2), svget4(b, 3));
        const svint8x4_t d = svld1_s8_x4(c, v + g * 128 + 256), e = svld1_s8_x4(c, w + g * 128 + 256);
        one(svget4(r, 2), svget4(d, 0), svget4(d, 1), svget4(e, 0), svget4(e, 1));
        one(svget4(r, 3), svget4(d, 2), svget4(d, 3), svget4(e, 2), svget4(e, 3));
    }
}

__arm_locally_streaming __arm_new("za") void keys(const uint8_t* x, size_t groups, const int8_t* w, size_t panels,
                                                  int32_t* acc, size_t stride) {
    const svcount_t q = svptrue_c32();
    const svbool_t p = svptrue_b32();
    for (size_t n = 0; n < panels; n += 2, w += groups * 256, acc += 64) {
        sixteen(x, groups, w, w + groups * 128);
        for (int i = 0; i < 16; i += 4) {
            const svint32x4_t a = svread_hor_za32_s32_vg4(0, i), b = svread_hor_za32_s32_vg4(1, i),
                              c = svread_hor_za32_s32_vg4(2, i), d = svread_hor_za32_s32_vg4(3, i);
            for (int k = 0; k < 2; k++) {
                const svint32x4_t o =
                    k ? svcreate4(both(p, svget4(a, 2), svget4(a, 3)), both(p, svget4(b, 2), svget4(b, 3)),
                                  both(p, svget4(c, 2), svget4(c, 3)), both(p, svget4(d, 2), svget4(d, 3)))
                      : svcreate4(both(p, svget4(a, 0), svget4(a, 1)), both(p, svget4(b, 0), svget4(b, 1)),
                                  both(p, svget4(c, 0), svget4(c, 1)), both(p, svget4(d, 0), svget4(d, 1)));
                svst1(q, acc + size_t(i / 2 + k) * stride, o);
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") void values(const uint8_t* x, size_t groups, const int8_t* w, size_t half,
                                                    int halves, int32_t* acc) {
    const svcount_t q = svptrue_c32();
    const svbool_t p = svptrue_b32();
    for (int n = 0; n < halves; n += 2) {
        sixteen(x, groups, w + size_t(n) * half, w + size_t(n + 1) * half);
        for (int i = 0; i < 16; i += 4) {
            const svint32x4_t a = svread_hor_za32_s32_vg4(0, i), b = svread_hor_za32_s32_vg4(1, i),
                              c = svread_hor_za32_s32_vg4(2, i), d = svread_hor_za32_s32_vg4(3, i);
#define SUM(k)                                                                                                         \
    {                                                                                                                  \
        int32_t* o = acc + size_t(i + k) * 32 * size_t(halves) + 32 * n;                                               \
        const svint32x4_t old = svld1_x4(q, o);                                                                        \
        svst1(q, o, svcreate4(svadd_x(p, svget4(old, 0), svget4(a, k)), svadd_x(p, svget4(old, 1), svget4(b, k)),      \
                              svadd_x(p, svget4(old, 2), svget4(c, k)), svadd_x(p, svget4(old, 3), svget4(d, k))));    \
    }
            SUM(0) SUM(1) SUM(2) SUM(3)
#undef SUM
        }
    }
}

// The states of a recurrence. 16 x 16 numbers get a product at once, four times before the first ones are needed again.
__arm_locally_streaming __arm_new("za") void state(const float* s, const float* x, int columns, float* o) {
    const svcount_t c = svptrue_c32();
    const svbool_t p = svptrue_b32();
    for (int r = 0; r < columns; r += 32)
        for (int d = 0; d < 128; d += 32) {
            svzero_za();
            for (int i = 0; i < 128; i++) {
                const svfloat32x2_t a = svld1_f32_x2(c, s + i * 128 + d), b = svld1_f32_x2(c, x + i * 64 + r);
                svmopa_za32_m(0, p, p, svget2(b, 0), svget2(a, 0));
                svmopa_za32_m(1, p, p, svget2(b, 0), svget2(a, 1));
                svmopa_za32_m(2, p, p, svget2(b, 1), svget2(a, 0));
                svmopa_za32_m(3, p, p, svget2(b, 1), svget2(a, 1));
            }
            for (int h = 0; h < std::min(32, columns - r); h += 4) {
                const svfloat32x4_t a = h < 16 ? svread_hor_za32_f32_vg4(0, h) : svread_hor_za32_f32_vg4(2, h - 16),
                                    b = h < 16 ? svread_hor_za32_f32_vg4(1, h) : svread_hor_za32_f32_vg4(3, h - 16);
                float* to = o + (r + h) * 128 + d;
                svst1(c, to, svcreate2(svget4(a, 0), svget4(b, 0)));
                svst1(c, to + 128, svcreate2(svget4(a, 1), svget4(b, 1)));
                svst1(c, to + 256, svcreate2(svget4(a, 2), svget4(b, 2)));
                svst1(c, to + 384, svcreate2(svget4(a, 3), svget4(b, 3)));
            }
        }
}

__arm_locally_streaming __arm_new("za") void renew(float* v, const float* key, const float* x) {
    const svcount_t c = svptrue_c32();
    const svbool_t p = svptrue_b32();
    for (int i = 0; i < 128; i += 16)
        for (int d = 0; d < 128; d += 64) {
            for (int r = 0; r < 16; r++) {
                const float* from = v + (i + r) * 128 + d;
                svld1_hor_za32(0, r, p, from);
                svld1_hor_za32(1, r, p, from + 16);
                svld1_hor_za32(2, r, p, from + 32);
                svld1_hor_za32(3, r, p, from + 48);
            }
            for (int t = 0; t < 32; t++) {
                const svfloat32x4_t a = svld1_f32_x4(c, x + t * 128 + d);
                const svfloat32_t k = svld1_f32(p, key + t * 128 + i);
                svmopa_za32_m(0, p, p, k, svget4(a, 0));
                svmopa_za32_m(1, p, p, k, svget4(a, 1));
                svmopa_za32_m(2, p, p, k, svget4(a, 2));
                svmopa_za32_m(3, p, p, k, svget4(a, 3));
            }
            for (int r = 0; r < 16; r++) {
                float* to = v + (i + r) * 128 + d;
                svst1_hor_za32(0, r, p, to);
                svst1_hor_za32(1, r, p, to + 16);
                svst1_hor_za32(2, r, p, to + 32);
                svst1_hor_za32(3, r, p, to + 48);
            }
        }
}

__arm_locally_streaming uint64_t width() { return svcntb(); }

const Isa isa{"sme2", 0, pack, tiles<false>, tiles<true>, pairs, qk, pv, keys, values, state, renew};
} // namespace

const Isa* sme_isa() {
    static const Isa* v = []() -> const Isa* {
        int on = 0;
        size_t n = sizeof on;
        if (sysctlbyname("hw.optional.arm.FEAT_SME2", &on, &n, nullptr, 0) || !on) return nullptr;
        return width() == 64 ? &isa : nullptr;
    }();
    return v;
}
} // namespace zd
#else
namespace zd {
const Isa* sme_isa() { return nullptr; }
} // namespace zd
#endif
