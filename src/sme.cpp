// Kernels for the matrix unit (SME2). They are compiled alone, so that no other code gets instructions of this mode.
#include "kernels.hpp"
#include <algorithm>
#if defined(__ARM_FEATURE_SME2) && defined(__APPLE__)
#include <arm_sme.h>
#include <sys/sysctl.h>

namespace zd {
namespace {
__arm_locally_streaming __arm_new("za") void pack(const uint8_t* x, int rows, size_t k, uint8_t* xp) {
    const svbool_t all = svptrue_b32();
    for (size_t c = 0; c < k; c += 64) {
        const svbool_t p = svwhilelt_b8_u64(c, k);
        const size_t groups = std::min<size_t>(16, (k - c + 3) / 4);
        for (int h = 0; h < 2; h++) {
            const int r = std::clamp(rows - 16 * h, 0, 16);
            if (r < 16) svzero_za();
            for (int i = 0; i < r; i++) svld1_hor_za32(0, i, p, x + (16 * h + i) * k + c);
            for (size_t g = 0; g < groups; g++) svst1_ver_za32(0, g, all, xp + (c / 4 + g) * 128 + 64 * h);
        }
    }
}

// One panel into the four ZA tiles: rows 0-15 in 0 and 1, rows 16-31 in 2 and 3.
template <bool Signed>
inline void multiply(const uint8_t* xp, int rows, size_t groups, const int8_t* w) __arm_streaming __arm_inout("za") {
    const svbool_t p = svptrue_b8();
    const svcount_t c = svptrue_c8();
    svzero_za();
#define TILE(i, x, v)                                       \
    {                                                       \
        if constexpr (Signed)                               \
            svmopa_za32_m(i, p, p, svreinterpret_s8(x), v); \
        else                                                \
            svusmopa_za32_m(i, p, p, x, v);                 \
    }
    if (rows > 16)
        for (size_t g = 0; g < groups; g++) {
            const svuint8x2_t x = svld1_u8_x2(c, xp + g * 128);
            const svint8x2_t v = svld1_s8_x2(c, w + g * 128);
            TILE(0, svget2(x, 0), svget2(v, 0))
            TILE(1, svget2(x, 0), svget2(v, 1)) TILE(2, svget2(x, 1), svget2(v, 0)) TILE(3, svget2(x, 1), svget2(v, 1))
        }
    else
        for (size_t g = 0; g < groups; g++) {
            const svuint8_t x = svld1(p, xp + g * 128);
            const svint8x2_t v = svld1_s8_x2(c, w + g * 128);
            TILE(0, x, svget2(v, 0)) TILE(1, x, svget2(v, 1))
        }
#undef TILE
}

template <bool Signed>
__arm_locally_streaming __arm_new("za") void tiles(const uint8_t* xp, int rows, size_t k, const int8_t* w,
                                                   size_t panels, int32_t* acc) {
    const svbool_t q = svptrue_b32();
    const size_t groups = (k + 3) / 4;
    for (size_t n = 0; n < panels; n++, w += groups * 128)
        for (int r = 0; r < rows; r += R, acc += R * R) {
            const int c = std::min(R, rows - r);
            multiply<Signed>(xp + size_t(r) * 4 * groups, c, groups, w);
            for (int i = 0; i < std::min(c, 16); i++) {
                svst1_hor_za32(0, i, q, acc + i * R);
                svst1_hor_za32(1, i, q, acc + i * R + 16);
            }
            for (int i = 16; i < c; i++) {
                svst1_hor_za32(2, i - 16, q, acc + i * R);
                svst1_hor_za32(3, i - 16, q, acc + i * R + 16);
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

__arm_locally_streaming uint64_t width() { return svcntb(); }

const Isa isa{"sme2", 0, pack, tiles<false>, tiles<true>, qk, pv};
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
