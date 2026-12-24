// What the forward passes of files of kinds 3 and 4 share. The state of a token has four branches, and the history of a
// conversation is not only a list of keys and values, see history.hpp.
#pragma once
#include "decoder.hpp"

namespace zd {
namespace {
constexpr float LOG2E = 1.44269504f;

// log(1 + exp(v))
inline F softplus(F v) {
    const F one = vdupq_n_f32(1), u = power(vmulq_f32(vnegq_f32(vabsq_f32(v)), vdupq_n_f32(LOG2E)));
    // log(1 + u) = 2 atanh(s)
    const F s = vdivq_f32(u, vaddq_f32(u, vdupq_n_f32(2))), t = vmulq_f32(s, s);
    F p = vfmaq_f32(vdupq_n_f32(1.f / 11), vdupq_n_f32(1.f / 13), t);
    for (const float c : {1.f / 9, 1.f / 7, 1.f / 5, 1.f / 3}) p = vfmaq_f32(vdupq_n_f32(c), p, t);
    p = vfmaq_f32(one, p, t);
    const F more = vmulq_f32(vaddq_f32(s, s), p);
    return vaddq_f32(vmaxq_f32(v, vdupq_n_f32(0)), more);
}

struct Branched : Decoder {
    static constexpr int BRANCHES = 4, PAIRS = 32; // PAIRS: numbers of a vector that turn with its position, by two

    float *h = nullptr, *after = nullptr; // [n][4][D], [n][4]: the branches, what each gets of the result of a block
    float* y = nullptr;                   // [n][D]: the input of a block, later its result
    int goal = 0;                         // of append(): the length of the text at the end of all passes

    using Decoder::Decoder;
    virtual ~Branched() = default;

    // Runs the rows in `line`, and the sessions get longer.
    virtual void go(const int32_t* cancel) = 0;

    float* state(int r) const { return h + size_t(r) * size_t(BRANCHES * D); }

    // f(row, scratch) for all rows.
    template <class Fn> void single(Fn&& f) {
        z.pool.run(n, [&](int r, int id) { f(r, z.arena[size_t(id)]); });
    }

    // The branches of all rows, from the tokens.
    void begin() {
        single([&](int r, Arena&) {
            float* o = state(r);
            try {
                token(line[size_t(r)].token, o);
            } catch (...) {
                broken = true;
                return;
            }
            for (int k = 1; k < BRANCHES; k++) std::memcpy(o + k * D, o, size_t(D) * 4);
        });
        need(!broken, "the weight file is damaged or cannot be read");
    }

    // Adds the results of a block to the branches.
    void join() {
        single([&](int r, Arena&) {
            const float *v = y + size_t(r) * size_t(D), *w = after + BRANCHES * r;
            float* o = state(r);
            for (int k = 0; k < BRANCHES; k++, o += D)
                for (int d = 0; d < D; d += 4) vst1q_f32(o + d, vfmaq_n_f32(vld1q_f32(o + d), vld1q_f32(v + d), w[k]));
        });
    }

    // Cosines and sines of a position, and the sines with the other sign. c, s: the tables of the file.
    static void turned(const float* c, const float* s, int pos, float* to) {
        const int near = pos % 128 * PAIRS, far = (128 + pos / 128) * PAIRS;
        for (int d = 0; d < PAIRS; d += 4) {
            const F a0 = vld1q_f32(c + near + d), b0 = vld1q_f32(s + near + d), a1 = vld1q_f32(c + far + d),
                    b1 = vld1q_f32(s + far + d), t = vaddq_f32(vmulq_f32(b0, a1), vmulq_f32(a0, b1));
            vst1q_f32(to + d, vsubq_f32(vmulq_f32(a0, a1), vmulq_f32(b0, b1)));
            vst1q_f32(to + PAIRS + d, t);
            vst1q_f32(to + 2 * PAIRS + d, vnegq_f32(t));
        }
    }

    // n numbers as bytes. Returns their unit.
    static float narrow(const float* x, int n, int8_t* o) {
        F top = vdupq_n_f32(0);
        for (int i = 0; i < n; i += 4) top = vmaxq_f32(top, vabsq_f32(vld1q_f32(x + i)));
        const float s = vmaxvq_f32(top) / 127.f + 1e-30f;
        const F u = vdupq_n_f32(1.f / s);
        const auto f = [&](int i) { return vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), u))); };
        for (int i = 0; i < n; i += 16)
            vst1q_s8(o + i, vcombine_s8(vqmovn_s16(vcombine_s16(f(i), f(i + 4))),
                                        vqmovn_s16(vcombine_s16(f(i + 8), f(i + 12)))));
        return s;
    }

    static int32_t dot(const int8_t* x, const int8_t* y, int n) {
        int32x4_t s[4];
        for (auto& v : s) v = vdupq_n_s32(0);
        for (int i = 0; i < n; i += 64)
            for (int j = 0; j < 4; j++) s[j] = vdotq_s32(s[j], vld1q_s8(x + i + 16 * j), vld1q_s8(y + i + 16 * j));
        return vaddvq_s32(vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3])));
    }

    // The first c of four numbers, the others are zero.
    static F some(F v, int c) {
        static const int32_t lane[4] = {0, 1, 2, 3};
        return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), vcltq_s32(vld1q_s32(lane), vdupq_n_s32(c))));
    }

    // The softmax of `count` scores, the largest is top, times the scales of the values, as whole numbers: the sum with
    // values in bytes fits into 32 bits. rest: what else the sum of the softmax has, relative to the largest one.
    // Returns the unit. The arrays have room for a multiple of four, and the scales are zero there.
    static float shares(float* score, const float* scale, size_t count, float top, float rest, int32_t* w) {
        const F high = vdupq_n_f32(top), e = vdupq_n_f32(LOG2E);
        const size_t four = (count + 3) / 4 * 4;
        F all = vdupq_n_f32(0), most = all;
        for (size_t i = 0; i < four; i += 4) {
            const F p = power(vmulq_f32(vsubq_f32(vld1q_f32(score + i), high), e)),
                    q = i + 4 > count ? some(p, int(count - i)) : p, u = vmulq_f32(q, vld1q_f32(scale + i));
            all = vaddq_f32(all, q);
            most = vmaxq_f32(most, u);
            vst1q_f32(score + i, u);
        }
        const float peak = std::max(1e-30f, vmaxvq_f32(most)), unit = peak / std::min(32767.f, float(1 << 24) / float(count));
        const F back = vdupq_n_f32(1.f / unit);
        for (size_t i = 0; i < four; i += 4) vst1q_s32(w + i, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(score + i), back)));
        return unit / (vaddvq_f32(all) + rest);
    }

    // If something fails, the conversations stay as long as they were.
    struct Guard {
        std::vector<zd_session*> s;
        bool good = false;

        ~Guard() {
            for (zd_session* i : s)
                if (!good) i->past->cut(i->n);
        }
    };

    void append(zd_session& s, const int64_t* ids, int count, float* hidden, const int32_t* cancel) {
        History& past = *s.past;
        Guard guard{{&s}};
        past.token.insert(past.token.end(), ids, ids + count);
        const int end = goal = s.n + count;
        for (int c; past.done < end;) {
            c = std::min(m.batch - past.done % R, end - past.done);
            line.clear();
            for (int i = past.done; i < past.done + c; i++)
                line.push_back({&s, i, past.token[size_t(i)], i == end - 1 ? hidden : nullptr, i});
            go(cancel);
        }
        guard.good = true;
    }

    void lanes(const zd_lane* v, int count) {
        Guard guard;
        line.clear();
        for (int i = 0, e; i < count; i = e) {
            zd_session& s = *v[i].session;
            History& past = *s.past;
            for (int t = past.done; t < s.n; t++) line.push_back({&s, t, past.token[size_t(t)], nullptr, t});
            for (e = i; e < count && v[e].session == &s; e++) {
                line.push_back({&s, s.n + e - i, v[e].token, v[e].hidden, s.n + e - i});
                past.token.push_back(int32_t(v[e].token));
            }
            guard.s.push_back(&s);
        }
        go(nullptr);
        guard.good = true;
    }
};
} // namespace
} // namespace zd
