// The forward pass of DeepSeek V4, files of kind 3. engine.cpp includes this once, after decoder.hpp.
//
// The state of a token has four branches. A block, attention or experts, gets a weighted sum of them, and its result goes
// into all four with other weights. Between the blocks the branches are mixed by a matrix whose rows and columns sum to
// one. All these weights are a small function of the state itself.
//
// The attention has one vector per token that is key and value at once, and older vectors that stand for 4 or 128 tokens,
// see past.hpp. Layers with 4 choose the best older vectors for every token with an index.
#pragma once
#include "decoder.hpp"

namespace zd {
namespace {
constexpr float LOG2E = 1.44269504f;

// sqrt(log(1 + exp(v)))
inline F soft(F v) {
    const F one = vdupq_n_f32(1), u = power(vmulq_f32(vnegq_f32(vabsq_f32(v)), vdupq_n_f32(LOG2E)));
    // log(1 + u) = 2 atanh(s)
    const F s = vdivq_f32(u, vaddq_f32(u, vdupq_n_f32(2))), t = vmulq_f32(s, s);
    F p = vfmaq_f32(vdupq_n_f32(1.f / 11), vdupq_n_f32(1.f / 13), t);
    for (const float c : {1.f / 9, 1.f / 7, 1.f / 5, 1.f / 3}) p = vfmaq_f32(vdupq_n_f32(c), p, t);
    p = vfmaq_f32(one, p, t);
    const F more = vmulq_f32(vaddq_f32(s, s), p);
    return vsqrtq_f32(vaddq_f32(vmaxq_f32(v, vdupq_n_f32(0)), more));
}

struct Deep : Decoder {
    static constexpr int WIDE = Past::WIDE, INDEX = Past::INDEX, FREE = Past::FREE, BRANCHES = 4, MIX = 24, PAIRS = 32;
    static constexpr float SOFT = 1e-6f;

    // The rows of a session follow each other.
    struct Part {
        zd_session* s;
        int first, count;
        std::vector<float> sums; // take the place of those of the session when the pass is over
        std::vector<Past::Mark> due;
    };

    // What a row sees: vectors with their scales.
    struct View {
        std::vector<const int8_t*> x;
        std::vector<float> scale;
    };

    const int Q, P, K, rank; // inputs of the second matrix; parts of the result of the attention, their inputs, outputs
    std::vector<Part> part;
    std::vector<View> view;
    std::vector<std::vector<int>> best; // the older vectors that a row has chosen
    std::vector<float> angle;           // [n][2][cos, sin, -sin][32]: of texts without and with older vectors
    std::vector<float> ready;           // finished older vectors and their index
    std::vector<int> group;             // which ones these are
    size_t wa = 0, wb = 0;              // floats of a row of a and b
    float *h = nullptr, *after = nullptr; // [n][4][D], [n][4]: the branches, the weights of a result
    float *a = nullptr, *b = nullptr;     // results of the first two matrices. b: later what the attention returns
    float *mid = nullptr, *y = nullptr;   // [n][P*rank], [n][D]: results of a block

    Deep(zd_model& model, Scratch& s)
        : Decoder(model, s), Q(m.d.query), P(m.d.parts), K(A / P), rank(m.d.rank) {
        for (const DeepLayer& l : m.deep) {
            wa = std::max(wa, size_t(l.m[0].t.panels) * R);
            wb = std::max(wb, size_t(l.m[1].t.panels) * R);
        }
    }

    float* state(int r) const { return h + size_t(r) * size_t(BRANCHES * D); }

    // f(row, scratch) for all rows.
    template <class Fn> void single(Fn&& f) {
        z.pool.run(n, [&](int r, int id) { f(r, z.arena[size_t(id)]); });
    }

    // ------------------------------------------------------------------------------------------------ branches
    // The normalised state times weights [4 D][24], plus base: the first V*4 results.
    template <int V> void weights(int r, const float16_t* w, int stride, const float* base, float* out) const {
        const float* s = state(r);
        F sum[BRANCHES][V], size[BRANCHES];
        for (int k = 0; k < BRANCHES; k++) {
            size[k] = vdupq_n_f32(0);
            for (F& v : sum[k]) v = size[k];
            for (int d = 0; d < D; d += 4, s += 4) {
                const F x = vld1q_f32(s);
                size[k] = vfmaq_f32(size[k], x, x);
                for (int i = 0; i < 4; i++, w += stride)
                    for (int j = 0; j < V; j++) sum[k][j] = vfmaq_n_f32(sum[k][j], load(w + 4 * j), s[i]);
            }
        }
        const float q = 1.f / std::sqrt(vaddvq_f32(merged(size, false)) / float(BRANCHES * D) + m.h.eps);
        for (int j = 0; j < V; j++) {
            const F t[4] = {sum[0][j], sum[1][j], sum[2][j], sum[3][j]};
            vst1q_f32(out + 4 * j, vfmaq_n_f32(vld1q_f32(base + 4 * j), merged(t, false), q));
        }
    }

    // out = the sum of the branches with these weights.
    void sum(int r, const float* w, float* out) const {
        const float* s = state(r);
        for (int d = 0; d < D; d += 4) {
            F t = vmulq_n_f32(vld1q_f32(s + d), w[0]);
            for (int k = 1; k < BRANCHES; k++) t = vfmaq_n_f32(t, vld1q_f32(s + k * D + d), w[k]);
            vst1q_f32(out + d, t);
        }
    }

    // How much of every branch goes into a block.
    static void before(const float* g, float* w) { vst1q_f32(w, vaddq_f32(sigmoid(vld1q_f32(g)), vdupq_n_f32(SOFT))); }

    // The input of a block for a row. The branches are mixed at once: only the result of the block is missing then.
    void mix(int r, const DeepLayer& f, int half, float* out) {
        float g[MIX], w[BRANCHES], c[BRANCHES][4];
        weights<MIX / 4>(r, f.mix[half], MIX, f.base[half], g);
        before(g, w);
        sum(r, w, out);
        const F s = sigmoid(vld1q_f32(g + 4)), little = vdupq_n_f32(SOFT);
        vst1q_f32(after + BRANCHES * r, vaddq_f32(s, s));
        F t[BRANCHES];
        for (int j = 0; j < BRANCHES; j++) {
            const F v = vld1q_f32(g + 8 + 4 * j);
            const F p = power(vmulq_n_f32(vsubq_f32(v, vdupq_n_f32(vmaxvq_f32(v))), LOG2E));
            t[j] = vaddq_f32(vdivq_f32(p, vdupq_n_f32(vaddvq_f32(p))), little);
        }
        const auto columns = [&] {
            const F all = vaddq_f32(vaddq_f32(vaddq_f32(vaddq_f32(t[0], t[1]), t[2]), t[3]), little);
            for (F& v : t) v = vdivq_f32(v, all);
        };
        columns();
        for (int i = 0; i < 19; i++) {
            for (F& v : t) v = vdivq_f32(v, vdupq_n_f32(vaddvq_f32(v) + SOFT));
            columns();
        }
        for (int j = 0; j < BRANCHES; j++) vst1q_f32(c[j], t[j]);
        float* o = state(r);
        for (int d = 0; d < D; d += 4) {
            F v[BRANCHES], u[BRANCHES];
            for (int j = 0; j < BRANCHES; j++) v[j] = vld1q_f32(o + j * D + d);
            for (int k = 0; k < BRANCHES; k++) {
                u[k] = vmulq_n_f32(v[0], c[0][k]);
                for (int j = 1; j < BRANCHES; j++) u[k] = vfmaq_n_f32(u[k], v[j], c[j][k]);
            }
            for (int k = 0; k < BRANCHES; k++) vst1q_f32(o + k * D + d, u[k]);
        }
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

    // The inputs of the first product of a block, from the branches.
    void begin(const DeepLayer& f, int half) {
        single([&](int r, Arena&) { mix(r, f, half, y + size_t(r) * size_t(D)); });
        encode(D, D, [&](int r, int c, Arena& s, Range* v) {
            norm(y + size_t(r) * size_t(D), half ? f.n2 : f.n1, half ? f.z2 : f.z1, s.row, c, D, m.h.eps, v);
            return s.row;
        });
    }

    // ------------------------------------------------------------------------------------------------ vectors
    // Cosines and sines of a position, and the sines with the other sign.
    void turned(int pos, bool older, float* to) const {
        const float *c = m.at<float>(older ? m.d.cos : m.h.cos), *s = m.at<float>(older ? m.d.sin : m.h.sin);
        const int near = pos % 128 * PAIRS, far = (128 + pos / 128) * PAIRS;
        for (int d = 0; d < PAIRS; d += 4) {
            const F a0 = vld1q_f32(c + near + d), b0 = vld1q_f32(s + near + d), a1 = vld1q_f32(c + far + d),
                    b1 = vld1q_f32(s + far + d), t = vaddq_f32(vmulq_f32(b0, a1), vmulq_f32(a0, b1));
            vst1q_f32(to + d, vsubq_f32(vmulq_f32(a0, a1), vmulq_f32(b0, b1)));
            vst1q_f32(to + PAIRS + d, t);
            vst1q_f32(to + 2 * PAIRS + d, vnegq_f32(t));
        }
    }

    const float* turn(int r, bool older) const { return angle.data() + (2 * size_t(r) + older) * 3 * PAIRS; }

    // n numbers as bytes. Returns their unit.
    static float bytes(const float* x, int n, int8_t* o) {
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

    // A vector for the records: x/rms(x)*w with the last 64 numbers turned.
    void vector(const float* x, const float16_t* w, const float* t, const Past::Rows& to, int row) const {
        float o[WIDE];
        const int n = to.size;
        unit(x, w, o, n, m.h.eps);
        rope(o + n - 2 * PAIRS, o + n - 2 * PAIRS, t, t + PAIRS, 16, 2 * PAIRS);
        to.scale[row] = bytes(o, n, to.row(row));
    }

    static int32_t dot(const int8_t* x, const int8_t* y, int n) {
        int32x4_t s[4];
        for (auto& v : s) v = vdupq_n_s32(0);
        for (int i = 0; i < n; i += 64)
            for (int j = 0; j < 4; j++) s[j] = vdotq_s32(s[j], vld1q_s8(x + i + 16 * j), vld1q_s8(y + i + 16 * j));
        return vaddvq_s32(vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3])));
    }

    // Columns of the results of the first matrix after the compressed query and the vector of the token: numbers for older
    // vectors, their weights, how much a head counts for the choice, and the same two for the index.
    struct Columns4 {
        int value, weight, head, small, less;
    };

    Columns4 columns(int ratio) const {
        const int v = Q + WIDE, twice = ratio == 4 ? 2 : 1, w = v + twice * WIDE, e = w + twice * WIDE, i = e + H;
        return {v, w, e, i, i + 2 * INDEX};
    }

    // Weighted means that grow token by token: the largest weight so far (as a logarithm), the sum of all weights in
    // units of it, and the weighted sum. [3][size]
    static void add(float* s, int size, int from, const float* x, const float* w, const float16_t* place, int count) {
        float *top = s + from, *all = top + size, *sum = all + size;
        const F none = vdupq_n_f32(0), e = vdupq_n_f32(LOG2E);
        for (int i = 0; i < count; i += 4) {
            const F v = vaddq_f32(vld1q_f32(w + from + i), load(place + from + i)), t = vld1q_f32(top + i),
                    up = vsubq_f32(v, t), old = power(vmulq_f32(vminq_f32(vnegq_f32(up), none), e)),
                    now = power(vmulq_f32(vminq_f32(up, none), e));
            vst1q_f32(top + i, vmaxq_f32(t, v));
            vst1q_f32(all + i, vfmaq_f32(now, vld1q_f32(all + i), old));
            vst1q_f32(sum + i, vfmaq_f32(vmulq_f32(now, vld1q_f32(x + from + i)), vld1q_f32(sum + i), old));
        }
    }

    // Continues the older vectors with the new tokens, and writes those that are finished.
    void older(int l) {
        const DeepLayer& f = m.deep[size_t(l)];
        if (!f.ratio) return;
        constexpr int STEP = 128, SIZE = WIDE + INDEX;
        const Past::Place& place = m.shape->layer[size_t(l)];
        const Columns4 at = columns(f.ratio);
        const bool two = f.ratio == 4;
        const int tasks = WIDE / STEP + two;
        std::vector<int> start(part.size() + 1);
        for (size_t i = 0; i < part.size(); i++) {
            const int p = line[size_t(part[i].first)].pos;
            start[i + 1] = start[i] + (p + part[i].count) / f.ratio - p / f.ratio;
        }
        ready.resize(size_t(start.back() + 1) * size_t(SIZE));
        z.pool.run(int(part.size()) * tasks, [&](int task, int) {
            Part& q = part[size_t(task / tasks)];
            const bool index = task % tasks == WIDE / STEP;
            const int size = index ? INDEX : WIDE, from = index ? 0 : task % tasks * STEP, many = two ? 2 * size : size,
                      x = index ? at.small : at.value, w = index ? at.less : at.weight;
            const size_t shift = place.sums + size_t(index ? 2 * 3 * WIDE : 0);
            const float16_t* own = index ? f.iplace : f.place;
            float *now = q.sums.data() + shift, *next = now + 3 * size;
            float* out = ready.data() + size_t(start[size_t(task / tasks)]) * size_t(SIZE) + (index ? WIDE : 0) + from;
            size_t due = 0;
            for (int r = q.first; r < q.first + q.count; r++) {
                const int pos = line[size_t(r)].pos, j = pos % f.ratio;
                const float* v = a + size_t(r) * wa;
                const float16_t* p = own + j * many;
                if (two) {
                    // The first half of the numbers belongs to the vector after this one.
                    add(now, size, from, v + x + size, v + w + size, p + size, STEP);
                    add(next, size, from, v + x, v + w, p, STEP);
                } else
                    add(now, size, from, v + x, v + w, p, STEP);
                if (j == f.ratio - 1) {
                    for (int i = 0; i < STEP; i += 4)
                        vst1q_f32(out + i, vdivq_f32(vld1q_f32(now + 2 * size + from + i), vld1q_f32(now + size + from + i)));
                    out += SIZE;
                    float* o = two ? next : now;
                    for (int i = 0; i < 3 && two; i++) std::copy_n(next + i * size + from, STEP, now + i * size + from);
                    std::fill_n(o + from, STEP, -std::numeric_limits<float>::infinity());
                    std::fill_n(o + size + from, STEP, 0.f);
                    std::fill_n(o + 2 * size + from, STEP, 0.f);
                }
                for (; due < q.due.size() && q.due[due].at == pos + 1; due++)
                    for (int i = 0; i < (two ? 6 : 3); i++)
                        std::copy_n(now + i * size + from, STEP, q.due[due].p() + shift + size_t(i * size + from));
            }
        });
        for (size_t i = 0; i < part.size(); i++) {
            const Past& past = *part[i].s->past;
            const int first = line[size_t(part[i].first)].pos / f.ratio;
            z.pool.run(start[i + 1] - start[i], [&](int k, int) {
                const int g = first + k, each = PastShape::older(f.ratio), last = (g + 1) * f.ratio - 1;
                float t[3 * PAIRS];
                turned(g * f.ratio, true, t);
                const float* x = ready.data() + size_t(start[i] + k) * size_t(SIZE);
                vector(x, f.cn, t, past.older(l, last / R), g % each);
                if (two) vector(x + WIDE, f.icn, t, past.index(l, last / R), g % each);
            });
        }
    }

    // ------------------------------------------------------------------------------------------------ attention
    // So many older vectors are there for a position.
    static int count_older(const DeepLayer& f, int pos) { return f.ratio ? (pos + 1) / f.ratio : 0; }

    bool choosy(const DeepLayer& f, int r) const { return f.ratio == 4 && count_older(f, line[size_t(r)].pos) > m.d.choice; }

    // Layers with many older vectors: the best ones for every row.
    void choose_older(int l) {
        const DeepLayer& f = m.deep[size_t(l)];
        const Columns4 at = columns(f.ratio);
        best.resize(size_t(n));
        std::vector<int> rows;
        for (int r = 0; r < n; r++) {
            best[size_t(r)].clear();
            if (choosy(f, r)) rows.push_back(r);
        }
        if (rows.empty()) return;
        // The queries of all heads as bytes, with the weights of the heads.
        std::vector<int8_t> query(rows.size() * size_t(H * INDEX));
        std::vector<float> weight(rows.size() * size_t(H));
        z.pool.run(int(rows.size()), [&](int i, int) {
            const size_t r = size_t(rows[size_t(i)]);
            const float* t = turn(int(r), true);
            for (int j = 0; j < H; j++) {
                float* q = b + r * wb + A + j * INDEX;
                rope(q + INDEX - 2 * PAIRS, q + INDEX - 2 * PAIRS, t, t + PAIRS, 16, 2 * PAIRS);
                weight[size_t(i * H + j)] = bytes(q, INDEX, query.data() + size_t(i * H + j) * INDEX) * a[r * wa + size_t(at.head + j)];
            }
        });
        std::vector<std::vector<float>> score(rows.size());
        constexpr int EACH = 32; // vectors of a task, 8 of every block
        std::vector<std::pair<int, int>> task;
        for (size_t i = 0; i < rows.size(); i++) {
            const int c = count_older(f, line[size_t(rows[i])].pos);
            score[i].resize(size_t(c));
            for (int g = 0; g < c; g += EACH) task.push_back({int(i), g});
        }
        z.pool.run(int(task.size()), [&](int k, int) {
            const auto [i, first] = task[size_t(k)];
            const Line& q = line[size_t(rows[size_t(i)])];
            std::vector<float>& to = score[size_t(i)];
            const int each = PastShape::older(4);
            for (int g = first; g < std::min(int(to.size()), first + EACH); g++) {
                const Past::Rows x = q.s->past->index(l, g / each);
                float s = 0;
                for (int j = 0; j < H; j++) {
                    const int32_t v = dot(query.data() + size_t(i * H + j) * INDEX, x.row(g % each), INDEX);
                    if (v > 0) s += float(v) * weight[size_t(i * H + j)];
                }
                to[size_t(g)] = s * x.scale[g % each];
            }
        });
        z.pool.run(int(rows.size()), [&](int i, int) {
            const std::vector<float>& s = score[size_t(i)];
            std::vector<int>& o = best[size_t(rows[size_t(i)])];
            o.resize(s.size());
            for (size_t g = 0; g < o.size(); g++) o[g] = int(g);
            const auto good = o.begin() + m.d.choice;
            std::nth_element(o.begin(), good, o.end(), [&](int u, int v) {
                return s[size_t(u)] != s[size_t(v)] ? s[size_t(u)] > s[size_t(v)] : u < v;
            });
            o.erase(good, o.end());
            std::sort(o.begin(), o.end());
        });
    }

    // Queries in b become what the attention returns.
    void attend(int l) {
        const DeepLayer& f = m.deep[size_t(l)];
        view.resize(size_t(n));
        single([&](int r, Arena&) {
            const Line& q = line[size_t(r)];
            const Past& past = *q.s->past;
            View& v = view[size_t(r)];
            v.x.clear();
            v.scale.clear();
            const auto see = [&](const Past::Rows& x, int i) {
                v.x.push_back(x.row(i));
                v.scale.push_back(x.scale[i]);
            };
            for (int i = std::max(0, q.pos + 1 - Past::WINDOW); i <= q.pos; i++) see(past.tokens(l, i / R), i % R);
            const auto old = [&](int g) {
                see(past.older(l, ((g + 1) * f.ratio - 1) / R), g % PastShape::older(f.ratio));
            };
            if (choosy(f, r))
                for (int g : best[size_t(r)]) old(g);
            else
                for (int g = 0, c = count_older(f, q.pos); g < c; g++) old(g);
            while (v.scale.size() % 4) v.scale.push_back(0);
        });
        const int step = n < 4 ? 4 : H; // heads of a task
        z.pool.run(n * (H / step), [&](int i, int) {
            const int r = i / (H / step);
            for (int j = i % (H / step) * step, e = j + step; j < e; j++) head(l, r, j);
        });
    }

    void head(int l, int r, int j) {
        const DeepLayer& f = m.deep[size_t(l)];
        const View& v = view[size_t(r)];
        const float* t = turn(r, f.ratio);
        const size_t count = v.x.size(), four = v.scale.size();
        float* q = b + size_t(r) * wb + j * WIDE;
        // The query: x/rms(x), turned, as bytes.
        F s[4];
        for (F& x : s) x = vdupq_n_f32(0);
        for (int i = 0; i < WIDE; i += 16)
            for (int k = 0; k < 4; k++) {
                const F x = vld1q_f32(q + i + 4 * k);
                s[k] = vfmaq_f32(s[k], x, x);
            }
        const float size = 1.f / std::sqrt(vaddvq_f32(merged(s, false)) / float(WIDE) + m.h.eps);
        rope(q + FREE, q + FREE, t, t + PAIRS, 16, 2 * PAIRS);
        int8_t code[WIDE];
        const float own = bytes(q, WIDE, code) * size * root;
        // Scores, and their softmax together with a vector of zeros that has a score of its own.
        thread_local std::vector<float> score;
        score.assign(four, -std::numeric_limits<float>::infinity());
        float top = f.sink[j];
        for (size_t i = 0; i < count; i++) {
            score[i] = float(dot(code, v.x[i], WIDE)) * (own * v.scale[i]);
            top = std::max(top, score[i]);
        }
        const F high = vdupq_n_f32(top), e = vdupq_n_f32(LOG2E);
        F all = vdupq_n_f32(0), most = all;
        for (size_t i = 0; i < four; i += 4) {
            const F x = vld1q_f32(&score[i]);
            // Rows behind the last one are minus infinity: their scale is zero, and so is what they would add.
            const F p = i + 4 > count ? some(power(vmulq_f32(vsubq_f32(x, high), e)), int(count - i))
                                      : power(vmulq_f32(vsubq_f32(x, high), e));
            all = vaddq_f32(all, p);
            const F u = vmulq_f32(p, vld1q_f32(&v.scale[i]));
            most = vmaxq_f32(most, u);
            vst1q_f32(&score[i], u);
        }
        const float none = vgetq_lane_f32(power(vdupq_n_f32((f.sink[j] - top) * LOG2E)), 0),
                    peak = std::max(1e-30f, vmaxvq_f32(most)),
                    unit = peak / std::min(32767.f, float(1 << 24) / float(count));
        // The sum in whole numbers. Most weights are nothing.
        int32_t sum[WIDE] = {};
        const F back = vdupq_n_f32(1.f / unit);
        for (size_t i = 0; i < four; i += 4) {
            int32_t w[4];
            vst1q_s32(w, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&score[i]), back)));
            for (size_t k = i; k < std::min(count, i + 4); k++)
                if (const int32_t u = w[k - i]) {
                    const int8_t* x = v.x[k];
                    for (int d = 0; d < WIDE; d++) sum[d] += u * x[d];
                }
        }
        const F scale4 = vdupq_n_f32(unit / (vaddvq_f32(all) + none));
        for (int d = 0; d < WIDE; d += 4) vst1q_f32(q + d, vmulq_f32(vcvtq_f32_s32(vld1q_s32(sum + d)), scale4));
        rope(q + FREE, q + FREE, t, t + 2 * PAIRS, 16, 2 * PAIRS);
    }

    // The first c of four numbers, the others are zero.
    static F some(F v, int c) {
        static const int32_t lane[4] = {0, 1, 2, 3};
        return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), vcltq_s32(vld1q_s32(lane), vdupq_n_s32(c))));
    }

    void attention(int l, bool last) {
        DeepLayer& f = m.deep[size_t(l)];
        begin(f, 0);
        product(f.m[0], 1, [&](int p, Arena& s, int r, int c) {
            times(f.m[0], p, s, r, c, 1, 1, a + size_t(r) * wa + p * R, int(wa), false);
        });
        foresee(l);
        single([&](int r, Arena&) {
            const Line& q = line[size_t(r)];
            vector(a + size_t(r) * wa + Q, f.kn, turn(r, f.ratio), q.s->past->tokens(l, q.pos / R), q.pos % R);
        });
        older(l);
        if (last) results();
        if (!n) return;
        encode(Q, Q, [&](int r, int c, Arena& s, Range* v) {
            for (int i = 0; i < c; i++)
                norm(a + size_t(r + i) * wa, f.qn, f.zq, s.row + i * Q, 1, Q, m.h.eps, v + i);
            return s.row;
        });
        bool all = false;
        for (int r = 0; r < n; r++) all |= choosy(f, r);
        product(f.m[1], 1, [&](int p, Arena& s, int r, int c) {
            if (p < A / R || all) times(f.m[1], p, s, r, c, 1, 1, b + size_t(r) * wb + p * R, int(wb), false);
        });
        if (f.ratio == 4) choose_older(l);
        attend(l);
        const int wide = P * rank;
        for (int g = 0; g < P; g++) {
            encode(K, int(wb), [&](int r, int c, Arena&, Range* v) {
                for (int i = 0; i < c; i++) {
                    float* x = b + size_t(r + i) * wb + g * K;
                    for (int d = 0; d < K; d += 4)
                        vst1q_f32(x + d, vsubq_f32(vmulq_f32(vld1q_f32(x + d), load(f.ao + g * K + d)), load(f.zo + g * K + d)));
                    v[i] = span(x, K);
                }
                return b + size_t(r) * wb + g * K;
            });
            product(f.m[2 + g], 1, [&](int p, Arena& s, int r, int c) {
                times(f.m[2 + g], p, s, r, c, 1, 1, mid + size_t(r) * size_t(wide) + g * rank + p * R, wide, false);
            });
        }
        encode(wide, wide, [&](int r, int c, Arena&, Range* v) {
            for (int i = 0; i < c; i++) v[i] = span(mid + size_t(r + i) * size_t(wide), wide);
            return mid + size_t(r) * size_t(wide);
        });
        Matrix& o = f.m[2 + P];
        product(o, 1, [&](int p, Arena& s, int r, int c) {
            times(o, p, s, r, c, 1, 1, y + size_t(r) * size_t(D) + p * R, D, false);
        });
        join();
    }

    // Nothing follows the last layer: only rows with a result go on.
    void results() {
        size_t k = 0;
        for (size_t r = 0; r < line.size(); r++)
            if (line[r].hidden) {
                if (k < r) {
                    line[k] = line[r];
                    std::memcpy(state(int(k)), state(int(r)), size_t(BRANCHES * D) * 4);
                    std::memcpy(after + BRANCHES * k, after + BRANCHES * r, BRANCHES * 4);
                    std::memcpy(a + k * wa, a + r * wa, wa * 4);
                    std::copy_n(&angle[r * 6 * PAIRS], 6 * PAIRS, &angle[k * 6 * PAIRS]);
                }
                k++;
            }
        line.resize(k);
        count();
    }

    // ------------------------------------------------------------------------------------------------ experts
    // The experts of a row from the scores of the router, by number, and their shares. -1: left out. The shared one is
    // the last. sure: by how much each is better than the first one that is not taken.
    void choose(const DeepLayer& f, int64_t token, const float* score, int* expert, float* share, float* sure) const {
        const int E = int(m.h.experts), T = int(m.h.top);
        float v[1024], w[1024];
        for (int e = 0; e < E; e += 4) {
            const F x = soft(vld1q_f32(score + e));
            vst1q_f32(v + e, x);
            vst1q_f32(w + e, f.bias ? vaddq_f32(x, vld1q_f32(f.bias + e)) : x);
        }
        float next = -std::numeric_limits<float>::infinity();
        if (f.hash)
            for (int i = 0; i < T; i++) expert[i] = f.hash[size_t(token) * size_t(T) + size_t(i)];
        else {
            int k = 0;
            for (int e = 0; e < E; e++) {
                if (k == T && !(w[e] > w[expert[T - 1]])) {
                    next = std::max(next, w[e]);
                    continue;
                }
                if (k == T) next = std::max(next, w[expert[T - 1]]);
                int i = k < T ? k++ : T - 1;
                for (; i && w[e] > w[expert[i - 1]]; i--) expert[i] = expert[i - 1];
                expert[i] = e;
            }
        }
        std::sort(expert, expert + T);
        float sum = 0;
        for (int i = 0; i < T; i++) sum += v[expert[i]];
        for (int i = 0; i < T; i++) {
            const float own = v[expert[i]] / sum;
            if (sure) sure[i] = f.hash ? 1.f : w[expert[i]] - next;
            share[i] = own * m.d.scale;
            if (own < m.skip) expert[i] = -1;
        }
        expert[T] = E;
        share[T] = 1;
    }

    void experts(int l) {
        DeepLayer& f = m.deep[size_t(l)];
        const int E = int(m.h.experts), T = slots;
        copied = plain;
        begin(f, 1);
        copied = false;
        float* score = reinterpret_cast<float*>(extra);
        int* pick = reinterpret_cast<int*>(score + size_t(n) * size_t(E));
        float* share = reinterpret_cast<float*>(pick + n * T);
        Matrix& router = f.m[3 + P];
        product(router, 1, [&](int p, Arena& s, int r, int c) {
            times(router, p, s, r, c, 1, 1, score + size_t(r) * size_t(E) + p * R, E, false);
        });
        single([&](int r, Arena&) {
            choose(f, line[size_t(r)].token, score + size_t(r) * size_t(E), pick + r * T, share + r * T, nullptr);
            std::fill_n(y + size_t(r) * size_t(D), D, 0.f);
        });
        x = y;
        mixture(l, E + 1, pick, share, reinterpret_cast<uint8_t*>(share + n * T));
        need(!broken, "an expert in the weight file is damaged or cannot be read");
        join();
    }

    std::vector<float> hope4;

    // Asks for the experts that this layer and the next ones will probably take, from the state that is there now.
    void foresee(int l) {
        if (!m.store || !m.feed) return;
        const int E = int(m.h.experts), T = slots, layers = std::min(int(m.h.layers) - l, direct ? AHEAD : 1),
                  many = (n + FEW - 1) / FEW;
        std::vector<int> pick(size_t(layers * n * T));
        std::vector<float> sure(pick.size());
        z.pool.run(layers * many, [&](int task, int id) {
            Arena& s = z.arena[size_t(id)];
            const int i = task / many, first = task % many * FEW, c = std::min(FEW, n - first);
            const DeepLayer& f = m.deep[size_t(l + i)];
            float g[BRANCHES], w[BRANCHES], score[FEW][1024], share[33], unit[FEW];
            Row in[FEW];
            const int32_t no[FEW] = {};
            for (int r = 0; r < c && !f.hash; r++) {
                weights<1>(first + r, f.mix[1], MIX, f.base[1], g);
                before(g, w);
                float* v = s.row + size_t(r) * size_t(D);
                sum(first + r, w, v);
                Range t;
                norm(v, f.n2, f.z2, v, 1, D, m.h.eps, &t);
                const Quant q = quant(t);
                uint8_t* code = s.codes + r * D;
                zd::encode<false>(v, code, size_t(D), q);
                in[r] = halve(code, D, q.zero, code, s.rest + r * D, s.xs + r * (D / 4));
                unit[r] = q.scale;
            }
            Matrix router = f.m[3 + P];
            for (const zd::Part& o : router.part) {
                if (f.hash) break;
                router.t.base = m.feed->kept(o.piece);
                for (int p = o.first; p < o.last; p++) {
                    tree_dot(router.t, p, c, in, s.acc);
                    neon_floats(s.acc, c, router.columns(p, nullptr), no, unit, 1, 1, score[0] + p * R, 1024, false);
                }
            }
            for (int r = 0; r < c; r++) {
                const size_t to = size_t((i * n + first + r) * T);
                if (f.hash) std::fill_n(score[r], E, 0.f);
                choose(f, line[size_t(first + r)].token, score[r], &pick[to], share, &sure[to]);
            }
        });
        order.clear();
        const int N = E + 1;
        for (int i = 0; i < layers; i++) {
            hope4.assign(size_t(N), 0);
            for (int j = i * n * T; j < (i + 1) * n * T; j++)
                if (pick[size_t(j)] >= 0 && pick[size_t(j)] < E)
                    hope4[size_t(pick[size_t(j)])] = std::max(hope4[size_t(pick[size_t(j)])], sure[size_t(j)] + 1e-9f);
            const size_t from = order.size();
            order.push_back((l + i) * N + E);
            for (int e = 0; e < E; e++)
                if (hope4[size_t(e)] > 0) order.push_back((l + i) * N + e);
            std::sort(order.begin() + ptrdiff_t(from) + 1, order.end(), [&](int u, int v) {
                const float s = hope4[size_t(u % N)], t = hope4[size_t(v % N)];
                return s != t ? s > t : u < v;
            });
        }
        m.store->foresee(order.data(), int(order.size()));
    }

    // ------------------------------------------------------------------------------------------------ a pass
    void pass(const int32_t* cancel) {
        const int L = int(m.h.layers);
        if (m.feed) m.feed->start(0);
        single([&](int r, Arena&) {
            float* o = state(r);
            try {
                token(line[size_t(r)].token, o);
            } catch (...) {
                broken = true;
                return;
            }
            for (int k = 1; k < BRANCHES; k++) std::memcpy(o + k * D, o, size_t(D) * 4);
            for (int k = 0; k < 2; k++) turned(line[size_t(r)].pos, k, &angle[(2 * size_t(r) + size_t(k)) * 3 * PAIRS]);
        });
        need(!broken, "the weight file is damaged or cannot be read");
        for (int l = 0; l < L; l++) {
            need(!(cancel && __atomic_load_n(cancel, __ATOMIC_RELAXED)), "cancelled");
            need(l != 1 || !m.fault.exchange(false, std::memory_order_relaxed), "interrupted");
            attention(l, l + 1 == L);
            if (!n) return;
            experts(l);
        }
        single([&](int r, Arena& s) {
            float g[BRANCHES], w[BRANCHES];
            weights<1>(r, m.at<float16_t>(m.d.mixer), BRANCHES, m.d.base, g);
            before(g, w);
            sum(r, w, s.row);
            Range v;
            norm(s.row, m.at<float>(m.h.norm), line[size_t(r)].hidden, 1, D, m.h.eps, &v);
        });
    }

    // Runs the rows in `line`, and the sessions get longer.
    void go(const int32_t* cancel) {
        part.clear();
        for (int r = 0, e; r < int(line.size()); r = e) {
            zd_session* s = line[size_t(r)].s;
            for (e = r + 1; e < int(line.size()) && line[size_t(e)].s == s;) e++;
            Past& past = *s->past;
            need(line[size_t(r)].pos == past.done, "unexpected position");
            Store* const lender = m.feed ? m.store.get() : nullptr;
            past.grow(past.done + e - r, lender);
            Part p{s, r, e - r, past.sums, {}};
            // Places to which the conversation can be cut without computing much again: some of them, and right before
            // the last token of a prompt.
            const int end = past.done + p.count, prompt = p.count > 1 && line[size_t(e - 1)].hidden ? end - 1 : -1;
            for (int i = past.done + 1; i <= end; i++)
                if (i % Past::EVERY == 0 || i == prompt)
                    p.due.push_back({i, std::make_shared<Past::Block>(m.shape->mark, lender)});
            part.push_back(std::move(p));
        }
        count();
        if (direct && z.big) {
            z.work = Map();
            for (auto& i : z.arena) i.raw.clear();
        }
        z.big = !direct;
        const size_t N = size_t(n), wide = size_t(P * rank),
                     inputs = size_t(std::max({D, Q, K, P * rank})),
                     floats = N * (size_t(BRANCHES * D) + BRANCHES + wa + wb + wide + size_t(D)) * 4 + 6 * 64,
                     packed = direct ? 0 : (N + R - 1) / R * R * inputs, also = direct ? 0 : N * size_t(D),
                     all = floats + packed + also + spare(N) + 64;
        if (z.work.n < all) z.work = Map(all);
        uint8_t* at = z.work.p;
        const auto take = [&](size_t count) {
            float* o = reinterpret_cast<float*>(at);
            at += (count * 4 + 63) / 64 * 64;
            return o;
        };
        h = take(N * size_t(BRANCHES * D));
        after = take(N * BRANCHES);
        a = take(N * wa);
        b = take(N * wb);
        mid = take(N * wide);
        y = take(N * size_t(D));
        codes = at;
        plain = also ? codes + packed : nullptr;
        extra = codes + packed + also;
        angle.resize(N * 6 * PAIRS);
        const Turn turn(m.store.get(), n);
        pass(cancel);
        for (Part& p : part) {
            Past& past = *p.s->past;
            past.sums = std::move(p.sums);
            past.done += p.count;
            for (const Past::Mark& i : p.due) past.add(i);
        }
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
        Past& past = *s.past;
        Guard guard{{&s}};
        past.token.insert(past.token.end(), ids, ids + count);
        const int end = s.n + count;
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
            Past& past = *s.past;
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
