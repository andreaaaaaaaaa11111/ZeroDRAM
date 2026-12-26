// The forward pass of hybrid models, files of kind 4. engine.cpp includes this once, after decoder.hpp.
//
// The state of a token has four branches. Before every block a small network, the gate, looks at all of them. It says how
// much each number of each branch counts in the input of the block, and how much of the result a branch gets. Most layers
// have a recurrence, see flow.hpp for its memory. The others have an attention, in which a token of a long text reads
// only the groups of four tokens that an index finds. One layer adds what a table knows about the last two and three
// tokens.
#pragma once
#include "branched.hpp"
#include "flow.hpp"
#include "quads.hpp"
#include <numeric>
#ifdef __APPLE__
#include <fcntl.h>
#include <sys/mman.h>
#endif

namespace zd {
namespace {
// What is left of a number in half precision.
inline F rounded(F v) { return vcvt_f32_f16(vcvt_f16_f32(v)); }

inline void save(float16_t* p, F v) { vst1_f16(p, vcvt_f16_f32(v)); }

inline F silu(F v) { return vmulq_f32(v, sigmoid(v)); }

struct Hybrid : Branched {
    static constexpr int UNIT = FlowShape::UNIT, KEEP = FlowShape::KEEP, RING = FlowShape::RING, GRAMS = FlowShape::GRAMS,
                         LONG = FlowShape::LONG, GROUP = FlowShape::GROUP, TAPS = 4,
                         SHEET = 4096; // bytes of a page of the table of n-grams

    // The rows of a session follow each other.
    struct Part {
        zd_session* s;
        int first, count;
        std::vector<Flow::State> state; // the one before these rows, and those that the pass makes, every 32 tokens
        int keep = 0;                   // the position of the one that stays for later prompts, 0: none
    };

    // Tokens whose vectors lie one after the other.
    struct Run {
        int first, count;
    };

    const int K, V, wide; // key and value heads of a recurrence, inputs of its convolution
    std::vector<Part> part;
    std::vector<std::vector<Run>> view; // what a row sees
    std::vector<int> seen4;             // and how many tokens these are
    std::vector<float> angle;           // [n][cos, sin, -sin][32]
    size_t wa = 0, wb = 0, inputs = 0;  // floats of a row of a and b, most inputs of a matrix
    float *a = nullptr, *b = nullptr;   // results of the matrices. b: what recurrence and attention return
    float* size = nullptr;              // [n][4]: 1/rms of the branches

    Hybrid(zd_model& model, Scratch& s)
        : Branched(model, s), K(m.hy.keys), V(m.hy.keys * m.hy.twins), wide((2 * K + V) * UNIT) {
        const auto wider = [&](size_t& w, const Matrix& t) {
            w = std::max(w, size_t(t.t.panels) * R);
            inputs = std::max(inputs, size_t(t.t.k));
        };
        wa = size_t(BRANCHES * D);
        wb = size_t(std::max({V * UNIT, A, m.hy.grams * m.hy.size}));
        for (const HybridLayer& l : m.hybrid)
            for (int i = 0; i < HybridLayerFile::COUNT; i++)
                if (l.m[i].t.panels) wider(i == 7 ? wb : wa, l.m[i]);
        for (const Matrix& t : m.tail.m) wider(wa, t);
    }

    static Flow& flow(const zd_session* s) { return static_cast<Flow&>(*s->past); }
    const FlowPlace& place(int l) const { return static_cast<const FlowShape&>(*m.shape).layer[size_t(l)]; }
    float* first(int r) const { return a + size_t(r) * wa; }
    float* second(int r) const { return b + size_t(r) * wb; }
    const float* turn(int r) const { return angle.data() + size_t(r) * 3 * PAIRS; }

    // Results of a matrix for all rows.
    void multiply(Matrix& t, float* out, size_t stride) {
        if (direct && t.t.grid && t.t.k > 4 * SECTION * 4 && t.t.panels < 2 * z.pool.size()) {
            across(t, out, stride);
            return;
        }
        product(t, 1, [&](int p, Arena& s, int r, int c) {
            times(t, p, s, r, c, 1, 1, out + size_t(r) * stride + p * R, int(stride), false);
        });
    }

    // The same for a few rows and a matrix with many inputs and few results. It has too few panels for the threads, most of
    // which would wait for the last one, so they share its inputs, too. The sums are integers: their order does not matter.
    void across(Matrix& t, float* out, size_t stride) {
        const int T = z.pool.size(), parts = (t.t.k / 4 + SECTION - 1) / SECTION, row = n * R;
        const auto some = [&](int first, int count) {
            const size_t own = size_t(count * row) + R; // the last ones only keep the threads apart
            sums.assign(own * size_t(T), 0);
            z.pool.run(count * parts, [&](int i, int id) {
                int32_t *acc = z.arena[size_t(id)].acc, *to = sums.data() + own * size_t(id) + i / parts * row;
                grid_dot(t.t, first + i / parts, n, few, acc, i % parts, i % parts + 1);
                for (int j = 0; j < row; j += 4) vst1q_s32(to + j, vaddq_s32(vld1q_s32(to + j), vld1q_s32(acc + j)));
            }, true);
            for (int p = 0; p < count; p++) {
                int32_t* acc = sums.data() + p * row;
                for (int i = 1; i < T; i++)
                    for (int j = 0; j < row; j += 4)
                        vst1q_s32(acc + j, vaddq_s32(vld1q_s32(acc + j), vld1q_s32(acc + size_t(i) * own + j)));
                neon_floats(acc, n, t.columns(first + p, nullptr), shift.data(), scale.data(), 1, 1, out + (first + p) * R, stride, false);
            }
        };
        if (!m.feed) {
            some(0, t.t.panels);
            return;
        }
        for (const zd::Part& p : t.part) {
            t.t.base = m.feed->take(p.piece);
            some(p.first, p.last - p.first);
            m.feed->drop(p.piece);
        }
    }
    std::vector<int32_t> sums; // of every thread

    // 1/sqrt(the sum of the squares times by, plus eps).
    float inverse(const float* v, int count, float by) const {
        F s[4];
        for (F& u : s) u = vdupq_n_f32(0);
        for (int i = 0; i < count; i += 16)
            for (int k = 0; k < 4; k++) {
                const F u = vld1q_f32(v + i + 4 * k);
                s[k] = vfmaq_f32(s[k], u, u);
            }
        return 1.f / std::sqrt(vaddvq_f32(merged(s, false)) * by + m.h.eps);
    }

    // ------------------------------------------------------------------------------------------------ gates
    // The branches become the input of the next block, in codes. f(row): the shares of its result are in the columns
    // after the inner numbers.
    void look(const Gate& f, Matrix& down, Matrix& up, bool shared) {
        const int rank = m.hy.rank;
        encode(BRANCHES * D, int(wa), [&](int r, int c, Arena&, Range* v) {
            for (int i = r; i < r + c; i++) {
                F lo[4], hi[4];
                for (int k = 0; k < 4; k++) lo[k] = hi[k] = vdupq_n_f32(0);
                for (int k = 0; k < BRANCHES; k++) {
                    const float* s = state(i) + k * D;
                    float* o = first(i) + k * D;
                    const float q = size[BRANCHES * i + k] = inverse(s, D, 1.f / float(D));
                    const float16_t *n1 = f.n + k * D, *z1 = f.z + k * D;
                    for (int d = 0; d < D; d += 16)
                        UNROLL
                        for (int j = 0; j < 4; j++) {
                            const int e = d + 4 * j;
                            const F t = vsubq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(s + e), q), load(n1 + e)), load(z1 + e));
                            vst1q_f32(o + e, t);
                            lo[j] = vminq_f32(lo[j], t);
                            hi[j] = vmaxq_f32(hi[j], t);
                        }
                }
                for (F& u : lo) u = vnegq_f32(u);
                v[i - r] = {-vmaxvq_f32(merged(lo, true)), vmaxvq_f32(merged(hi, true))};
            }
            return first(r);
        });
        multiply(down, a, wa);
        encode(rank, int(wa), [&](int r, int c, Arena&, Range* v) {
            for (int i = r; i < r + c; i++) {
                float* o = first(i);
                if (shared) {
                    const F s = sigmoid(vld1q_f32(o + rank));
                    vst1q_f32(after + BRANCHES * i, vaddq_f32(s, s));
                }
                for (int d = 0; d < rank; d += 4) vst1q_f32(o + d, silu(vld1q_f32(o + d)));
                v[i - r] = span(o, rank);
            }
            return first(r);
        });
        multiply(up, a, wa);
    }

    // The sum of the branches of a row, with weights of 16 or 32 bits.
    template <class T> void mix(int r, const T* w, const float16_t* less, float* o) const {
        const auto weight = [&](int i) {
            if constexpr (sizeof(T) == 2)
                return load(w + i);
            else
                return vld1q_f32(w + i);
        };
        const float *s = state(r), *u = first(r), *q = size + BRANCHES * r;
        for (int d = 0; d < D; d += 4) {
            F t = vdupq_n_f32(0);
            for (int k = 0; k < BRANCHES; k++) {
                const int i = k * D + d;
                t = vfmaq_f32(t, vmulq_f32(sigmoid(vld1q_f32(u + i)), vmulq_n_f32(vld1q_f32(s + i), q[k])), weight(i));
            }
            vst1q_f32(o + d, less ? vsubq_f32(t, load(less + d)) : t);
        }
    }

    // The input of a block, from the gate before it. keep: the experts need its codes.
    void gate(const Gate& f, Matrix& down, Matrix& up, bool keep) {
        look(f, down, up, true);
        copied = keep && kept();
        encode(D, D, [&](int r, int c, Arena&, Range* v) {
            for (int i = r; i < r + c; i++) {
                float* o = y + size_t(i) * size_t(D);
                mix(i, f.w, f.s, o);
                v[i - r] = span(o, D);
            }
            return y + size_t(r) * size_t(D);
        });
        copied = false;
    }

    // ------------------------------------------------------------------------------------------------ n-grams
    std::vector<int64_t> entry; // [n][grams]: rows of the table
    bool early = false;         // they are known, and the disk is reading them
    std::vector<int64_t> page;  // of the mapped file that rows of the table keep in memory. 0: none
    static constexpr int PAGES = 1024;

    // Bytes of a row, and how many of them a page has.
    int packed() const { return m.hy.size / m.hy.count * m.hy.step / 8; }
    int rows4() const { return (SHEET - 4) / packed(); }

    // The rows for `count` tokens of a conversation from a place on. `then` follows the tokens that it has.
    void list(const Flow& past, int from, int count, const std::vector<int64_t>& then, std::vector<int64_t>& o) {
        o.resize(size_t(count * m.hy.grams));
        z.pool.run((count + R - 1) / R, [&](int i, int) {
            for (int r = i * R; r < std::min((i + 1) * R, count); r++) words(past, from + r, then, &o[size_t(r * m.hy.grams)]);
        });
    }

    // Many tokens: their rows come while the layer before is computed. Few tokens: asks for them when the pass begins, too, but
    // only where the file is mapped although there is a memory limit, see zd_model::distant.
    void announce() {
        early = false;
        if (!m.hy.grams) return;
        if (!direct && m.feed && part.size() == 1) {
            const Part& p = part[0];
            list(flow(p.s), line[size_t(p.first)].pos, p.count, p.s->soon, entry);
            if (!z.errands)
                z.errands = std::make_unique<Errands>(size_t(packed()), [this_ = &m, bytes = packed(), each = rows4()](int64_t row, uint8_t* to) {
                    copy(*this_, row, bytes, each, to);
                });
            if (!z.errands->wanted(entry)) z.errands->want(entry);
            return;
        }
#ifdef __APPLE__
        if (!m.distant.n || !direct) return;
        const HybridFile& f = m.hy;
        const int each = rows4();
        page.resize(PAGES);
        entry.resize(size_t(n * f.grams));
        single([&](int r, Arena&) { words(flow(line[size_t(r)].s), line[size_t(r)].pos, {}, &entry[size_t(r * f.grams)]); });
        for (int64_t row : entry) {
            const int64_t p = (f.gram + row / each * SHEET) / PAGE;
            int64_t& old = page[size_t(uint64_t(p) * 0x9e3779b97f4a7c15u >> 54)];
            if (old == p) continue;
            if (old) msync(m.distant.p + old * PAGE, size_t(PAGE), MS_INVALIDATE);
            radvisory wanted{off_t(p * PAGE), int(PAGE)};
            fcntl(m.feed->fd(), F_RDADVISE, &wanted);
            old = p;
        }
        early = true;
#endif
    }

    // The rows of the table for a token, from the last two or three tokens.
    void words(const Flow& past, int pos, const std::vector<int64_t>& then, int64_t* o) const {
        const HybridFile& f = m.hy;
        const auto token = [&, n = int(past.token.size())](int t) {
            return t < 0 ? f.stop : t < n ? int64_t(past.token[size_t(t)]) : then[size_t(t - n)];
        };
        const int64_t one = token(pos - 1), two = one == f.stop ? f.stop : token(pos - 2);
        uint64_t mixed = uint64_t(token(pos)) * uint64_t(f.factor[0]) ^ uint64_t(one) * uint64_t(f.factor[1]);
        const int64_t* prime = m.at<int64_t>(f.prime);
        for (int g = 0; g < f.grams; g++) {
            if (g == f.grams / 2) mixed ^= uint64_t(two) * uint64_t(f.factor[2]);
            o[g] = int64_t(mixed % uint64_t(prime[2 * g])) + prime[2 * g + 1];
        }
    }

    // The bytes of a row. known: its page is in memory.
    static void copy(const zd_model& m, int64_t row, int bytes, int each, uint8_t* to, bool known = false) {
        alignas(64) uint8_t room[SHEET];
        const int64_t at = m.hy.gram + row / each * SHEET;
        const uint8_t* p = known ? m.distant.p + at : m.sheet(at, room);
        uint32_t sum;
        std::memcpy(&sum, p + SHEET - 4, 4);
        need(crc32c(p, SHEET - 4) == sum, "the table of the weight file is damaged");
        std::memcpy(to, p + row % each * bytes, size_t(bytes));
    }

    // The numbers of a row, a ring of bits. After it its beginning once more.
    void read(const uint8_t* row, float* o) const {
        const HybridFile& f = m.hy;
        const int bytes = packed();
        uint8_t ring[1024 + 4];
        std::memcpy(ring, row, size_t(bytes));
        for (int i = 0; i < 4; i++) ring[bytes + i] = ring[i];
        const float* book = m.at<float>(f.book);
        for (int i = 0; i < f.size / f.count; i++) {
            uint32_t v;
            std::memcpy(&v, ring + i * f.step / 8, 4);
            std::memcpy(o + i * f.count, book + size_t(v >> i * f.step % 8 & ((1u << f.window) - 1)) * size_t(f.count),
                        size_t(f.count) * 4);
        }
    }

    // Adds to the branches what the table knows.
    void lexical(HybridLayer& f) {
        const int many = m.hy.grams;
        if (!direct && m.feed && part.size() == 1) {
            z.pool.run(z.pool.size(), [&](int, int) {
                while (z.errands->help()) {}
            });
            need(z.errands->wait(), "the weight file is damaged or cannot be read");
            single([&](int r, Arena&) {
                for (int i = 0; i < many; i++) read(z.errands->at(size_t(r * many + i)), second(r) + i * m.hy.size);
            });
            // Those of the next pass can come during this one.
            const Part& p = part[0];
            if (const int next = std::min(follow(p), m.batch); next >= R) {
                list(flow(p.s), flow(p.s).done + p.count, next, p.s->soon, entry);
                z.errands->want(entry);
            }
        } else {
            if (!early) {
                entry.resize(size_t(n * many));
                single([&](int r, Arena&) { words(flow(line[size_t(r)].s), line[size_t(r)].pos, {}, &entry[size_t(r * many)]); });
            }
            // A disk answers many small questions at the same time nearly as fast as one.
            z.pool.run(n * many, [&, bytes = packed(), each = rows4()](int i, int) {
                uint8_t row[1024];
                try {
                    copy(m, entry[size_t(i)], bytes, each, row, early);
                    read(row, second(i / many) + i % many * m.hy.size);
                } catch (...) { broken = true; }
            });
            need(!broken, "the weight file is damaged or cannot be read");
        }
        const int size4 = m.hy.grams * m.hy.size;
        encode(size4, int(wb), [&](int r, int c, Arena&, Range* v) {
            for (int i = 0; i < c; i++) v[i] = span(second(r + i), size4);
            return second(r);
        });
        multiply(f.m[0], a, wa);
        // How well the key for a branch fits to it says how much it gets. Then the values have the size 1 for the
        // convolution, in half precision, and take the place of the keys. second: how much a branch gets.
        single([&](int r, Arena&) {
            float *key = first(r), *value = key + BRANCHES * D;
            F all[4];
            for (F& s : all) s = vdupq_n_f32(0);
            for (int d = 0; d < D; d += 16)
                for (int j = 0; j < 4; j++) {
                    const F v = vld1q_f32(value + d + 4 * j);
                    all[j] = vfmaq_f32(all[j], v, v);
                }
            const float square = vaddvq_f32(merged(all, false)) / float(D);
            for (int k = 0; k < BRANCHES; k++, key += D) {
                const float* s = state(r) + k * D;
                const float16_t* g = f.pg + k * D;
                F t[4];
                for (F& u : t) u = vdupq_n_f32(0);
                for (int d = 0; d < D; d += 16)
                    for (int j = 0; j < 4; j++) {
                        const int i = d + 4 * j;
                        t[j] = vfmaq_f32(t[j], vmulq_f32(vld1q_f32(key + i), vld1q_f32(s + i)), load(g + i));
                    }
                const float fit = vaddvq_f32(merged(t, false)) * inverse(key, D, 1.f / float(D)) * inverse(s, D, 1.f / float(D)),
                            share = vgetq_lane_f32(sigmoid(vdupq_n_f32(std::copysign(std::sqrt(std::max(std::fabs(fit), 1e-6f)), fit))), 0),
                            q = share / std::sqrt(share * share * square + m.h.eps);
                second(r)[k] = share;
                for (int d = 0; d < D; d += 4) vst1q_f32(key + d, rounded(vmulq_n_f32(vld1q_f32(value + d), q)));
            }
        });
        constexpr int STEP = 256, FAR = GRAMS / (TAPS - 1);
        const int slices = (D + STEP - 1) / STEP; // of a branch
        z.pool.run(int(part.size()) * BRANCHES * slices, [&](int task, int) {
            const Part& q = part[size_t(task / (BRANCHES * slices))];
            const Flow& past = flow(q.s);
            const int k = task / slices % BRANCHES, first4 = task % slices * STEP, from = k * D + first4,
                      count = std::min(STEP, D - first4), at = line[size_t(q.first)].pos, end = at + q.count;
            float16_t old[GRAMS][STEP];
            for (int i = 0; i < GRAMS; i++) std::copy_n(past.gram(at - GRAMS + i) + from, count, old[i]);
            const auto input = [&](int t, int d) {
                return t < at ? load(old[t - at + GRAMS] + d) : vld1q_f32(first(q.first + t - at) + from + d);
            };
            const auto keep = [&](int t, float16_t* to) {
                for (int d = 0; d < count; d += 4) save(to + from + d, input(t, d));
            };
            for (size_t i = 1; i < q.state.size(); i++)
                for (int j = 0; j < GRAMS; j++) keep(q.state[i].at - GRAMS + j, past.words(q.state[i].p(), j));
            for (int t = std::max(at, end - LONG); t < end; t++) keep(t, past.gram(t));
            for (int t = at; t < end; t++) {
                const int r = q.first + t - at;
                const float *value = first(r) + BRANCHES * D + first4, share = second(r)[k];
                float* s = state(r) + from;
                for (int d = 0; d < count; d += 4) {
                    F v = vdupq_n_f32(0);
                    for (int j = 0; j < TAPS; j++)
                        v = vfmaq_f32(v, input(t - (TAPS - 1 - j) * FAR, d), load(f.pc + j * BRANCHES * D + from + d));
                    vst1q_f32(s + d, vaddq_f32(vfmaq_n_f32(vld1q_f32(s + d), vld1q_f32(value + d), share), silu(v)));
                }
            }
        });
    }

    // ------------------------------------------------------------------------------------------------ recurrence
    // Columns of a row of a: queries [K][128], keys [K][128], values [V][128], gates [V][128], steps and decays [V].
    // One of the first 2 K + V vectors for all rows of a session: a convolution with the last tokens, and its size.
    void flows(const HybridLayer& f, const FlowPlace& p, const Part& q, int g) {
        const Flow& past = flow(q.s);
        const int from = g * UNIT, at = line[size_t(q.first)].pos, end = at + q.count;
        float16_t old[KEEP][UNIT];
        for (int i = 0; i < KEEP; i++) std::memcpy(old[i], past.raw(p, at - KEEP + i) + from, sizeof old[i]);
        const auto input = [&](int t, int d) {
            return t < at ? load(old[t - at + KEEP] + d) : rounded(vld1q_f32(first(q.first + t - at) + from + d));
        };
        const auto keep = [&](int t, float16_t* to) {
            for (int d = 0; d < UNIT; d += 4) save(to + from + d, input(t, d));
        };
        for (size_t i = 1; i < q.state.size(); i++)
            for (int j = 0; j < KEEP; j++) keep(q.state[i].at - KEEP + j, past.last(p, q.state[i].p(), j));
        for (int t = std::max(at, end - RING); t < end; t++) keep(t, past.raw(p, t));
        for (int t = end - 1; t >= at; t--) { // the inputs of earlier tokens are still there
            float* o = first(q.first + t - at) + from;
            for (int d = 0; d < UNIT; d += 4) {
                F v = vmulq_f32(input(t - KEEP, d), load(f.conv + from + d));
                for (int j = 1; j < TAPS; j++) v = vfmaq_f32(v, input(t - KEEP + j, d), load(f.conv + j * wide + from + d));
                vst1q_f32(o + d, silu(v));
            }
            if (g >= 2 * K) continue;
            const F s = vdupq_n_f32(inverse(o, UNIT, 1) * (g < K ? root8 : 1.f));
            for (int d = 0; d < UNIT; d += 4) {
                const F v = vmulq_f32(vld1q_f32(o + d), s);
                vst1q_f32(o + d, g < K ? v : rounded(v));
            }
        }
    }

    static constexpr float root8 = 0.08838834764831845f; // 1/sqrt(128)

    // The products of two vectors with one in half precision.
    static void both(const float* x, const float* y, const float16_t* v, float& s, float& t) {
        F u[4], w[4];
        for (int k = 0; k < 4; k++) u[k] = w[k] = vdupq_n_f32(0);
        for (int i = 0; i < UNIT; i += 16)
            UNROLL
            for (int k = 0; k < 4; k++) {
                const F e = load(v + i + 4 * k);
                u[k] = vfmaq_f32(u[k], e, vld1q_f32(x + i + 4 * k));
                w[k] = vfmaq_f32(w[k], e, vld1q_f32(y + i + 4 * k));
            }
        s = vaddvq_f32(merged(u, false));
        t = vaddvq_f32(merged(w, false));
    }

    // exp of the differences between the last of count sums and the others.
    static void fading(const float* sum, float now, int count, float* o) {
        for (int i = 0; i < count; i += 4)
            vst1q_f32(o + i, power(vmulq_n_f32(vsubq_f32(vdupq_n_f32(now), vld1q_f32(sum + i)), LOG2E)));
    }

    static float exponential(float v) { return vgetq_lane_f32(power(vdupq_n_f32(v * LOG2E)), 0); }

    // Single precision for a few vectors.
    static void wider(const float16_t* v, int count, float* o) {
        for (int d = 0; d < count; d += 16)
            for (int j = 0; j < 4; j++) vst1q_f32(o + d + 4 * j, load(v + d + 4 * j));
    }

    // See Isa::state and Isa::renew.
    static void state4(const float* s, const float* x, int columns, float* o) {
        for (int from = 0; from < columns; from += 4)
            for (int d = 0; d < UNIT; d += 16) {
                F v[4][4];
                for (auto& u : v)
                    for (F& w : u) w = vdupq_n_f32(0);
                for (int i = 0; i < UNIT; i++) {
                    const float *a = s + i * UNIT + d, *b = x + i * 2 * R + from;
                    UNROLL
                    for (int j = 0; j < 4; j++) {
                        const F w = vld1q_f32(a + 4 * j);
                        UNROLL
                        for (int c = 0; c < 4; c++) v[c][j] = vfmaq_n_f32(v[c][j], w, b[c]);
                    }
                }
                for (int c = 0; c < std::min(4, columns - from); c++)
                    for (int j = 0; j < 4; j++) vst1q_f32(o + (from + c) * UNIT + d + 4 * j, v[c][j]);
            }
    }

    static void renew4(float* v, const float* key, const float* x) {
        for (int i = 0; i < UNIT; i++, v += UNIT)
            for (int d = 0; d < UNIT; d += 32) {
                F s[8];
                for (int j = 0; j < 8; j++) s[j] = vld1q_f32(v + d + 4 * j);
                for (int p = 0; p < R; p++) {
                    const F k = vdupq_n_f32(key[p * UNIT + i]);
                    UNROLL
                    for (int j = 0; j < 8; j++) s[j] = vfmaq_f32(s[j], vld1q_f32(x + p * UNIT + d + 4 * j), k);
                }
                for (int j = 0; j < 8; j++) vst1q_f32(v + d + 4 * j, s[j]);
            }
    }

    // Working space for the states of a key head.
    struct Book {
        float state[UNIT * UNIT];      // of a value head
        float turned[UNIT * 2 * R];    // the keys and queries of some rows, side by side
        float found[2 * R * UNIT];     // what the state has for them
        float key[R * UNIT], news[R * UNIT];
    };

    // The state 32 tokens later: what is left of it, and the products of their keys and new values.
    void fold(const float16_t* s, const float16_t* near, const float16_t* news, const float* sum, float16_t* to, Book& o) const {
        float left[R];
        fading(sum, sum[R - 1], R, left);
        const float all = exponential(sum[R - 1]);
        wider(near, R * UNIT, o.key);
        for (int p = 0; p < R; p++)
            for (int d = 0; d < UNIT; d += 4) vst1q_f32(o.news + p * UNIT + d, vmulq_n_f32(load(news + p * UNIT + d), left[p]));
        for (int d = 0; d < UNIT * UNIT; d += 4) vst1q_f32(o.state + d, vmulq_n_f32(load(s + d), all));
        (m.isa->renew ? m.isa->renew : renew4)(o.state, o.key, o.news);
        for (int d = 0; d < UNIT * UNIT; d += 4) save(to + d, vld1q_f32(o.state + d));
    }

    // A key head with its value heads, for all rows of a session. Those between two states ask the same one, together, and then
    // look one after the other at what the tokens since then have added.
    void recur(const HybridLayer& f, const FlowPlace& p, const Part& q, int j) {
        thread_local std::unique_ptr<Book> own;
        if (!own) own = std::make_unique<Book>();
        Book& o = *own;
        const Flow& past = flow(q.s);
        const int twins = m.hy.twins;
        float16_t* near = past.near(p, j);
        size_t now = 0; // the state in use
        for (int r = q.first, next; r < q.first + q.count; r = next) {
            const int pos = line[size_t(r)].pos;
            if (pos == q.state[now].at + R) {
                for (int h = j * twins; h < (j + 1) * twins; h++)
                    fold(Flow::matrix(p, q.state[now].p(), h), near, past.news(p, h), past.sums(p, h),
                         Flow::matrix(p, q.state[now + 1].p(), h), o);
                now++;
            }
            const int from = pos % R, count = std::min(R - from, q.first + q.count - r);
            next = r + count;
            const auto ask = [&](int i) { return first(r + i) + j * UNIT; };
            const auto key = [&](int i) { return first(r + i) + (K + j) * UNIT; };
            for (int i = 0; i < count; i++)
                for (int d = 0; d < UNIT; d += 4) save(near + (from + i) * UNIT + d, vld1q_f32(key(i) + d));
            float kk[R][R], qk[R][R];
            for (int i = 0; i < count; i++)
                for (int t = 0; t <= from + i; t++) both(key(i), ask(i), near + t * UNIT, kk[i][t], qk[i][t]);
            const bool old = q.state[now].at;
            if (old)
                for (int i = 0; i < count; i++) {
                    const float *k = key(i), *v = ask(i);
                    for (int d = 0; d < UNIT; d++) {
                        o.turned[d * 2 * R + 2 * i] = k[d];
                        o.turned[d * 2 * R + 2 * i + 1] = v[d];
                    }
                }
            for (int h = j * twins; h < (j + 1) * twins; h++) {
                if (old) {
                    wider(Flow::matrix(p, q.state[now].p(), h), UNIT * UNIT, o.state);
                    (m.isa->state && count > 3 ? m.isa->state : state4)(o.state, o.turned, 2 * count, o.found);
                }
                float* sum = past.sums(p, h);
                float16_t* news = past.news(p, h);
                for (int i = 0; i < count; i++) {
                    const int u = from + i;
                    const float *in = first(r + i), *step = in + wide + V * UNIT, *decay = step + (V + R - 1) / R * R,
                                *value = in + (2 * K + h) * UNIT;
                    float left[R], more[R], out[UNIT];
                    const float g = float(f.rate[h]) * vgetq_lane_f32(softplus(vdupq_n_f32(decay[h])), 0),
                                beta = vgetq_lane_f32(sigmoid(vdupq_n_f32(step[h])), 0);
                    sum[u] = u ? sum[u - 1] + g : g;
                    const float all = exponential(sum[u]);
                    fading(sum, sum[u], u, left);
                    for (int t = 0; t < u; t++) {
                        more[t] = qk[i][t] * left[t];
                        left[t] *= kk[i][t];
                    }
                    const float *had = o.found + 2 * i * UNIT, *gave = had + UNIT; // what the state has for the key and the query
                    for (int d = 0; d < UNIT; d += 32) {
                        F x[8], v[8];
                        for (int c = 0; c < 8; c++) {
                            x[c] = old ? vmulq_n_f32(vld1q_f32(had + d + 4 * c), all) : vdupq_n_f32(0);
                            v[c] = old ? vmulq_n_f32(vld1q_f32(gave + d + 4 * c), all) : vdupq_n_f32(0);
                        }
                        for (int t = 0; t < u; t++) {
                            const float16_t* e = news + t * UNIT + d;
                            const F k = vdupq_n_f32(left[t]), a1 = vdupq_n_f32(more[t]);
                            UNROLL
                            for (int c = 0; c < 8; c++) {
                                const F w = load(e + 4 * c);
                                x[c] = vfmaq_f32(x[c], w, k);
                                v[c] = vfmaq_f32(v[c], w, a1);
                            }
                        }
                        for (int c = 0; c < 8; c++) {
                            const F w = rounded(vmulq_n_f32(vsubq_f32(vld1q_f32(value + d + 4 * c), x[c]), beta));
                            save(news + u * UNIT + d + 4 * c, w);
                            vst1q_f32(out + d + 4 * c, vfmaq_n_f32(v[c], w, qk[i][u]));
                        }
                    }
                    gated(out, in + wide + h * UNIT, f, h * UNIT, UNIT, inverse(out, UNIT, 1.f / float(UNIT)),
                          second(r + i) + h * UNIT);
                }
            }
        }
    }

    // The inputs of matrix 4: x times by, times the sigmoid of the gates, scaled and moved.
    static void gated(const float* x, const float* g, const HybridLayer& f, int from, int count, float by, float* o) {
        const float16_t *ao = f.ao + from, *zo = f.zo + from;
        for (int d = 0; d < count; d += 4)
            vst1q_f32(o + d, vsubq_f32(vmulq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(x + d), by), sigmoid(vld1q_f32(g + d))), load(ao + d)),
                                       load(zo + d)));
    }

    void recurrence(int l) {
        const HybridLayer& f = m.hybrid[size_t(l)];
        const FlowPlace& p = place(l);
        const int units = 2 * K + V, P = int(part.size());
        z.pool.run(P * units, [&](int i, int) { flows(f, p, part[size_t(i / units)], i % units); });
        z.pool.run(P * K, [&](int i, int) { recur(f, p, part[size_t(i / K)], i % K); });
    }

    // ------------------------------------------------------------------------------------------------ attention
    // Columns of a row of a: queries [H][hd], keys and values [G][hd], gates [H][hd], queries of the index [asks][128] and its
    // key. A vector for the records: x/rms(x)*w, whose first 64 numbers are turned.
    float vector(const float* x, const float16_t* w, const float* t, int size4, int8_t* to) const {
        float o[512];
        unit(x, w, o, size4, m.h.eps);
        rope(o, o, t, t + PAIRS, 16, 2 * PAIRS);
        return narrow(o, size4, to);
    }

    // Keys and values of the new tokens, and the keys of the groups that they complete.
    void remember(int l) {
        const HybridLayer& f = m.hybrid[size_t(l)];
        const FlowPlace& p = place(l);
        const int index = (2 * A + 2 * G * hd) + m.hy.asks * UNIT;
        for (const Part& q : part) {
            const Flow& past = flow(q.s);
            const int at = line[size_t(q.first)].pos, end = at + q.count;
            const auto token = [&](int pos) {
                const int r = q.first + pos - at, i = pos % R;
                const float* x = first(r) + A;
                int8_t code[512];
                for (int g = 0; g < G; g++) {
                    const Bytes k = past.keys(p, pos / R, g), v = past.values(p, pos / R, g);
                    k.scale[i] = vector(x + g * hd, f.nk + g * hd, turn(r), hd, code);
                    place_key(code, hd, k.row(i / GROUP * GROUP), i % GROUP);
                    v.scale[i] = narrow(x + (G + g) * hd, hd, code);
                    place_value(code, hd, v.row(i / GROUP * GROUP), i % GROUP);
                }
                if (pos % GROUP != GROUP - 1) return;
                float mean[UNIT], t[3 * PAIRS];
                for (int d = 0; d < UNIT; d += 4) {
                    F v = vdupq_n_f32(0);
                    for (int j = pos - GROUP + 1; j <= pos; j++)
                        v = vaddq_f32(v, j < at ? load(past.raw(p, j) + d) : rounded(vld1q_f32(first(q.first + j - at) + index + d)));
                    vst1q_f32(mean + d, vmulq_n_f32(v, 1.f / float(GROUP)));
                }
                turned(m.at<float>(m.h.cos), m.at<float>(m.h.sin), pos - GROUP + 1, t);
                const Bytes k = past.index(p, pos / R);
                k.scale[i / GROUP] = vector(mean, f.ik, t, UNIT, k.row(i / GROUP));
            };
            z.pool.run((end + GROUP - 1) / GROUP - at / GROUP, [&](int i, int) {
                for (int j = at / GROUP + i, pos = std::max(at, j * GROUP); pos < std::min(end, (j + 1) * GROUP); pos++) token(pos);
            });
            for (int t = std::max(at, end - RING); t < end; t++)
                for (int d = 0; d < UNIT; d += 4) save(past.raw(p, t) + d, vld1q_f32(first(q.first + t - at) + index + d));
        }
    }

    // What every row sees: all tokens, or the groups with the best scores and the tokens after the last group.
    void choose_groups(int l) {
        const HybridLayer& f = m.hybrid[size_t(l)];
        const FlowPlace& p = place(l);
        const int asks = m.hy.asks, reach = m.hy.reach;
        view.resize(size_t(n));
        seen4.resize(size_t(n));
        single([&](int r, Arena&) {
            const Line& q = line[size_t(r)];
            std::vector<Run>& o = view[size_t(r)];
            o.clear();
            const auto see = [&](int from, int count) {
                if (!o.empty() && o.back().first + o.back().count == from && from % R)
                    o.back().count += count;
                else
                    o.push_back({from, count});
            };
            const int all = (q.pos + 1) / GROUP;
            if (all <= reach) {
                for (int t = 0; t <= q.pos; t += R) see(t, std::min(R, q.pos + 1 - t));
                seen4[size_t(r)] = q.pos + 1;
                return;
            }
            thread_local std::vector<float> score;
            thread_local std::vector<int> best;
            thread_local std::vector<int8_t> code;
            score.assign(size_t(all), 0.f);
            code.resize(size_t(UNIT));
            const Flow& past = flow(q.s);
            const float* t = turn(r);
            for (int j = 0; j < asks; j++) {
                float v[UNIT];
                unit(first(r) + 2 * A + 2 * G * hd + j * UNIT, f.iq, v, UNIT, m.h.eps);
                rope(v, v, t, t + PAIRS, 16, 2 * PAIRS);
                const float own = narrow(v, UNIT, code.data());
                for (int g = 0; g < all;) {
                    const Bytes x = past.index(p, g * GROUP / R);
                    for (int i = 0; i < R / GROUP && g < all; i++, g++)
                        if (const int32_t s = dot(code.data(), x.row(i), UNIT); s > 0) score[size_t(g)] += float(s) * (own * x.scale[i]);
                }
            }
            best.resize(size_t(all));
            std::iota(best.begin(), best.end(), 0);
            const auto good = best.begin() + reach;
            std::nth_element(best.begin(), good, best.end(), [&](int u, int v) {
                return score[size_t(u)] != score[size_t(v)] ? score[size_t(u)] > score[size_t(v)] : u < v;
            });
            std::sort(best.begin(), good);
            for (auto i = best.begin(); i < good; ++i) see(*i * GROUP, GROUP);
            const int tail = all * GROUP;
            if (tail <= q.pos) see(tail, q.pos + 1 - tail);
            seen4[size_t(r)] = reach * GROUP + q.pos + 1 - tail;
        });
    }

    // Some heads of a row that have the same keys and values.
    void heads(const HybridLayer& f, const FlowPlace& p, int r, int from, int to) {
        struct Room {
            std::vector<const int8_t*> key, value, some;
            std::vector<float> unit, scale, score;
            std::vector<int32_t> w;
            std::vector<QuadWeights> weight;
        };
        thread_local Room o;
        const Flow& past = flow(line[size_t(r)].s);
        const int g = from / group, many = to - from;
        const size_t count = size_t(seen4[size_t(r)]), groups = (count + GROUP - 1) / GROUP, four = groups * GROUP;
        o.key.resize(groups);
        o.value.resize(groups);
        o.unit.resize(four);
        o.scale.resize(four);
        size_t i = 0;
        for (const Run& u : view[size_t(r)]) {
            const Bytes k = past.keys(p, u.first / R, g), v = past.values(p, u.first / R, g);
            for (int t = u.first % R, e = t + u.count; t < e; t += GROUP, i++) {
                o.key[i] = k.row(t);
                o.value[i] = v.row(t);
                std::copy_n(k.scale + t, GROUP, &o.unit[i * GROUP]);
                std::copy_n(v.scale + t, GROUP, &o.scale[i * GROUP]);
            }
        }
        std::fill(o.scale.begin() + ptrdiff_t(count), o.scale.end(), 0.f);
        float q[512], own[8];
        int8_t code[8 * 512];
        for (int j = 0; j < many; j++) {
            unit(first(r) + (from + j) * hd, f.nq + g * hd, q, hd, m.h.eps);
            rope(q, q, turn(r), turn(r) + PAIRS, 16, 2 * PAIRS);
            own[j] = narrow(q, hd, code + j * hd) * root;
        }
        o.score.resize(size_t(many) * four);
        F top[8];
        for (F& v : top) v = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        for (i = 0; i < groups; i++) {
            int32_t sum[8 * GROUP];
            quad_scores(o.key[i], code, many, hd, sum);
            const F u = vld1q_f32(&o.unit[i * GROUP]);
            for (int j = 0; j < many; j++) {
                const F v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sum + j * GROUP)), vmulq_n_f32(u, own[j]));
                vst1q_f32(&o.score[size_t(j) * four + i * GROUP], v);
                if (i + 1 < groups || count == four) top[j] = vmaxq_f32(top[j], v);
            }
        }
        o.w.resize(four);
        o.weight.clear();
        o.some.clear();
        int32_t sum[8 * 512];
        size_t part4[9] = {};
        float by[8];
        std::fill_n(sum, many * hd, 0);
        for (int j = 0; j < many; j++) {
            float* v = &o.score[size_t(j) * four];
            float most = vmaxvq_f32(top[j]);
            for (size_t t = count / GROUP * GROUP; t < count; t++) most = std::max(most, v[t]);
            by[j] = shares(v, o.scale.data(), count, most, 0, o.w.data());
            for (i = 0; i < groups; i++) {
                const int32_t* w = &o.w[i * GROUP];
                if (!(w[0] | w[1] | w[2] | w[3])) continue;
                o.weight.emplace_back(w);
                o.some.push_back(o.value[i]);
                for (int t = 0; t < GROUP; t++)
                    if (const int32_t more = QuadWeights::rest(w[t]))
                        for (int d = 0; d < hd; d++) sum[j * hd + d] += more * o.value[i][value_place(d, t)];
            }
            part4[j + 1] = o.some.size();
        }
        // The same numbers of all heads one after the other: their values are in the fastest memory then.
        for (int d = 0; d < hd; d += 32)
            for (int j = 0; j < many; j++) {
                int32_t some[32];
                quad_sums(o.some.data() + part4[j], o.weight.data() + part4[j], int(part4[j + 1] - part4[j]), d, some);
                for (int k = 0; k < 32; k++) sum[j * hd + d + k] += some[k];
            }
        for (int j = 0; j < many; j++) {
            const int h4 = from + j;
            for (int d = 0; d < hd; d += 4) vst1q_f32(q + d, vcvtq_f32_s32(vld1q_s32(sum + j * hd + d)));
            gated(q, first(r) + A + 2 * G * hd + h4 * hd, f, h4 * hd, hd, by[j], second(r) + h4 * hd);
        }
    }

    void attend(int l) {
        const HybridLayer& f = m.hybrid[size_t(l)];
        const FlowPlace& p = place(l);
        choose_groups(l);
        int most = 8; // heads with the same keys
        while (group % most) most /= 2;
        const int step = n < 4 && most > 4 ? 4 : most, parts = H / step;
        z.pool.run(n * parts, [&](int i, int) { heads(f, p, i / parts, i % parts * step, (i % parts + 1) * step); });
    }

    // ------------------------------------------------------------------------------------------------ experts
    std::vector<int> guess;           // of all rows
    std::vector<float> sure, much;    // how sure they are, see Foresight, and their shares
    std::vector<float> chance, heavy; // the largest ones of every expert of a layer
    std::vector<float> forecast;      // [layers][n][..]: scores of the experts, then the inputs of the routers
    bool foretold = false;

    // What foresee() knows of a layer: how much every number of the branches counts on average.
    float* through(int l) const { return reinterpret_cast<float*>(m.ways.p) + size_t(l) * size_t(BRANCHES * D); }

    // The input of the router of a layer as far as it is known now. The gate in between would take too long: here every number
    // of a branch counts as much as in the last tokens.
    void near4(int l, int r, float* v) const {
        const float *w = through(l), *u = state(r);
        const float16_t* s = m.hybrid[size_t(l)].gate[1].s;
        float by[BRANCHES];
        for (int k = 0; k < BRANCHES; k++) by[k] = inverse(u + k * D, D, 1.f / float(D));
        for (int d = 0; d < D; d += 4) {
            F t = vnegq_f32(load(s + d));
            for (int k = 0; k < BRANCHES; k++)
                t = vfmaq_f32(t, vmulq_n_f32(vld1q_f32(u + k * D + d), by[k]), vld1q_f32(w + k * D + d));
            vst1q_f32(v + d, t);
        }
    }

    // Asks for the experts that this layer and the next ones will probably take, before the older tokens are looked at. See
    // Foresight for how sure that is.
    void foresee(int l) {
        foretold = m.store && m.ways.n && m.store->scarce();
        if (!foretold) return;
        static constexpr float LIMIT[Foresight::FAR] = {.5f, 1, 1}; // one that is less sure is not read. Measured
        const int E = int(m.h.experts), N = E + 1, T = slots, layers = direct ? std::min(int(m.h.layers) - l, Foresight::FAR) : 1;
        guess.resize(size_t(layers * n * T));
        sure.resize(guess.size());
        much.resize(guess.size());
        // score receives the mean error, too.
        const auto best = [&](int i, int r, float* score) {
            const int t = l + i;
            const float* miss = m.foresight.missed(t, i);
            for (int e = 0; e < E; e += 4) vst1q_f32(score + e, vaddq_f32(vld1q_f32(score + e), vld1q_f32(miss + e)));
            if (r == n - 1) m.foresight.tell(t, i, score);
            const size_t to = size_t((i * n + r) * T);
            int* pick = &guess[to];
            float share[33];
            const uint8_t* gone = m.without(t);
            const auto decide = [&](const float* by) {
                choose(by, 1, gone, pick, share, score);
                float next = -1e30f;
                for (int e = 0, k = 0; e < E; e++) {
                    while (k < T - 1 && (pick[k] < 0 || pick[k] < e)) k++;
                    if (!(k < T - 1 && pick[k] == e) && !(gone && gone[e])) next = std::max(next, by[e]);
                }
                for (int k = 0; k < T - 1; k++) {
                    if (pick[k] < 0) continue;
                    const float above = m.skip > 0 ? std::log(share[k] / m.skip) : 1e30f; // its share must be large enough, too
                    sure[to + size_t(k)] = m.foresight.sure(t, i, std::min(by[pick[k]] - next, above));
                    much[to + size_t(k)] = share[k];
                }
            };
            decide(score);
            if (loose) Decoder::prefer(score, t * N, pick, false, decide);
            pick[T - 1] = -1;
        };
        if (direct) {
            // First the inputs of every layer. The panels of its router wait for them, and who computes the last one decides.
            struct Early {
                std::atomic<int> ready{0}, left{0};
                Row row[FEW];
                float unit[FEW];
            } early4[Foresight::FAR];
            constexpr size_t WIDE = 1024 + R;
            const int P = m.hybrid[size_t(l)].m[7].t.panels;
            forecast.resize(size_t(layers * n) * (WIDE + size_t(D) * 3 / 4));
            float* const score = forecast.data();
            for (int i = 0; i < layers; i++) early4[i].left = P;
            z.pool.run(layers * (1 + P), [&](int task, int id) {
                Arena& s = z.arena[size_t(id)];
                if (task < layers) {
                    Early& e = early4[task];
                    for (int j = 0; j < n; j++) {
                        uint8_t* code = reinterpret_cast<uint8_t*>(score + size_t(layers * n) * WIDE) + size_t((task * n + j) * 3 * D);
                        near4(l + task, j, s.row);
                        const Quant q = quant(span(s.row, D));
                        zd::encode<false>(s.row, code, size_t(D), q);
                        e.row[j] = halve(code, D, q.zero, code, reinterpret_cast<int8_t*>(code + D), reinterpret_cast<int32_t*>(code + 2 * D));
                        e.unit[j] = q.scale;
                    }
                    e.ready.store(1, std::memory_order_release);
                    e.ready.notify_all();
                    return;
                }
                const int i = (task - layers) / P, p = (task - layers) % P;
                Early& e = early4[i];
                for (Moment moment; !e.ready.load(std::memory_order_acquire);)
                    if (!moment.over())
                        doze(e.ready, 0);
                    else
                        e.ready.wait(0, std::memory_order_acquire);
                const Matrix& router = m.hybrid[size_t(l + i)].m[7]; // these weights stay in memory
                Tree t = router.t;
                for (const zd::Part& o : router.part)
                    if (p >= o.first && p < o.last) t.base = m.feed->kept(o.piece);
                const Side* side = reinterpret_cast<const Side*>(t.base + router.start(p));
                const int32_t no[FEW] = {};
                float* const to = score + size_t(i * n) * WIDE;
                tree_dot(t, p, n, e.row, s.acc);
                neon_floats(s.acc, n, {nullptr, side->scale, side->bias, router.unit, router.base}, no, e.unit, 1, 1, to + p * R, WIDE, false);
                if (e.left.fetch_sub(1, std::memory_order_acq_rel) == 1)
                    for (int j = 0; j < n; j++) best(i, j, to + size_t(j) * WIDE);
            });
        } else {
            encode(D, D, [&](int first4, int c, Arena&, Range* v) {
                for (int i = 0; i < c; i++) {
                    float* o = y + size_t(first4 + i) * size_t(D);
                    near4(l, first4 + i, o);
                    v[i] = span(o, D);
                }
                return y + size_t(first4) * size_t(D);
            });
            Matrix router = m.hybrid[size_t(l)].m[7];
            for (const zd::Part& o : router.part) {
                router.t.base = m.feed->kept(o.piece);
                z.pool.run(o.last - o.first, [&](int q, int id) {
                    Arena& s = z.arena[size_t(id)];
                    const int p = o.first + q;
                    s.unfold(router.t, p);
                    for (int j = 0; j < n; j += CHUNKS) times(router, p, s, j, std::min(CHUNKS, n - j), 1, 1, second(j) + p * R, int(wb), false);
                });
            }
            single([&](int j, Arena&) { best(0, j, second(j)); });
        }
        order.clear();
        vague.clear();
        for (int i = 0; i < layers; i++) {
            chance.assign(size_t(N), -1);
            heavy.assign(size_t(N), 0);
            for (size_t j = size_t(i * n * T); j < size_t((i + 1) * n * T); j++)
                if (const int e = guess[j]; e >= 0) {
                    chance[size_t(e)] = std::max(chance[size_t(e)], std::max(sure[j], 0.f));
                    heavy[size_t(e)] = std::max(heavy[size_t(e)], much[j]);
                }
            chance[size_t(E)] = 1e30f; // all tokens use it
            heavy[size_t(E)] = 1;
            const size_t from = order.size();
            order.push_back((l + i) * N + E);
            for (int e = 0; e < E; e++)
                if (chance[size_t(e)] >= 0) order.push_back((l + i) * N + e);
            std::sort(order.begin() + ptrdiff_t(from) + 1, order.end(), [&](int u, int v) {
                const float s = chance[size_t(u % N)], t = chance[size_t(v % N)];
                return s != t ? s > t : u < v;
            });
            for (size_t j = from; j < order.size(); j++) {
                const size_t e = size_t(order[j] % N);
                vague.push_back(uint8_t((heavy[e] < faint ? 1 : 0) | (chance[e] < LIMIT[i] ? 2 : 0)));
            }
        }
        m.store->foresee(order.data(), int(order.size()), vague.data());
    }

    // What the gate before the experts has let through for the last row, for foresee().
    void notice(int l) {
        if (!m.ways.n) return;
        const float* u = first(n - 1);
        const float16_t* w = m.hybrid[size_t(l)].gate[1].w;
        float* const o = through(l);
        for (int d = 0; d < BRANCHES * D; d += 4) {
            const F v = vld1q_f32(o + d);
            vst1q_f32(o + d, vfmaq_n_f32(v, vsubq_f32(vmulq_f32(sigmoid(vld1q_f32(u + d)), load(w + d)), v), 1.f / 16));
        }
    }

    void experts(int l) {
        HybridLayer& f = m.hybrid[size_t(l)];
        const int E = int(m.h.experts), T = slots;
        gate(f.gate[1], f.m[5], f.m[6], true);
        notice(l);
        int* pick = reinterpret_cast<int*>(extra);
        float* share = reinterpret_cast<float*>(pick + n * T);
        multiply(f.m[7], b, wb);
        if (foretold) m.foresight.learn(l, second(n - 1));
        single([&](int r, Arena&) {
            const float* score = second(r);
            choose(score, 1, m.without(l), pick + r * T, share + r * T);
            if (loose) prefer(score, m.without(l), l * (E + 1), pick + r * T, share + r * T, true);
            pick[r * T + T - 1] = E; // the one that all tokens use
            share[r * T + T - 1] = vgetq_lane_f32(sigmoid(vdupq_n_f32(score[E])), 0);
            std::fill_n(y + size_t(r) * size_t(D), D, 0.f);
        });
        x = y;
        mixture(l, E + 1, pick, share, reinterpret_cast<uint8_t*>(share + n * T));
        m.store->sure(!broken);
        join();
    }

    // ------------------------------------------------------------------------------------------------ a pass
    // Nothing follows the last layer: only rows with a result go on.
    void results() {
        size_t k = 0;
        for (size_t r = 0; r < line.size(); r++)
            if (line[r].hidden) {
                if (k < r) {
                    line[k] = line[r];
                    std::memcpy(state(int(k)), state(int(r)), size_t(BRANCHES * D) * 4);
                    std::memcpy(after + BRANCHES * k, after + BRANCHES * r, BRANCHES * 4);
                    std::memcpy(first(int(k)), first(int(r)), wa * 4);
                    std::memcpy(second(int(k)), second(int(r)), wb * 4);
                    std::copy_n(&angle[r * 3 * PAIRS], 3 * PAIRS, &angle[k * 3 * PAIRS]);
                }
                k++;
            }
        line.resize(k);
        count();
    }

    void memory(int l, bool last) {
        HybridLayer& f = m.hybrid[size_t(l)];
        if (f.m[0].t.panels) lexical(f);
        foresee(l);
        gate(f.gate[0], f.m[1], f.m[2], false);
        multiply(f.m[3], a, wa);
        if (f.looks)
            remember(l);
        else
            recurrence(l);
        if (last) results();
        if (!n) return;
        if (f.looks) attend(l);
        const int wide4 = f.looks ? A : V * UNIT;
        encode(wide4, int(wb), [&](int r, int c, Arena&, Range* v) {
            for (int i = 0; i < c; i++) v[i] = span(second(r + i), wide4);
            return second(r);
        });
        multiply(f.m[4], y, size_t(D));
        join();
    }

    void pass(const int32_t* cancel) {
        loose = m.prefer > 0 && direct;
        faint = direct ? m.rough : 0;
        const int L = int(m.h.layers);
        if (m.feed) m.feed->start(0);
        announce();
        begin();
        single([&](int r, Arena&) {
            turned(m.at<float>(m.h.cos), m.at<float>(m.h.sin), line[size_t(r)].pos, &angle[size_t(r) * 3 * PAIRS]);
        });
        for (int l = 0; l < L; l++) {
            need(!(cancel && __atomic_load_n(cancel, __ATOMIC_RELAXED)), "cancelled");
            need(l != 1 || !m.fault.exchange(false, std::memory_order_relaxed), "interrupted");
            memory(l, l + 1 == L);
            if (!n) return;
            experts(l);
        }
        look(m.tail.g, m.tail.m[0], m.tail.m[1], false);
        single([&](int r, Arena&) { mix(r, m.at<float>(m.h.norm), nullptr, line[size_t(r)].hidden); });
    }

    // So many tokens are known that follow after this pass.
    int follow(const Part& p) const {
        const Flow& past = flow(p.s);
        return int(past.token.size()) - past.done - p.count + int(p.s->soon.size());
    }

    void go(const int32_t* cancel) override {
        part.clear();
        Store* const lender = m.feed ? m.store.get() : nullptr;
        const auto block = [&] { return std::make_shared<Block>(static_cast<const FlowShape&>(*m.shape).state, lender); };
        for (int r = 0, e; r < int(line.size()); r = e) {
            zd_session* s = line[size_t(r)].s;
            for (e = r + 1; e < int(line.size()) && line[size_t(e)].s == s;) e++;
            Flow& past = flow(s);
            need(line[size_t(r)].pos == past.done, "unexpected position");
            const int count = e - r, end = past.done + count;
            past.ready(end, lender);
            Part p{s, r, count, {past.state}, 0};
            // The states that this pass makes. A text keeps one that is some tokens before its end: later ones often
            // differ there. Guesses, which want the results of all rows, keep none.
            const bool tries = count > 1 && line[size_t(r)].hidden;
            if (goal > past.done + 1 || (count > 1 && !tries)) p.keep = std::max(0, std::max(goal, end) - RING) / R * R;
            if (p.keep > past.state.at && p.keep < end) past.shrink();
            Shared to;
            for (int f = past.state.at + R; f < end; f += R) {
                if ((count == 1 || (tries && f <= past.done + 1)) && past.state.data.use_count() == 2) // only the session and p have it
                    to = past.state.data;
                else if (!to || p.state.back().at == p.keep)
                    to = block();
                p.state.push_back({f, to});
            }
            part.push_back(std::move(p));
        }
        count();
        borrow(m, z, n, direct);
        const size_t N = size_t(n), floats = N * (size_t(BRANCHES * D) + 2 * BRANCHES + wa + wb + size_t(D)) * 4 + 6 * 64,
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
        size = take(N * BRANCHES);
        a = take(N * wa);
        b = take(N * wb);
        y = take(N * size_t(D));
        codes = at;
        plain = also ? codes + packed : nullptr;
        extra = codes + packed + also;
        shelf = b;
        shelves = N * wb / size_t(D);
        angle.resize(N * 3 * PAIRS);
        const Turn turn(m.store.get(), n, part.size() == 1 && follow(part[0]) > 0);
        for (const Part& p : part) {
            Flow& past = flow(p.s);
            // What cannot be used any more if this pass fails.
            past.lost = p.state.size() > 1 && p.state[1].data == p.state[0].data ? Flow::ALL
                        : p.state.size() > 1 || p.count > RING - KEEP           ? Flow::OPEN
                                                                                : Flow::WHOLE;
        }
        pass(cancel);
        for (Part& p : part) {
            Flow& past = flow(p.s);
            past.lost = Flow::WHOLE;
            for (const Flow::State& i : p.state)
                if (p.keep && i.at == p.keep) past.add(i);
            past.state = std::move(p.state.back());
            past.done += p.count;
        }
    }
};
} // namespace
} // namespace zd
