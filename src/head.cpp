// Certified token selection. One integer pass over the token table bounds every score; only rows whose upper bound
// reaches the k-th best lower bound are evaluated in FP32. The result equals a full evaluation. Proof:
// docs/selection.md.
#include "card.hpp"
#include <cfenv>
#if defined(__FAST_MATH__)
#error "Certified selection needs strict floating point semantics"
#endif
using namespace zd;

namespace {
constexpr double TINY = 1e-24; // covers every underflow of the FP32 evaluation

bool strict_environment() {
    return std::fegetround() == FE_TONEAREST && plain_floats();
}

float up(double v) {
    const float f = float(v);
    return double(f) < v ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
}

// Reference score of one token: 16 fused lanes in a fixed order, then the scale c of the token. Values are (w+off)*s.
float score(const int16_t* w, const float* x, int n, float s, int off, float c) {
    F a[4] = {};
    const int32x4_t z = vdupq_n_s32(off);
    for (int i = 0; i < n; i += 16)
        for (int t = 0; t < 4; t++)
            a[t] = vfmaq_f32(a[t], vmulq_n_f32(vcvtq_f32_s32(vaddq_s32(vmovl_s16(vld1_s16(w + i + 4 * t)), z)), s),
                             vld1q_f32(x + i + 4 * t));
    return vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3]))) * c;
}

// The same for the states of some rows, from the values.
template <int N> void score(const float* w, const float* x, size_t n, float c, float* out, size_t stride) {
    F a[N][4] = {};
    for (size_t i = 0; i < n; i += 16)
        for (size_t t = 0; t < 4; t++) {
            const F v = vld1q_f32(w + i + 4 * t);
            for (size_t r = 0; r < N; r++) a[r][t] = vfmaq_f32(a[r][t], v, vld1q_f32(x + r * n + i + 4 * t));
        }
    for (size_t r = 0; r < N; r++)
        out[r * stride] = vaddvq_f32(vaddq_f32(vaddq_f32(a[r][0], a[r][1]), vaddq_f32(a[r][2], a[r][3]))) * c;
}

// Bounds in units of table scale * first step. See split().
struct Query {
    double unit;
    float e;     // error per unit of row norm
    float ratio; // second step / first step
    float base;  // error of every score
    int32_t sum[2];
};

// x = step*q0 + step2*q1 + rest. Steps have 12 bits, so step*q and the remainders are exact in FP64. e bounds the error
// per unit of row norm. It includes the FP32 rounding of the reference score (kappa) and of the bounds themselves (at
// most seven operations, hence 2^-21, the scale of the token included).
Query split(const float* x, int n, float scale, int8_t* q0, int8_t* q1) {
    constexpr double up30 = 1 + 0x1p-30;
    double v[8192], norm = 0, left[3], step[2];
    Query o{};
    for (int i = 0; i < n; i++) {
        need(std::isfinite(x[i]) && std::fabs(x[i]) < 1e30f, "state out of range");
        v[i] = x[i];
        norm += v[i] * v[i];
    }
    left[0] = norm = std::sqrt(norm) * up30;
    for (int k = 0; k < 2; k++) {
        double peak = 0, rest = 0;
        int e = 0;
        int8_t* q = k ? q1 : q0;
        for (int i = 0; i < n; i++) peak = std::max(peak, std::fabs(v[i]));
        const double f = std::frexp(std::max(peak, 1e-30) / 127., &e),
                     s = step[k] = std::ldexp(std::ceil(f * 4096.), e - 12);
        for (int i = 0; i < n; i++) {
            const double d = std::clamp(std::round(v[i] / s), -127., 127.);
            q[i] = int8_t(d);
            o.sum[k] += int32_t(d);
            v[i] -= s * d;
            rest += v[i] * v[i];
        }
        left[k + 1] = std::sqrt(rest) * up30;
    }
    const double kappa = 2. * (n / 16. + 12.) * 0x1p-24 * (norm + left[1]),
                 inner = (norm + left[1] + left[2]) / step[0] * 0x1p-21;
    o.unit = double(scale) * step[0];
    o.e = up(((left[2] + kappa) / step[0] * (1 + 0x1p-20) + inner) * up30);
    o.ratio = float(step[1] / step[0]);
    o.base = up(TINY / o.unit * up30);
    return o;
}

struct Candidate {
    float upper, score;
    uint32_t spot, token; // spot: place in the table
};

// The rows of the table that can still be among the k best.
struct Track {
    std::vector<Candidate> v;
    std::vector<float> low; // min-heap of the k best lower bounds
    size_t k = 0;
    size_t full = 0;                                     // with so many it is time to look which are still needed
    float bar = -std::numeric_limits<float>::infinity(); // the smallest of them

    void reset(size_t n) {
        k = n;
        full = 2 * n + 64;
        bar = -std::numeric_limits<float>::infinity();
        v.clear();
        low.clear();
        v.reserve(full + R);
        low.reserve(n);
    }

    void lower(float l) {
        if (low.size() == k) {
            if (l <= low.front()) return;
            std::pop_heap(low.begin(), low.end(), std::greater<>());
            low.pop_back();
        }
        low.push_back(l);
        std::push_heap(low.begin(), low.end(), std::greater<>());
        if (low.size() == k) bar = low.front();
    }

    void trim() {
        size_t n = 0;
        for (auto& c : v)
            if (!(c.upper < bar)) v[n++] = c;
        v.resize(n);
    }

    // d, d2: integer scores of the two digits. shift, sum, factor remove the offsets of the array tier.
    void panel(const int32_t* d, const int32_t* d2, const int32_t* shift, const int32_t* sum, int32_t factor,
               const float* near, const float* scale, const Names* names, bool wide, uint32_t spot, const Query& q) {
        float u[R], l[R], mid[R];
        F best = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        const F e = vdupq_n_f32(q.e), b = vdupq_n_f32(q.base);
        auto whole = [&](const int32_t* p, int g, int row) {
            int32x4_t t = vaddq_s32(vld1q_s32(p + 4 * g), vdupq_n_s32(shift[row]));
            return vcvtq_f32_s32(factor ? vmlaq_n_s32(t, vld1q_s32(sum + 4 * g), factor) : t);
        };
        for (int g = 0; g < 8; g++) {
            const F s = vfmaq_n_f32(whole(d, g, 0), whole(d2, g, 1), q.ratio), r = vld1q_f32(near + 4 * g),
                    c = scale ? vld1q_f32(scale + 4 * g) : vdupq_n_f32(1);
            const F h = vmulq_f32(vaddq_f32(vfmaq_f32(s, r, e), b), c);
            best = vmaxq_f32(best, h);
            vst1q_f32(u + 4 * g, h);
            vst1q_f32(mid + 4 * g, vmulq_f32(s, c));
            vst1q_f32(l + 4 * g, vmulq_f32(vsubq_f32(vfmsq_f32(s, r, e), b), c));
        }
        if (vmaxvq_f32(best) < bar) return;
        for (int i = 0; i < R; i++)
            if (!(u[i] < bar)) {
                const uint32_t s = spot + uint32_t(i);
                v.push_back({u[i], mid[i], s, names ? names->number(i, wide) : s});
                lower(l[i]);
            }
        if (v.size() > full) {
            trim();
            full = std::max(full, 2 * v.size());
        }
    }
};
// The k best of the candidates for the state v. strict: by their exact scores.
void choose(zd_model* m, std::vector<Candidate>& all, const float* v, double unit, int k, bool strict, uint32_t* id,
            float* best) {
    if (!strict) {
        std::partial_sort(all.begin(), all.begin() + k, all.end(), [](auto& a, auto& b) {
            return a.score != b.score ? a.score > b.score : a.token < b.token;
        });
        for (int i = 0; i < k; i++) {
            id[i] = all[size_t(i)].token;
            best[i] = float(double(all[size_t(i)].score) * unit);
        }
        return;
    }
    alignas(16) int16_t row[8192];
    std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.upper > b.upper; });
    int got = 0;
    for (const auto& o : all) {
        const double u = double(o.upper) * unit;
        if (got == k && u + std::fabs(u) * 0x1p-50 < double(best[k - 1])) break;
        const float scale = m->column(m->table, int(o.spot), row), f = m->score(row, v, scale);
        m->exact++;
        const uint32_t token = o.token;
        int i = got < k ? got++ : f > best[k - 1] || (f == best[k - 1] && token < id[k - 1]) ? k - 1 : -1;
        if (i < 0) continue;
        for (; i && (f > best[i - 1] || (f == best[i - 1] && token < id[i - 1])); i--) {
            best[i] = best[i - 1];
            id[i] = id[i - 1];
        }
        best[i] = f;
        id[i] = token;
    }
}

// The same bounds from a GPU.
void graphics(zd_model* m, const float* x, int rows, int k, bool strict, uint32_t* ids, float* scores) {
    const size_t D = size_t(m->h.dim);
    std::lock_guard<std::mutex> g(m->pass);
    std::vector<int8_t> digit(size_t(rows) * 2 * D);
    std::vector<GpuQuery> q;
    std::vector<double> unit;
    for (size_t r = 0; r < size_t(rows); r++) {
        const Query y = split(x + r * D, int(D), 1.f, &digit[2 * r * D], &digit[(2 * r + 1) * D]);
        q.push_back({y.e, y.ratio, y.base});
        unit.push_back(y.unit);
    }
    size_t room = size_t(std::min<int64_t>(m->h.vocab, 2 * k + 64));
    std::vector<GpuPick> found(room * size_t(rows)), more;
    std::vector<int> count(static_cast<size_t>(rows));
    sure((*m->card)->select(digit.data(), q.data(), rows, k, found.data(), int(room), count.data()));
    std::vector<Candidate> all;
    for (size_t r = 0; r < size_t(rows); r++) {
        const GpuPick* p = found.data() + r * room;
        if (size_t(count[r]) > room) { // rare
            more.resize(size_t(count[r]));
            sure((*m->card)->select(&digit[2 * r * D], &q[r], 1, k, more.data(), count[r], &count[r]));
            p = more.data();
        }
        all.clear();
        for (int i = 0; i < count[r]; i++) all.push_back({p[i].upper, p[i].score, p[i].spot, m->card->token(p[i].spot)});
        choose(m, all, x + r * D, unit[r], k, strict, ids + r * size_t(k), scores + r * size_t(k));
    }
    m->selections += rows;
}
} // namespace

float zd_model::score(const int16_t* row, const float* x, float scale) const {
    return compact ? ::score(row, x, int(h.dim), 1.f, 0, scale)
                   : ::score(row, x, int(h.dim), h.scale, 128 - h.zero, 1.f);
}

extern "C" int zd_select(zd_model* m, const float* x, int rows, int k, int strict, uint32_t* ids, float* scores) {
    try {
        const auto& h = m->h;
        const int D = int(h.dim), V = int(h.vocab), top = m->table.t.top;
        need(x && ids && scores && rows > 0 && rows <= 256 && k > 0 && k <= 1024 && k <= V, "invalid selection");
        need(strict_environment(), "unexpected floating point mode");
        if (m->card) {
            graphics(m, x, rows, k, strict, ids, scores);
            return 0;
        }
        Lease z(m);
        const Matrix& w = m->table;
        const int T = z->pool.size();
        for (int at = 0; at < rows; at += R / 2) {
            const int c = std::min(R / 2, rows - at);
            std::vector<Query> q(static_cast<size_t>(c));
            Arena& a0 = z->arena[0];
            int8_t* s = reinterpret_cast<int8_t*>(a0.codes);
            for (int r = 0; r < c; r++) {
                q[size_t(r)] = split(x + size_t(at + r) * D, D, m->compact ? 1.f : h.scale, s + size_t(r) * D,
                                     s + size_t(c + r) * D);
            }
            // One digit leaves up to thousands of candidates when a few coordinates are large. Two leave one or two,
            // and the second one shares the decoding of the table with the first.
            const int n = 2 * c;
            const bool tree = n <= FEW && !(m->flags & ZD_SCALAR);
            // Few rows: one panel after the other, see Pool::run.
            if (tree) std::fill_n(a0.rest, D, int8_t(0));
            if (tree)
                for (int r = 0; r < n; r++)
                    for (int i = 0; i < D; i += 16)
                        vst1q_s32(a0.xs + r * (D / 4) + i / 4,
                                  vpaddlq_s16(vpaddlq_s8(vld1q_s8(s + size_t(r) * D + i))));
            else {
                for (int i = 0; i < n * D; i += 16)
                    vst1q_u8(a0.codes + i, veorq_u8(vld1q_u8(a0.codes + i), vdupq_n_u8(128)));
                m->isa->pack(a0.codes, n, size_t(D), a0.packed);
            }
            // One for every thread and row, then one for the result. Kept, so the heap stays small.
            thread_local std::vector<Track> t;
            if (t.size() < size_t(T * c) + 1) t.resize(size_t(T * c) + 1);
            for (int i = 0; i <= T * c; i++) t[size_t(i)].reset(size_t(k));
            Track* const track = t.data();
            if (m->feed) m->feed->start(w.part[0].piece);
            for (const Part& area : w.part) {
                if (m->feed) m->table.t.base = m->feed->take(area.piece);
                const int count = area.last - area.first, first = area.first, parts = tree ? count : T;
                z->pool.run(parts, [&](int part, int id) {
                    Arena& a = z->arena[size_t(id)];
                    Track* mine = track + id * c;
                    Row few[FEW];
                    if (tree)
                        for (int r = 0; r < n; r++) few[r] = {s + size_t(r) * D, a0.rest, a0.xs + r * (D / 4)};
                    // The array multiplies codes+128 with entries that carry the offset top, as their sums do. shift
                    // and factor remove both.
                    const int32_t factor = tree ? 0 : m->isa->bias - 128, off = tree ? 0 : top;
                    for (int p = first + count * part / parts; p < first + count * (part + 1) / parts; p++) {
                        if (tree)
                            tree_dot(w.t, p, n, few, a.acc);
                        else {
                            a.unfold(w.t, p);
                            a.multiply(*m->isa, a0.packed, n, size_t(D));
                        }
                        const Names& o = *w.side<Names>(p);
                        alignas(16) float near[R], scale[R];
                        for (int i = 0; i < R; i += 4) {
                            vst1q_f32(near + i, vmulq_n_f32(load(o.norm + i), m->compact ? w.base : 1));
                            if (m->compact) vst1q_f32(scale + i, vmulq_n_f32(load(o.scale + i), w.unit));
                        }
                        for (int r = 0; r < c; r++) {
                            const Query& y = q[size_t(r)];
                            const int32_t shift[] = {-off * y.sum[0], -off * y.sum[1]};
                            mine[r].panel(a.acc + r * R, a.acc + (c + r) * R, shift, a.sum, factor, near,
                                          m->compact ? scale : nullptr, m->compact ? &o : nullptr, m->where.wide,
                                          uint32_t(p * R), y);
                        }
                    }
                }, tree);
                if (m->feed) m->feed->drop(area.piece);
            }
            for (int r = 0; r < c; r++) {
                Track& all = t[size_t(T * c)];
                all.reset(size_t(k));
                for (int i = 0; i < T; i++)
                    for (float l : t[size_t(i * c + r)].low) all.lower(l);
                for (int i = 0; i < T; i++)
                    for (const Candidate& o : t[size_t(i * c + r)].v)
                        if (!(o.upper < all.bar)) all.v.push_back(o);
                choose(m, all.v, x + size_t(at + r) * D, q[size_t(r)].unit, k, strict, ids + size_t(at + r) * k,
                       scores + size_t(at + r) * k);
            }
            m->selections += c;
        }
        return 0;
    } catch (const std::exception& e) {
        zd::report(e.what());
        return 1;
    }
}

extern "C" int zd_scores(zd_model* m, const float* x, int rows, float* out) {
    try {
        need(x && out && rows > 0, "invalid arguments");
        const auto& h = m->h;
        const size_t D = size_t(h.dim), V = size_t(h.vocab);
        Lease z(m);
        std::vector<int16_t> digits(size_t(z->pool.size()) * R * D);
        std::vector<float> floats(digits.size());
        const auto panel = [&](int p, int id) {
            const size_t own = size_t(id) * R * D;
            tree_rows(m->table.t, p, 0, R, &digits[own]);
            const Names* o = m->table.side<Names>(p);
            for (int c = 0; c < R; c++) {
                const int16_t* w = &digits[own + size_t(c) * D];
                float* v = &floats[own + size_t(c) * D];
                for (size_t i = 0; i < D; i++) v[i] = m->compact ? float(w[i]) : float(w[i] + 128 - h.zero) * h.scale;
                const float scale = m->compact ? float(o->scale[c]) * m->table.unit : 1.f;
                const uint32_t token = m->compact ? o->number(c, m->where.wide) : uint32_t(p * R + c);
                for (int r = 0; r < rows; r += 2)
                    (rows - r > 1 ? score<2> : score<1>)(v, x + size_t(r) * D, D, scale, out + size_t(r) * V + token, V);
            }
        };
        if (!m->feed) {
            z->pool.run(int(V / R), panel);
            return 0;
        }
        m->feed->start(m->table.part[0].piece);
        for (const Part& area : m->table.part) {
            m->table.t.base = m->feed->take(area.piece);
            z->pool.run(area.last - area.first, [&](int i, int id) { panel(area.first + i, id); });
            m->feed->drop(area.piece);
        }
        return 0;
    } catch (const std::exception& e) {
        zd::report(e.what());
        return 1;
    }
}
