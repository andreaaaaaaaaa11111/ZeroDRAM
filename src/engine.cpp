// The forward pass, opening of weight files, sessions, and the C interface.
#include "card.hpp"
#include "experts.hpp"
#include "session.hpp"
#include "sha.hpp"
#include <sys/stat.h>
#include <utility>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/sysctl.h>
#endif
using namespace zd;
#define TEXT2(x) #x
#define TEXT(x) TEXT2(x)
#define DAMAGED "damaged weight file (check " TEXT(__LINE__) ")"

namespace {
thread_local std::string message;
constexpr float ALPHA = 0.1249999925494194f; // 1/sqrt(64) as the exported graph computes it
// Most rows of a prompt in one pass, fewer with a memory limit. This bounds the workspace and cannot change a result.
constexpr int SEGMENT = 1024;
constexpr int ROWS = 256; // most rows of zd_run
constexpr int PARTS = 8;  // most parts of the attention with one head of the cache, see Look

// Threads for a pass, if the caller has no wish. Two cores stay free for other programs.
int crew() {
    const int all = int(std::thread::hardware_concurrency());
    return std::max({1, std::min(all, 4), std::min(all - 2, 8)});
}

template <class Fn> int guard(Fn&& f) noexcept {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        report(e.what());
    } catch (...) {
        report("unknown failure");
    }
    return 1;
}
} // namespace

void zd::report(const char* s) noexcept {
    try {
        message = s;
    } catch (...) {}
}

Arena::Arena(const Header& h) {
    const size_t wide = size_t(h.head ? h.head : HD), D = size_t(h.dim),
                 K = std::max({D, size_t(h.hidden), size_t(h.heads) * wide}), P = size_t(h.positions + 63) / 32 * 32,
                 Q = h.kind ? 1 : size_t(h.heads / h.kv);
    size_t n = 0;
    auto take = [&](size_t b) {
        const size_t at = n;
        n += (b + 127) / 64 * 64;
        return at;
    };
    const size_t o[] = {take(R * std::max(K, P)), take(R * (std::max(D, P) + 64)), take(CHUNKS * K), take(R * K),
                        take(R * K), take(h.kind ? 2 * P * (wide + 4) : size_t((CHUNK + R) * HD * 4)), take(FEW * K),
                        take(std::max(2 * CHUNKS * R, 8 * R * R) * 4), take(FEW * K),
                        take(R * std::max(size_t(CHUNKS), D) * 4), take(Q * HD * R * 4), take(Q * R * P * 4),
                        take(Q * R * HD * 4), take(16 * (P + 32) * 4), take(K / 2),
                        take(h.kind ? 0 : Exact::most(int(h.kv))),
                        // Four rows with all heads, see prepare().
                        take(4 * size_t(h.kv) * (P * (6 * size_t(h.heads / h.kv) + 4) + 256) +
                             4 * size_t(h.heads * PARTS * 2) * wide * 4),
                        take(h.experts ? CHUNKS * K : 0), take(h.experts ? CHUNKS * size_t(h.hidden) * 4 : 0),
                        take(h.experts ? CHUNKS * D * 4 : 0)};
    raw = Map(n);
    uint8_t* p = raw.p;
    auto b = [&](int i) { return reinterpret_cast<int8_t*>(p + o[i]); };
    auto w = [&](int i) { return reinterpret_cast<int32_t*>(p + o[i]); };
    auto f = [&](int i) { return reinterpret_cast<float*>(p + o[i]); };
    codes = p + o[0];
    packed = p + o[1];
    pick = p + o[2];
    panel = b(3);
    second = b(4);
    open = b(5);
    rest = b(6);
    acc = w(7);
    xs = w(8);
    row = f(9);
    q = f(10);
    score = f(11);
    y = f(12);
    tmp = f(13);
    list = reinterpret_cast<uint16_t*>(p + o[14]);
    old = p + o[15];
    share = p + o[16];
    many = p + o[17];
    units = f(18);
    sent = f(19);
}

Scratch::Scratch(const Header& h, int threads) : pool(threads) {
    for (int i = 0; i < threads; i++) arena.emplace_back(h);
}

zd_model::zd_model() = default;
zd_model::~zd_model() = default;

zd_session::zd_session(zd_model* model, int c) : m(model), limit(c), cap((c + R - 1) / R * R) {
    if (m->card) {
        std::lock_guard<std::mutex> g(m->pass);
        sure((*m->card)->open(cap, &cache));
        m->refs.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    kv = Map(m->spill ? open_size() : m->compact ? size_t(cap / R) * m->segment : size_t(region(int(m->h.layers))));
    if (!m->compact) start.resize(size_t(m->h.layers) * size_t(cap / R + 1));
    if (m->spill) {
        const char* d = std::getenv("TMPDIR");
        std::string path = std::string(d && *d ? d : "/tmp") + "/zerodram-XXXXXX";
        file = mkstemp(path.data());
        need(file >= 0, NO_FILE);
        unlink(path.c_str());
        fcntl(file, F_SETFD, FD_CLOEXEC);
#if defined(__APPLE__)
        fcntl(file, F_NOCACHE, 1);
#endif
    }
    m->refs.fetch_add(1, std::memory_order_relaxed);
}

zd_session::~zd_session() {
    if (file >= 0) close(file);
    if (lent) {
        ram = Map();
        m->store->give(lent);
    }
    if (cache >= 0) {
        std::lock_guard<std::mutex> g(m->pass);
        (*m->card)->close(cache);
    }
    zd_close(m);
}

size_t zd_session::bytes() const {
    if (m->card) return size_t((*m->card)->bytes(n));
    const int panels = (n + R - 1) / R;
    if (m->compact) return size_t(panels) * m->segment;
    size_t sum = 0;
    for (int l = 0; l < int(m->h.layers); l++) sum += spot(l, panels);
    return sum;
}

const uint8_t* zd_session::read(int l, int panel, size_t from, size_t bytes, uint8_t* room) const {
    const uint8_t* p = record(l, panel) + from;
    if (panel >= sealed || panel < held) return p;
    m->spill->cipher.apply(stamp[size_t(panel)], (uint64_t(l) << 32) + from, p, room, bytes);
    return room;
}

void zd_session::fetch(int l, int panel, size_t from, size_t bytes, uint8_t* to) const {
    if (file < 0 || panel < held || panel >= stored / R) {
        std::memcpy(to, (file < 0 || panel < held ? record(l, panel) : open_record(l, kv)) + from, bytes);
        return;
    }
    transfer(file, false, to, bytes, region(l) + int64_t(spot(l, panel) + from), NO_FILE);
    m->spill->cipher.apply(stamp[size_t(panel)], (uint64_t(l) << 32) + from, to, to, bytes);
}

void zd_session::rewind(int k) {
    if (file < 0) return;
    // These records are not finished any more.
    if (k % R && k / R != stored / R && k / R >= held) {
        Map back(open_size());
        for (int l = 0; l < int(m->h.layers); l++)
            fetch(l, k / R, 0, spot(l, k / R + 1) - spot(l, k / R), open_record(l, back));
        std::swap(kv, back);
    }
    stored = k;
    // The experts get back what is not needed any more.
    held = std::min(held, (k + R - 1) / R);
    const size_t keep = pages(held);
    if (keep < lent) {
        Map::release(ram.p + keep, lent - keep);
        m->store->give(lent - keep);
        lent = keep;
    }
}

int zd_session::claim(int panels) {
    if (file < 0 || !m->store) return 0;
    panels = std::max(held, std::min(panels, int((lent + m->store->spare()) / m->segment)));
    const size_t all = pages(panels);
    if (all <= lent) return panels;
    if (!ram.p) ram = Map(pages(cap / R)); // the same unit as for `lent`
    if (!m->store->lend(all - lent)) return held;
    Map::reuse(ram.p + lent, all - lent);
    lent = all;
    return panels;
}

void zd_session::hold(int positions) {
    const int panels = claim((positions + R - 1) / R);
    // Also those that had to go into the file when there was less room.
    for (int p = held; p < panels && p * R < stored; p++)
        for (int l = 0; l < int(m->h.layers); l++) fetch(l, p, 0, m->width(l), among(ram, l, p));
    held = std::max(held, panels);
}

size_t zd_session::filed() const {
    if (file < 0) return 0;
    if (m->compact) return size_t(std::max(0, stored / R - held)) * m->segment;
    size_t sum = 0;
    for (int l = 0; l < int(m->h.layers); l++) sum += spot(l, stored / R);
    return sum;
}

namespace {
// One caller per session, also for callers that bypass the Python locks.
struct Busy {
    std::vector<zd_session*> held;

    void take(zd_session* s, bool forget = true) {
        need(!s->busy.exchange(true, std::memory_order_acquire), "session in use");
        held.push_back(s);
        if (forget) s->forget();
    }

    ~Busy() {
        for (auto* s : held) s->busy.store(false, std::memory_order_release);
    }
};

// Attention of a few rows of a session with the heads that share a key/value head. The results replace the queries.
// Threads can share the first and the third step: the scores for some cache panels, the weights as soon as all scores
// are there, and the sums, for some dimensions (exact files) or panels (compact files, whose integers can be added in
// any order).
struct Look {
    static constexpr int MOST = 32; // queries, rows times heads
    const zd_session* s;
    int l, r, e, j, end, panels, parts = 1;
    size_t stride;
    float *score, *scale;
    int8_t* digit;
    int32_t* sum;
    float unit[MOST];
    std::atomic<int> left{1};

    // Positions that row i sees.
    int last(int i) const { return end - (e - r) + i + 1; }
};

// One pass over the layers for the rows in `line`. Every step is a loop over independent tasks for all threads, either
// over rows or over the panels of a matrix. A thread unpacks one panel, multiplies it with all rows and forgets it, so
// the memory of a pass does not grow with the size of a layer. A few rows are multiplied with packed weights (direct).
struct Decoder {
    struct Line {
        zd_session* s;
        int pos;
        int64_t token;
        float* hidden;
        int place;                // in the cache, the same as pos if there are no branches
        const int* way = nullptr; // with branches: the places of the rows that it follows, and its own
    };

    // A session whose rows do not simply follow each other. Its cache stays as it is. In every layer the records from
    // the open one on are built in other memory, with one place for every row, and a row sees the history and its way.
    struct Branch {
        zd_session* s;
        int first, count;  // rows
        uint32_t size = 0; // exact files: of the open record
    };

    struct Extent {
        F lo, hi;
    };

    static constexpr int C = 4; // panels of the compact cache in one go, few rows
    zd_model& m;
    Scratch& z;
    const int D, M, H, G, group;
    const int hd, S, A, width; // dimensions of a head, its slices, dimensions of all heads, floats of a row of w
    const float root;          // 1/sqrt(hd)
    std::vector<Line> line; // the rows of the pass
    std::vector<Branch> branch;
    std::vector<int> ways;
    std::vector<int> run;   // where rows of another session or of another cache panel begin
    std::unique_ptr<Look[]> look;
    std::vector<uint8_t> bits;  // exact files: widths of the records of every run
    std::vector<Range> range;   // of the inputs of every row
    std::vector<float> scale;   // of the quantised inputs
    std::vector<int32_t> shift; // zero points of the rows
    std::vector<Extent> reach;  // largest entries that every thread has seen
    int n = 0;                  // rows
    int total = 0;              // length of the prompt in the prompt domain, otherwise 0
    bool direct = false;        // a few rows, multiplied with packed weights
    std::atomic<bool> broken{false};
    Row few[FEW] = {};
    float* x = nullptr;       // [n][D]: residual stream
    float* w = nullptr;       // [n][..]: queries, keys and values, then what attention returns, then hidden units
    uint8_t* codes = nullptr; // packed inputs of the next product
    // Layers of experts.
    uint8_t* plain = nullptr; // [n][D]: the codes before they are packed. Null: not needed
    bool copied = false;      // the next product fills it
    uint8_t* extra = nullptr; // other working space, see crowd() and couple()

    Decoder(zd_model& model, Scratch& s)
        : m(model),
          z(s),
          D(int(m.h.dim)),
          M(int(m.h.hidden)),
          H(int(m.h.heads)),
          G(int(m.h.kv)),
          group(H / G),
          hd(m.hd),
          S(hd / HD),
          A(H * hd),
          width((H + 2 * G) * hd),
          root(1.f / std::sqrt(float(hd))) {}

    // f(task, scratch). Small steps for one or two rows stay on this thread.
    template <class Fn> void each(int count, Fn&& f) {
        if (n < 3)
            for (int i = 0; i < count; i++) f(i, z.arena[0]);
        else
            z.pool.run(count, [&](int i, int id) { f(i, z.arena[size_t(id)]); });
    }

    // f(first row, rows, scratch).
    template <class Fn> void rows(Fn&& f) {
        const int s = direct ? 2 : R;
        each((n + s - 1) / s, [&](int g, Arena& a) { f(g * s, std::min(s, n - g * s), a); });
    }

    // Quantises the inputs of the next product. make(first row, rows, scratch, ranges) returns the values and sets
    // their ranges. In the prompt domain all rows share one scale: the ranges come first, and the values are made a
    // second time.
    template <class Fn> void encode(int k, int stride, Fn&& make) {
        if (total) {
            rows([&](int r, int c, Arena& a) { make(r, c, a, &range[size_t(r)]); });
            Range u;
            for (auto& v : range) {
                u.lo = std::min(u.lo, v.lo);
                u.hi = std::max(u.hi, v.hi);
            }
            std::fill(range.begin(), range.end(), u);
        }
        rows([&](int r, int c, Arena& a) {
            Range own[R];
            const float* v = make(r, c, a, total ? own : &range[size_t(r)]);
            for (int i = 0; i < c; i++) {
                const Quant q = quant(range[size_t(r + i)]);
                scale[size_t(r + i)] = q.scale;
                shift[size_t(r + i)] = direct ? 0 : m.isa->bias - q.zero;
                Arena& to = direct ? z.arena[0] : a;
                const size_t at = size_t(direct ? r + i : i);
                uint8_t* o = to.codes + at * size_t(k);
                (m.compact ? zd::encode<false> : zd::encode<true>)(v + size_t(i) * size_t(stride), o, size_t(k), q);
                if (direct) few[at] = halve(o, k, q.zero, o, to.rest + at * size_t(k), to.xs + at * size_t(k / 4));
            }
            if (direct) return;
            m.isa->pack(a.codes, c, size_t(k), codes + size_t(r) * size_t(k));
            if (copied) std::memcpy(plain + size_t(r) * size_t(k), a.codes, size_t(c) * size_t(k));
        });
    }

    // Code - zero as a sum of two signed bytes.
    static Row halve(const uint8_t* code, int k, int offset, uint8_t* x, int8_t* rest, int32_t* sum) {
        const uint8x8_t zero = vdup_n_u8(uint8_t(offset));
        for (int j = 0; j < k; j += 16) {
            const uint8x16_t y = vld1q_u8(code + j);
            const int16x8_t e = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(y), zero)),
                            d = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(y), zero));
            const int8x8_t s = vqmovn_s16(e), t = vqmovn_s16(d);
            vst1q_s8(reinterpret_cast<int8_t*>(x + j), vcombine_s8(s, t));
            vst1q_s8(rest + j, vcombine_s8(vqmovn_s16(vsubw_s8(e, s)), vqmovn_s16(vsubw_s8(d, t))));
            vst1q_s32(sum + j / 4, vpaddlq_s16(vpaddq_s16(e, d)));
        }
        return {reinterpret_cast<int8_t*>(x), rest, sum};
    }

    // f(panel, scratch, first row, rows) for all panels. Weights that are not in memory come in pieces, one after the
    // other.
    template <class Fn> void product(Matrix& t, int step, Fn&& f) {
        const auto some = [&](int first, int last) {
            z.pool.run((last - first + step - 1) / step, [&](int i, int id) {
                Arena& a = z.arena[size_t(id)];
                for (int p = first + i * step, e = std::min(last, p + step); p < e; p++) {
                    if (!direct) a.unfold(t.t, p);
                    for (int r = 0; r < n; r += CHUNKS) f(p, a, r, std::min(CHUNKS, n - r));
                }
            });
        };
        if (!m.feed) {
            some(0, t.t.panels);
            return;
        }
        for (const Part& p : t.part) {
            t.t.base = m.feed->take(p.piece);
            some(p.first, p.last);
            m.feed->drop(p.piece);
        }
    }

    void dots(const Matrix& t, int p, Arena& a, int r, int c) {
        if (direct)
            tree_dot(t.t, p, c, few, a.acc);
        else
            a.multiply(*m.isa, codes + size_t(r) * size_t(t.t.k), c, size_t(t.t.k));
    }

    // Rows r .. r+c-1 times panel p, in units of the scale of the row times low, or high for the upper half of the
    // columns.
    void times(const Matrix& t, int p, Arena& a, int r, int c, float low, float high, float* out, int stride,
               bool add) {
        dots(t, p, a, r, c);
        neon_floats(a.acc, c, t.columns(p, direct ? nullptr : a.sum), &shift[size_t(r)], &scale[size_t(r)], low, high,
                    out, size_t(stride), add);
    }

    // The row of the input table for a token, compact files.
    void token(int64_t id, float* y) {
        alignas(16) int16_t e[8192];
        const F u = vdupq_n_f32(m.first.t.panels ? m.column(m.first, int(m.seat[id]), e)
                                                 : m.column(m.table, int(m.where[id]), e));
        const float* in = m.at<float>(m.h.input);
        for (int d = 0; d < D; d += 4)
            vst1q_f32(y + d, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vld1_s16(e + d))), vmulq_f32(vld1q_f32(in + d), u)));
    }

    void embed(int first, int c, float* out, Range* v) {
        const F sc = vdupq_n_f32(m.h.scale);
        const float* n1 = m.l[0].n1;
        alignas(16) int16_t e[8192];
        for (int r = 0; r < c; r++) {
            const int64_t id = line[size_t(first + r)].token;
            float *y = x + size_t(first + r) * size_t(D), *b = out + size_t(r) * size_t(D);
            if (m.compact) {
                try {
                    token(id, y);
                } catch (...) {
                    broken = true;
                    return;
                }
                norm(y, m.l[0].h1, m.l[0].z1, b, 1, D, m.h.eps, v + r);
                continue;
            }
            m.column(m.table, int(id), e);
            // Squares in the order of the reference.
            const int16x8_t off = vdupq_n_s16(int16_t(m.table.t.top));
            F s[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
            for (int d = 0; d < D; d += 8) {
                const int16x8_t i = vsubq_s16(vld1q_s16(e + d), off);
                const F f[2] = {vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(i))), sc),
                                vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(i)), sc)};
                for (int j = 0; j < 2; j++) {
                    vst1q_f32(y + d + 4 * j, f[j]);
                    s[j] = vaddq_f32(s[j], vmulq_f32(f[j], f[j]));
                }
            }
            const F q = vdupq_n_f32(std::sqrt(vaddvq_f32(vaddq_f32(s[0], s[1])) / float(D) + m.h.eps));
            for (int d = 0; d < D; d += 4)
                vst1q_f32(b + d, vmulq_f32(vld1q_f32(n1 + d), vdivq_f32(vld1q_f32(y + d), q)));
            v[r] = span(b, D);
        }
    }

    // The inputs of the first product of a half of a layer.
    void input(int l, bool second) {
        const Layer& f = m.l[size_t(l)];
        encode(D, D, [&](int r, int c, Arena& a, Range* v) {
            const float* i = x + size_t(r) * size_t(D);
            if (!l && !second)
                embed(r, c, a.row, v);
            else if (m.compact)
                norm(i, second ? f.h2 : f.h1, second ? f.z2 : f.z1, a.row, c, D, m.h.eps, v);
            else
                norm(i, second ? f.n2 : f.n1, a.row, c, D, m.h.eps, v);
            return a.row;
        });
    }

    // 16 hidden units from the 32 columns of a panel: silu(gate)*up-mean.
    static void gate(const float* y, const float16_t* mean, float* o, Extent& e) {
        for (int g = 0; g < 16; g += 4) {
            const F u = vld1q_f32(y + g);
            F t = vmulq_f32(vmulq_f32(u, sigmoid(u)), vld1q_f32(y + 16 + g));
            if (mean) t = vsubq_f32(t, load(mean + g));
            vst1q_f32(o + g, t);
            e.lo = vminq_f32(e.lo, t);
            e.hi = vmaxq_f32(e.hi, t);
        }
    }

    // Layers of experts. Every row goes to the `top` experts with the highest scores of the router and adds their
    // results, weighted by the softmax of these scores, in the order of the experts.

    struct User {
        int row, slot; // the expert is this one of the row
        float share;
    };

    struct Job {
        int expert, first, count; // users
        const uint8_t* at = nullptr;
    };

    std::vector<Job> job;
    std::vector<User> user;

    // The experts of c rows from their scores [c][experts]. -1: its share is too small.
    void choose(const float* score, int c, int* expert, float* share) const {
        const int E = int(m.h.experts), K = int(m.h.top);
        for (int r = 0; r < c; r++, score += E, expert += K, share += K) {
            // The best ones so far, sorted. Equal scores: the lower number first.
            int k = 0;
            for (int e = 0; e < E; e++) {
                const float v = score[e];
                if (k == K && !(v > share[K - 1])) continue;
                int i = k < K ? k++ : K - 1;
                for (; i && v > share[i - 1]; i--) {
                    share[i] = share[i - 1];
                    expert[i] = expert[i - 1];
                }
                share[i] = v;
                expert[i] = e;
            }
            const float top = share[0];
            for (int i = 1; i < K; i++) // by number
                for (int j = i; j && expert[j] < expert[j - 1]; j--) {
                    std::swap(expert[j], expert[j - 1]);
                    std::swap(share[j], share[j - 1]);
                }
            float sum = 0;
            for (int i = 0; i < K; i++) {
                share[i] = vgetq_lane_f32(power(vdupq_n_f32((share[i] - top) * 1.44269504f)), 0);
                sum += share[i];
            }
            for (int i = 0; i < K; i++) {
                share[i] /= sum;
                if (share[i] < m.skip) expert[i] = -1;
            }
        }
    }

    void experts(int l) {
        const Layer& f = m.l[size_t(l)];
        const int E = int(m.h.experts), K = int(m.h.top);
        float* score = reinterpret_cast<float*>(extra);
        int* pick = reinterpret_cast<int*>(score + size_t(n) * size_t(E));
        float* share = reinterpret_cast<float*>(pick + n * K);
        uint8_t* more = reinterpret_cast<uint8_t*>(share + n * K);
        product(m.l[size_t(l)].m[2], 1, [&](int p, Arena& a, int r, int c) {
            times(f.m[2], p, a, r, c, 1, 1, score + size_t(r) * size_t(E) + p * R, E, false);
        });
        rows([&](int r, int c, Arena&) { choose(score + size_t(r) * size_t(E), c, pick + r * K, share + r * K); });
        // The rows of every expert.
        std::vector<int>& at = seen;
        at.assign(size_t(E) + 1, 0);
        for (int i = 0; i < n * K; i++)
            if (pick[i] >= 0) at[size_t(pick[i]) + 1]++;
        job.clear();
        order.clear();
        crew.clear();
        for (int e = 0; e < E; e++) {
            const int c = at[size_t(e) + 1];
            at[size_t(e) + 1] += at[size_t(e)];
            if (!c) continue;
            job.push_back({l * E + e, at[size_t(e)], c});
            order.push_back(l * E + e);
            crew.push_back(c);
        }
        user.resize(size_t(n * K));
        for (int i = 0; i < n * K; i++)
            if (pick[i] >= 0) user[size_t(at[size_t(pick[i])]++)] = {i / K, i % K, share[i]};
        m.store->plan(order.data(), crew.data(), int(order.size()));
        if (direct)
            couple(more);
        else
            crowd();
    }

    std::vector<int> seen, order, crew; // crew: rows of every expert
    std::vector<float> hope;            // largest share that an expert will probably have

    // Before layer l: asks for the experts that this layer and the next ones will probably take. The routers know most
    // of them from the state that is there now, so the disk works while the attention is computed. An expert with a
    // share that is just large enough may be left out in the end, more so in a later layer.
    static constexpr int AHEAD = 3;

    void foresee(int l) {
        if (!m.store || !m.ways.n) return;
        const int E = int(m.h.experts), K = int(m.h.top), layers = std::min(int(m.h.layers) - l, direct ? AHEAD : 1);
        const auto side = [&](int t) { return reinterpret_cast<const float16_t*>(m.ways.p) + size_t(t) * size_t(2 * D); };
        float* score = reinterpret_cast<float*>(extra);
        if (direct) {
            uint8_t* own = reinterpret_cast<uint8_t*>(score + size_t(layers * n) * size_t(E));
            z.pool.run(layers, [&](int i, int id) {
                const size_t wide = size_t(D);
                Arena& a = z.arena[size_t(id)];
                Matrix router = m.l[size_t(l + i)].m[2];
                uint8_t* code = own + size_t(i * n) * wide * 7;
                Row in[FEW];
                float unit[FEW];
                const int32_t no[FEW] = {};
                for (int r = 0; r < n; r++, code += 7 * wide) {
                    Range v;
                    float* y = reinterpret_cast<float*>(code + 3 * wide);
                    norm(x + size_t(r) * wide, side(l + i), side(l + i) + D, y, 1, D, m.h.eps, &v);
                    const Quant q = quant(v);
                    zd::encode<false>(y, code, wide, q);
                    in[r] = halve(code, D, q.zero, code, reinterpret_cast<int8_t*>(code + wide),
                                  reinterpret_cast<int32_t*>(code + 2 * wide));
                    unit[r] = q.scale;
                }
                for (const Part& c : router.part) {
                    router.t.base = m.feed->kept(c.piece);
                    for (int p = c.first; p < c.last; p++) {
                        tree_dot(router.t, p, n, in, a.acc);
                        neon_floats(a.acc, n, router.columns(p, nullptr), no, unit, 1, 1,
                                    score + size_t(i * n) * size_t(E) + p * R, size_t(E), false);
                    }
                }
            });
        } else {
            const bool keep = std::exchange(copied, false);
            encode(D, D, [&](int r, int c, Arena& a, Range* v) {
                norm(x + size_t(r) * size_t(D), side(l), side(l) + D, a.row, c, D, m.h.eps, v);
                return a.row;
            });
            copied = keep;
            product(m.l[size_t(l)].m[2], 1, [&](int p, Arena& a, int r, int c) {
                times(m.l[size_t(l)].m[2], p, a, r, c, 1, 1, score + size_t(r) * size_t(E) + p * R, E, false);
            });
        }
        const int count = layers * n;
        int* pick = reinterpret_cast<int*>(score + size_t(count) * size_t(E));
        float* share = reinterpret_cast<float*>(pick + count * K);
        const auto some = [&](int r, int c) { choose(score + size_t(r) * size_t(E), c, pick + r * K, share + r * K); };
        if (direct)
            some(0, count);
        else
            rows([&](int r, int c, Arena&) { some(r, c); });
        order.clear();
        for (int i = 0; i < layers; i++) {
            const float sure = m.skip * (1.25f + .25f * float(i));
            hope.assign(size_t(E), 0);
            for (int j = i * n * K; j < (i + 1) * n * K; j++)
                if (pick[j] >= 0 && share[j] >= sure) hope[size_t(pick[j])] = std::max(hope[size_t(pick[j])], share[j]);
            const size_t first = order.size();
            for (int e = 0; e < E; e++)
                if (hope[size_t(e)] > 0) order.push_back((l + i) * E + e);
            std::sort(order.begin() + ptrdiff_t(first), order.end(), [&](int a, int b) {
                const float u = hope[size_t(a % E)], v = hope[size_t(b % E)];
                return u != v ? u > v : a < b;
            });
        }
        m.store->foresee(order.data(), int(order.size()));
    }

    // The weights of a job. False: the pass has failed.
    bool fetch(Job& j) {
        try {
            j.at = m.store->take(j.expert);
        } catch (...) {
            broken = true;
        }
        return j.at;
    }

    // Many rows: a thread for every expert. They come in the order of the file and add their results one after the
    // other.
    void crowd() {
        std::atomic<int> turn{0};
        z.pool.run(int(job.size()), [&](int i, int id) {
            Arena& a = z.arena[size_t(id)];
            Job& j = job[size_t(i)];
            const bool good = !broken && fetch(j);
            for (int at = 0; at < j.count; at += CHUNKS) {
                const int c = std::min(CHUNKS, j.count - at);
                const User* u = &user[size_t(j.first + at)];
                if (good) chunk(Expert(j.at, D, M), u, c, a);
                if (at + c == j.count && good) m.store->drop(j.expert);
                for (int v; (v = turn.load(std::memory_order_acquire)) != i;) turn.wait(v, std::memory_order_acquire);
                if (!good) continue;
                for (int k = 0; k < c; k++) {
                    float* o = x + size_t(u[k].row) * size_t(D);
                    const float* y = a.sent + size_t(k) * size_t(D);
                    const float s = u[k].share;
                    for (int d = 0; d < D; d += 4)
                        vst1q_f32(o + d, vfmaq_n_f32(vld1q_f32(o + d), vld1q_f32(y + d), s));
                }
            }
            turn.store(i + 1, std::memory_order_release);
            turn.notify_all();
        });
    }

    // The results of an expert for c rows, into a.sent.
    void chunk(const Expert& e, const User* u, int c, Arena& a) {
        float own[CHUNKS];
        int32_t move[CHUNKS];
        const bool light = c <= FEW && !(m.flags & ZD_SCALAR);
        Row some[FEW];
        // Rows k .. k+31 of codes in a.codes, with these zero points.
        const auto give = [&](int k, int count, int size, const int* zero) {
            if (!light) {
                for (int i = 0; i < count; i++) move[k + i] = m.isa->bias - zero[i];
                m.isa->pack(a.codes, count, size_t(size), a.many + size_t(k) * size_t(size));
                return;
            }
            for (int i = 0; i < count; i++) {
                move[i] = 0;
                uint8_t* o = a.codes + i * size;
                some[i] = halve(o, size, zero[i], o, a.rest + i * size, a.xs + i * (size / 4));
            }
        };
        const auto panel = [&](int part, int p) {
            const Tree& t = e.t[part];
            if (light)
                tree_dot(t, p, c, some, a.acc);
            else {
                a.unfold(t, p);
                a.multiply(*m.isa, a.many, c, size_t(t.k));
            }
            neon_floats(a.acc, c, e.columns(part, p, light ? nullptr : a.sum), move, own, 1, 1, a.row, R, false);
        };
        int zero[R];
        for (int k = 0; k < c; k += R) {
            const int count = std::min(R, c - k);
            for (int i = 0; i < count; i++) {
                const size_t r = size_t(u[k + i].row);
                std::memcpy(a.codes + i * D, plain + r * size_t(D), size_t(D));
                own[k + i] = scale[r];
                zero[i] = m.isa->bias - shift[r];
            }
            give(k, count, D, zero);
        }
        Extent v[CHUNKS];
        std::fill_n(v, c, Extent{vdupq_n_f32(0), vdupq_n_f32(0)});
        for (int p = 0; p < e.t[0].panels; p++) {
            panel(0, p);
            for (int i = 0; i < c; i++) gate(a.row + i * R, e.mean + p * 16, a.units + i * M + p * 16, v[i]);
        }
        for (int k = 0; k < c; k += R) {
            const int count = std::min(R, c - k);
            for (int i = 0; i < count; i++) {
                const Quant q = quant({vminvq_f32(v[k + i].lo), vmaxvq_f32(v[k + i].hi)});
                own[k + i] = q.scale;
                zero[i] = q.zero;
                zd::encode<false>(a.units + (k + i) * M, a.codes + i * M, size_t(M), q);
            }
            give(k, count, M, zero);
        }
        for (int p = 0; p < e.t[1].panels; p++) {
            panel(1, p);
            for (int i = 0; i < c; i++) std::memcpy(a.sent + i * D + p * R, a.row + i * R, R * 4);
        }
    }

    // A few rows: all threads share the panels of the experts. more: working space.
    void couple(uint8_t* more) {
        constexpr int A1 = 8, A2 = 16; // panels of a task
        const int K = int(m.h.top), N = n * K, P1 = 2 * M / R, P2 = D / R, T1 = (P1 + A1 - 1) / A1, T2 = (P2 + A2 - 1) / A2;
        float *units = reinterpret_cast<float*>(more), *out = units + size_t(N) * size_t(M);
        uint8_t* code = reinterpret_cast<uint8_t*>(out + size_t(N) * size_t(D));
        int8_t* rest = reinterpret_cast<int8_t*>(code + size_t(N) * size_t(M));
        int32_t* sum = reinterpret_cast<int32_t*>(rest + size_t(N) * size_t(M));

        // One that is used now: its weights, tasks that are left of the first step.
        struct Live {
            std::atomic<int> taken{0}, left, ends;
            std::atomic<const uint8_t*> at{nullptr};
            Row row[FEW];
            float scale[FEW];
        };

        static const uint8_t none = 0;
        const int J = int(job.size()), most = std::min(J, m.store->fit());
        // Those that are in memory come first.
        std::stable_partition(job.begin(), job.end(), [&](const Job& j) { return m.store->ready(j.expert); });
        std::unique_ptr<Live[]> live(new Live[size_t(most)]);
        const int32_t no[FEW] = {};
        for (int from = 0; from < J; from += most) {
            const int count = std::min(most, J - from);
            int here = 0;
            for (int i = 0; i < count; i++) {
                live[size_t(i)].taken = 0;
                live[size_t(i)].at = nullptr;
                live[size_t(i)].left = T1;
                live[size_t(i)].ends = T2;
                here += m.store->ready(job[size_t(from + i)].expert);
            }
            z.pool.run(count * (T1 + T2), [&](int task, int id) {
                Arena& a = z.arena[size_t(id)];
                // First both steps of all experts that are in memory, then one after the other.
                int i, part;
                if (task < here * T1) {
                    i = task / T1;
                    part = task % T1;
                } else if (task < here * (T1 + T2)) {
                    i = (task - here * T1) / T2;
                    part = T1 + (task - here * T1) % T2;
                } else {
                    i = task / (T1 + T2);
                    part = task % (T1 + T2);
                }
                Live& y = live[size_t(i)];
                Job& j = job[size_t(from + i)];
                const User* u = &user[size_t(j.first)];
                const uint8_t* at = y.at.load(std::memory_order_acquire);
                if (!at) {
                    if (!y.taken.exchange(1, std::memory_order_acq_rel)) {
                        fetch(j);
                        y.at.store(at = j.at ? j.at : &none, std::memory_order_release);
                        y.at.notify_all();
                    } else
                        while (!(at = y.at.load(std::memory_order_acquire))) y.at.wait(nullptr, std::memory_order_acquire);
                }
                const bool good = at != &none;
                const int c = j.count;
                if (part < T1) {
                    if (good) {
                        const Expert e(at, D, M);
                        Row in[FEW];
                        float own[FEW];
                        Extent unused{vdupq_n_f32(0), vdupq_n_f32(0)};
                        for (int k = 0; k < c; k++) {
                            in[k] = few[u[k].row];
                            own[k] = scale[size_t(u[k].row)];
                        }
                        for (int p = part * A1; p < std::min(P1, (part + 1) * A1); p++) {
                            tree_dot(e.t[0], p, c, in, a.acc);
                            neon_floats(a.acc, c, e.columns(0, p, nullptr), no, own, 1, 1, a.row, R, false);
                            for (int k = 0; k < c; k++)
                                gate(a.row + k * R, e.mean + p * 16, units + size_t(j.first + k) * size_t(M) + p * 16, unused);
                        }
                    }
                    if (y.left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
                    for (int k = 0; k < c && good; k++) {
                        const size_t b = size_t(j.first + k) * size_t(M);
                        const Quant q = quant(span(units + b, M));
                        zd::encode<false>(units + b, code + b, size_t(M), q);
                        y.row[k] = halve(code + b, M, q.zero, code + b, rest + b, sum + b / 4);
                        y.scale[k] = q.scale;
                    }
                    y.left.store(-1, std::memory_order_release);
                    y.left.notify_all();
                    return;
                }
                for (int v; (v = y.left.load(std::memory_order_acquire)) != -1;) y.left.wait(v, std::memory_order_acquire);
                if (good) {
                    const Expert e(at, D, M);
                    for (int p = (part - T1) * A2; p < std::min(P2, (part - T1 + 1) * A2); p++) {
                        tree_dot(e.t[1], p, c, y.row, a.acc);
                        neon_floats(a.acc, c, e.columns(1, p, nullptr), no, y.scale, 1, 1, a.row, R, false);
                        for (int k = 0; k < c; k++)
                            std::memcpy(out + size_t(u[k].row * K + u[k].slot) * size_t(D) + p * R, a.row + k * R, R * 4);
                    }
                }
                if (y.ends.fetch_sub(1, std::memory_order_acq_rel) == 1 && good) m.store->drop(j.expert);
            });
        }
        if (broken) return;
        float share[FEW * 32] = {}; // 0: left out
        for (const Job& j : job)
            for (int k = j.first; k < j.first + j.count; k++) share[user[size_t(k)].row * K + user[size_t(k)].slot] = user[size_t(k)].share;
        each(n, [&](int r, Arena&) {
            float* o = x + size_t(r) * size_t(D);
            for (int k = 0; k < K; k++) {
                const float *y = out + size_t(r * K + k) * size_t(D), s = share[r * K + k];
                for (int d = 0; d < D && s; d += 4) vst1q_f32(o + d, vfmaq_n_f32(vld1q_f32(o + d), vld1q_f32(y + d), s));
            }
        });
    }

    // The query of head h of row r, later its result.
    float* head(int r, int h) const { return w + size_t(r) * size_t(width) + h * hd; }

    // Exact files: the keys (even k) or values (odd k) of key/value head k/2 as integers.
    int32_t* sums(int r, int k) const { return reinterpret_cast<int32_t*>(head(r, H + (k & 1 ? G : 0) + k / 2)); }

    // Turns queries by their position and, in compact files, writes the cache rows. The rows share a session and 32
    // positions.
    void turn(int l, int r, int e) {
        const Layer& f = m.l[size_t(l)];
        const int first = line[size_t(r)].place % R;
        const int T = 32 * S; // pairs of dimensions
        float t[R][2][WIDE / 2];
        for (int i = r; i < e; i++) {
            const size_t pos = size_t(line[size_t(i)].pos);
            float *c = t[i - r][0], *s = t[i - r][1];
            if (m.compact) {
                // Sum of two angles.
                const size_t near = pos % 128 * size_t(T), far = (128 + pos / 128) * size_t(T);
                const float *c0 = m.at<float>(m.h.cos) + near, *s0 = m.at<float>(m.h.sin) + near,
                            *c1 = m.at<float>(m.h.cos) + far, *s1 = m.at<float>(m.h.sin) + far;
                for (int d = 0; d < T; d += 4) {
                    const F a0 = vld1q_f32(c0 + d), b0 = vld1q_f32(s0 + d), a1 = vld1q_f32(c1 + d),
                            b1 = vld1q_f32(s1 + d);
                    vst1q_f32(c + d, vsubq_f32(vmulq_f32(a0, a1), vmulq_f32(b0, b1)));
                    vst1q_f32(s + d, vaddq_f32(vmulq_f32(b0, a1), vmulq_f32(a0, b1)));
                }
            } else {
                const float* o = m.at<float>(m.h.turn) + pos / 16 * 1024 + pos % 16;
                for (int d = 0; d < 32; d++) {
                    c[d] = o[d * 16];
                    s[d] = o[512 + d * 16];
                }
            }
            for (int j = 0; j < H; j++) {
                float* q = head(i, j);
                if (f.nq) unit(q, f.nq + j / group * hd, q, hd, m.h.eps);
                rope(q, q, c, s, m.compact ? 16 : 32, hd);
            }
        }
        if (!m.compact) return;
        const zd_session& s = *line[size_t(r)].s;
        for (int j = 0; j < G; j++) {
            const Slot& c = f.slot[size_t(j)];
            alignas(16) uint8_t room[R * Rows::MOST];
            // Rows that may be kept later stay in memory.
            Rows to(room, R, hd);
            if (line[size_t(r)].way) to = tried(s, l, j).from(line[size_t(r)].place - s.n);
            for (int i = 0; i < e - r; i++) {
                float key[WIDE], *k = head(r + i, H + j);
                if (f.nk) unit(k, f.nk + j * hd, k, hd, m.h.eps);
                rope(k, key, t[i][0], t[i][1], 16, hd);
                to.ks[i] = bytes(key, c.k, S, to.k + i * hd);
                to.vs[i] = bytes(head(r + i, H + G + j), c.v, S, to.v + i * hd);
            }
            put(c, s.record(l, line[size_t(r)].place / R), first, e - r, to);
        }
    }

    // Compact files: keys and values of one head as integers, before they are packed, and their scales.
    struct Rows {
        static constexpr size_t MOST = 2 * WIDE + 4; // bytes of a row

        static size_t size(int hd) { return size_t(2 * hd + 4); }

        int hd;
        int8_t *k, *v;
        float16_t *ks, *vs;

        Rows(uint8_t* p, int count, int dimensions) : hd(dimensions) {
            const size_t bytes = size_t(count) * size_t(hd);
            k = reinterpret_cast<int8_t*>(p);
            v = k + bytes;
            ks = reinterpret_cast<float16_t*>(v + bytes);
            vs = ks + count;
        }

        Rows from(int row) const {
            Rows o = *this;
            o.k += row * hd;
            o.v += row * hd;
            o.ks += row;
            o.vs += row;
            return o;
        }
    };

    void put(const Slot& c, uint8_t* record, int first, int rows, const Rows& from) const {
        float16_t* top = reinterpret_cast<float16_t*>(record + c.at);
        uint8_t* to = record + c.at + Slot::scales;
        std::copy_n(from.ks, rows, top + first);
        std::copy_n(from.vs, rows, top + R + first);
        for (int i = 0; i < S; to += c.k[i++].bytes)
            cache_write(c.k[i], to, first, rows, from.k + i * HD, false, size_t(hd));
        for (int i = 0; i < S; to += c.v[i++].bytes)
            cache_write(c.v[i], to, first, rows, from.v + i * HD, true, size_t(hd));
    }

    // Unpacks keys: [slices][16 groups][8 x 4 positions][4].
    void keys(const Slot& c, const uint8_t* p, int8_t* to) const {
        for (int i = 0; i < S; p += c.k[i++].bytes) cache_read(c.k[i], p, to + i * R * HD, {8 * 4 * R, 4 * R, 16});
    }

    // Unpacks values. They become a part of panels that are `half` bytes apart, with 32 dimensions each.
    void values(const Slot& c, const uint8_t* p, int8_t* to, size_t half) const {
        for (int i = 0; i < S; p += c.v[i++].bytes) cache_read(c.v[i], p, to + size_t(2 * i) * half, {half, 16, 4 * R});
    }

    // The keys and values of a pass with branches, until some are kept. Exact files: for every layer the scales of the
    // rows, then their integers.
    Rows tried(const zd_session& s, int l, int j) const {
        const size_t count = s.parent.size();
        return {s.tried.p + size_t(l * G + j) * count * Rows::size(hd), int(count), hd};
    }

    float* tried(const zd_session& s, int l) const {
        return reinterpret_cast<float*>(s.tried.p) + size_t(l) * s.parent.size() * size_t(1 + 2 * G * HD);
    }

    size_t room(int count) const { // for all of them
        return size_t(m.h.layers * count) * (m.compact ? size_t(G) * Rows::size(hd) : size_t(1 + 2 * G * HD) * 4);
    }

    // Exact files. A new record needs three steps, because its size depends on the content and the next one follows it.
    // First: the widths of the blocks.
    void measure(int l, int i) {
        const int r = run[size_t(i)], at = line[size_t(r)].place;
        uint8_t* o = &bits[size_t(i) * size_t(32 * G)];
        const uint8_t* old = at % R ? line[size_t(r)].s->record(l, at / R) : nullptr;
        for (int k = 0; k < 2 * G; k++, o += 16) {
            if (old)
                std::memcpy(o, section(old, k), 16);
            else
                std::memset(o, 9, 16);
            exact_widths(sums(r, k), run[size_t(i + 1)] - r, size_t(width), o);
        }
    }

    void places(int l) {
        for (size_t i = 0; i + 1 < run.size(); i++) {
            size_t all = Exact::head(G) + size_t(2 * G) * 16;
            for (int k = 0; k < 32 * G; k++) all += 16 * size_t(bits[i * size_t(32 * G) + size_t(k)]);
            const Line& a = line[size_t(run[i])];
            a.s->at(l, a.place / R + 1) = a.s->at(l, a.place / R) + uint32_t(all / 16);
        }
    }

    void write(int l, int i, Arena& a) {
        const int r = run[size_t(i)], c = run[size_t(i + 1)] - r, at = line[size_t(r)].place, first = at % R;
        const zd_session& s = *line[size_t(r)].s;
        uint8_t* o = s.record(l, at / R);
        if (first) std::memcpy(a.old, o, s.size(l, o));
        float* sc = reinterpret_cast<float*>(o);
        std::copy_n(&scale[size_t(r)], c, sc + first);
        std::fill(sc + first + c, sc + R, 0.f);
        uint32_t* to = reinterpret_cast<uint32_t*>(sc + R);
        to[0] = uint32_t(Exact::head(G) / 16);
        for (int k = 0; k < 2 * G; k++) {
            uint8_t* p = o + size_t(to[k]) * 16;
            uint32_t size = 1;
            const uint8_t* b = &bits[size_t(i) * size_t(32 * G) + size_t(16 * k)];
            for (int g = 0; g < 16; g++) size += b[g];
            to[k + 1] = to[k] + size;
            std::memcpy(p, b, 16);
            if (c == R) {
                exact_write(p, sums(r, k), size_t(width), k & 1);
                continue;
            }
            // The rows that were there.
            alignas(16) int32_t v[R * HD];
            if (first) exact_read(section(a.old, k), v, k & 1);
            for (int j = 0; j < c; j++) std::memcpy(v + (first + j) * HD, sums(r + j, k), HD * 4);
            std::memset(v + (first + c) * HD, 0, size_t(R - first - c) * HD * 4);
            exact_write(p, v, HD, k & 1);
        }
    }

    static const uint8_t* section(const uint8_t* record, int k) {
        return record + size_t(reinterpret_cast<const uint32_t*>(record + R * 4)[k]) * 16;
    }

    // The keys (even k) or values (odd k) of 32 positions in the exact cache. Returns their place, or room with a copy,
    // and the scales of the rows.
    const uint8_t* piece(const zd_session& s, int l, int panel, int k, float* sc, uint8_t* room) const {
        alignas(16) uint8_t top[(128 * 8 + 4 + R * 4 + 15) / 16 * 16];
        const uint8_t* o = s.read(l, panel, 0, Exact::head(G), top);
        const uint32_t* at = reinterpret_cast<const uint32_t*>(o + R * 4) + k;
        const F u = vdupq_n_f32(k & 1 ? m.l[size_t(l)].v : m.l[size_t(l)].k);
        for (int i = 0; i < R; i += 4)
            vst1q_f32(sc + i, vmulq_f32(vld1q_f32(reinterpret_cast<const float*>(o) + i), u));
        return s.read(l, panel, size_t(at[0]) * 16, size_t(at[1] - at[0]) * 16, room);
    }

    // The cache of a head lies in small pieces far apart, which the hardware does not foresee. Asks for the next one,
    // or for the share of a thread, and for the start of the record that follows.
    static void soon(const uint8_t* p, size_t bytes) {
        for (size_t i = 0; i < bytes; i += 64) __builtin_prefetch(p + i, 0, 2);
    }

    void ahead(const Look& o, int panel, int k, int part = 0, int parts = 1) const {
        if (panel >= o.panels || (o.s->file >= 0 && panel >= o.s->held)) return;
        const uint8_t* b = o.s->record(o.l, panel);
        const uint32_t* at = reinterpret_cast<const uint32_t*>(b + R * 4) + k;
        const size_t all = size_t(at[1] - at[0]) * 16;
        soon(b + size_t(at[0]) * 16 + all * size_t(part) / size_t(parts), all / size_t(parts));
        if (panel + 1 < o.panels) soon(o.s->record(o.l, panel + 1), Exact::head(G));
    }

    // keys [2][64][16], turned, or values [32][64].
    void floats(const zd_session& s, int l, int panel, int k, float* out) const {
        alignas(16) uint8_t room[Exact::PART];
        float sc[R];
        const uint8_t* p = piece(s, l, panel, k, sc, room);
        if (k & 1)
            exact_values(p, sc, out);
        else
            exact_keys(p, sc,
                       panel >= s.split ? s.turn + size_t(panel - s.split) * 2048
                                        : m.at<float>(m.h.turn) + size_t(panel) * 2048,
                       out);
    }

    // Reads scales of the compact cache.
    static void halves(const uint8_t* o, int first, float* to) {
        const float16_t* v = reinterpret_cast<const float16_t*>(o) + first;
        for (int i = 0; i < R; i += 4) vst1q_f32(to + i, load(v + i));
    }

    // Prepares a Look. Returns the bytes that it needs of room.
    size_t prepare(Look& o, int l, int r, int e, int j, int parts, uint8_t* room) const {
        const size_t Q = size_t((e - r) * group);
        uint8_t* p = room;
        const auto take = [&](size_t bytes) {
            uint8_t* at = p;
            p += (bytes + 63) / 64 * 64;
            return at;
        };
        o.s = line[size_t(r)].s;
        o.l = l;
        o.r = r;
        o.e = e;
        o.j = j;
        o.end = line[size_t(e - 1)].pos + 1;
        o.panels = (o.end + R - 1) / R;
        o.stride = size_t(o.panels) * R;
        o.parts = parts;
        o.left = parts;
        o.score = reinterpret_cast<float*>(take(Q * o.stride * 4));
        if (!m.compact) return size_t(p - room);
        o.scale = reinterpret_cast<float*>(take(o.stride * 4));
        o.digit = reinterpret_cast<int8_t*>(take(2 * Q * o.stride));
        o.sum = reinterpret_cast<int32_t*>(take(size_t(parts) * 2 * Q * size_t(hd) * 4));
        return size_t(p - room);
    }

    void scores(Look& o, int part, Arena& a) const {
        const int c = o.e - o.r, Q = c * group;
        if (!m.compact) {
            float* open = reinterpret_cast<float*>(a.open);
            for (int p = o.panels * part / o.parts; p < o.panels * (part + 1) / o.parts; p++) {
                ahead(o, p + 1, 2 * o.j);
                floats(*o.s, o.l, p, 2 * o.j, open);
                for (int i = 0; i < c; i++)
                    if (p * R < o.last(i)) {
                        const float* q = head(o.r + i, o.j * group);
                        float* to = o.score + size_t(i * group) * o.stride + p * R;
                        int g = 0;
                        for (; g + 3 <= group; g += 3)
                            neon_qk3(q + g * HD, open, 2, to + size_t(g) * o.stride, o.stride);
                        for (; g < group; g++) neon_qk1(q + g * HD, open, 2, to + size_t(g) * o.stride);
                    }
            }
            return;
        }
        // Queries and weights have 14 bits in two digits. 128 positions at a time, so the unpacked cache does not leave
        // the first level.
        const Slot& t = m.l[size_t(o.l)].slot[size_t(o.j)];
        const int all = (o.panels + C - 1) / C;
        alignas(64) int8_t open[C * R * WIDE], q[2 * Look::MOST * WIDE];
        alignas(16) uint8_t room[Slot::scales + 16 * 256];
        float unit[Look::MOST], ks[C * R];
        for (int h = 0; h < Q; h++)
            unit[h] = digits(head(o.r + h / group, o.j * group + h % group), q + h * hd, q + (Q + h) * hd, hd);
        if (!part) std::copy_n(unit, Q, o.unit);
        for (int p = all * part / o.parts * C; p < std::min(o.panels, all * (part + 1) / o.parts * C); p += C) {
            const int u = std::min(C, o.panels - p);
            for (int i = 0; i < u; i++) {
                const uint8_t* b = o.s->read(o.l, p + i, t.at, Slot::scales + size_t(t.keys), room);
                halves(b, 0, ks + i * R);
                halves(b, R, o.scale + (p + i) * R);
                keys(t, b + Slot::scales, open + i * R * hd);
            }
            neon_scores(q, 2 * Q, size_t(hd), size_t(hd), open, size_t(R * hd), size_t(u), a.acc, C * R);
            for (int h = 0; h < Q; h++) {
                int32_t *hi = a.acc + h * C * R, *lo = hi + Q * C * R;
                for (int i = 0; i < u * R; i += 4)
                    vst1q_s32(lo + i, vmlaq_n_s32(vld1q_s32(lo + i), vld1q_s32(hi + i), 128));
                rescale(lo, ks, o.score + size_t(h) * o.stride + p * R, u * R);
            }
        }
    }

    void weights(Look& o) const {
        const int Q = (o.e - o.r) * group;
        for (int h = 0; h < Q; h++) {
            float* v = o.score + size_t(h) * o.stride;
            const int t = o.last(h / group);
            if (m.compact) {
                o.unit[h] = weigh(v, o.scale, t, (o.end + 3) & ~3, o.unit[h] * root, o.digit + size_t(h) * o.stride,
                                  o.digit + size_t(Q + h) * o.stride);
                continue;
            }
            softmax(v, t, t, ALPHA);
            std::memset(head(o.r + h / group, o.j * group + h % group), 0, HD * 4);
        }
    }

    void sums(Look& o, int part) const {
        const int c = o.e - o.r, Q = c * group;
        if (!m.compact) { // at most four parts
            alignas(16) uint8_t room[Exact::PART];
            float sc[R];
            Want want[Look::MOST];
            for (int p = 0; p < o.panels; p++) {
                ahead(o, p + 1, 2 * o.j + 1, part, o.parts);
                const uint8_t* b = piece(*o.s, o.l, p, 2 * o.j + 1, sc, room);
                int k = 0;
                for (int h = 0; h < Q; h++)
                    if (const int t = std::min(R, o.last(h / group) - p * R); t > 0)
                        want[k++] = {o.score + size_t(h) * o.stride + p * R, size_t(t),
                                     head(o.r + h / group, o.j * group + h % group)};
                exact_sums(b, sc, 4 * part / o.parts, 4 * (part + 1) / o.parts, want, k);
            }
            return;
        }
        const Slot& t = m.l[size_t(o.l)].slot[size_t(o.j)];
        const size_t from = t.at + Slot::scales + size_t(t.keys);
        const int all = (o.panels + C - 1) / C, len = (o.end + 3) & ~3;
        alignas(64) int8_t open[C * R * WIDE];
        alignas(16) uint8_t room[16 * 256];
        alignas(16) int32_t y[2 * Look::MOST * WIDE];
        int32_t* sum = o.sum + size_t(part * 2 * Q * hd);
        std::fill_n(sum, 2 * Q * hd, 0);
        for (int p = all * part / o.parts * C; p < std::min(o.panels, all * (part + 1) / o.parts * C); p += C) {
            for (int i = 0; i < std::min(C, o.panels - p); i++)
                values(t, o.s->read(o.l, p + i, from, size_t(t.values), room), open + i * R * R, C * R * R);
            neon_scores(o.digit + p * R, 2 * Q, size_t(std::min(C * R, len - p * R)), o.stride, open, C * R * R,
                        size_t(2 * S), y, size_t(hd));
            for (int i = 0; i < 2 * Q * hd; i += 4) vst1q_s32(sum + i, vaddq_s32(vld1q_s32(sum + i), vld1q_s32(y + i)));
        }
    }

    void finish(Look& o) const {
        if (!m.compact) return;
        const int Q = (o.e - o.r) * group, all = 2 * Q * hd;
        for (int k = 1; k < o.parts; k++)
            for (int i = 0; i < all; i += 4)
                vst1q_s32(o.sum + i, vaddq_s32(vld1q_s32(o.sum + i), vld1q_s32(o.sum + k * all + i)));
        for (int h = 0; h < Q; h++)
            merge(o.sum + h * hd, o.sum + (Q + h) * hd, o.unit[h], head(o.r + h / group, o.j * group + h % group), hd);
    }

    // Is this the faster way for so many rows?
    bool light(int count) const { return count <= (m.compact ? 2 : 4) && count * group <= Look::MOST; }

    // More rows use the matrix unit. Exact files: keys and values are unpacked for 256 positions at a time.
    void attention(int l, int r, int e, int j, Arena& a) {
        const int c = e - r;
        const bool tree = line[size_t(r)].way;
        if (light(c) && !total && !tree && !(m.compact && m.flags & ZD_SCALAR)) {
            Look o;
            prepare(o, l, r, e, j, 1, a.share);
            scores(o, 0, a);
            weights(o);
            sums(o, 0);
            finish(o);
            return;
        }
        if (m.compact) {
            recall(l, r, e, j, a);
            return;
        }
        const zd_session& s = *line[size_t(r)].s;
        const int end = line[size_t(e - 1)].place + 1, panels = (end + R - 1) / R;
        const size_t stride = size_t(panels) * R, one = stride * R;
        const auto last = [&](int i) { return line[size_t(r + i)].pos + 1; };
        const int common = tree ? s.n : end; // what all rows see
        float* open = reinterpret_cast<float*>(a.open);
        const Isa& u = c == 1 ? *neon_isa() : *m.isa;
        constexpr int B = CHUNK / R;
        for (int h = 0; h < group; h++)
            for (int i = 0; i < c; i++) {
                const float* q = head(r + i, j * group + h);
                for (int d = 0; d < HD; d++) a.q[(h * HD + d) * R + i] = q[d];
            }
        for (int p = 0; p < panels; p += B) {
            const int v = std::min(B, panels - p);
            for (int i = 0; i < v; i++) floats(s, l, p + i, 2 * j, open + i * R * HD);
            for (int h = 0; h < group; h++)
                u.qk(a.q + h * HD * R, c, open, size_t(2 * v), a.score + size_t(h) * one + p * R, stride);
        }
        for (int h = 0; h < group; h++)
            for (int i = 0; i < c; i++) {
                float* p = a.score + size_t(h) * one + size_t(i) * stride;
                const int t = last(i), longest = last(std::min(c, i / 16 * 16 + 16) - 1);
                if (tree) gather(line[size_t(r + i)], p + s.n, p + s.n);
                softmax(p, t, total ? total : t, ALPHA);
                if (!tree) std::fill(p + t, p + longest, 0.f);
            }
        for (int p = 0; p * R < common; p += B) {
            const int v = std::min(B, panels - p);
            for (int i = 0; i < v; i++) floats(s, l, p + i, 2 * j + 1, open + i * R * HD);
            for (int h = 0; h < group; h++)
                for (int i = 0; i < c; i += 16) {
                    const int k = std::min(16, c - i), t = std::min({CHUNK, last(i + k - 1) - p * R, common - p * R});
                    if (t > 0)
                        u.pv(a.score + size_t(h) * one + size_t(i) * stride + p * R, stride, k, open, size_t(t),
                             a.y + (h * R + i) * HD, a.tmp,
                             !p      ? FIRST
                             : total ? ADD
                                     : GO_ON);
                }
        }
        if (tree) alone(l, r, e, j, a, one, stride);
        for (int h = 0; h < group; h++)
            for (int i = 0; i < c; i++) std::memcpy(head(r + i, j * group + h), a.y + (h * R + i) * HD, HD * 4);
    }

    // Numbers of the places after the history: moves those of the own way together.
    static void gather(const Line& q, const float* from, float* to) {
        const int first = q.s->n;
        for (int i = 0; i <= q.pos - first; i++) to[i] = from[q.way[i] - first];
    }

    // Exact files: every row adds the values on its own way, in the order of the text.
    void alone(int l, int r, int e, int j, Arena& a, size_t one, size_t stride) const {
        const zd_session& s = *line[size_t(r)].s;
        float* open = reinterpret_cast<float*>(a.open);
        const int from = s.split * R, panels = (line[size_t(e - 1)].place + R) / R - s.split;
        for (int i = 0; i < panels; i++) floats(s, l, s.split + i, 2 * j + 1, open + i * R * HD);
        for (int i = 0; i < e - r; i++) {
            const Line& q = line[size_t(r + i)];
            alignas(16) float v[R * HD];
            for (int p = s.n, k; p <= q.pos; p += k) {
                k = std::min(R, q.pos + 1 - p);
                for (int d = 0; d < k; d++) std::memcpy(v + d * HD, open + (q.way[p - s.n + d] - from) * HD, HD * 4);
                for (int h = 0; h < group; h++)
                    neon_isa()->pv(a.score + size_t(h) * one + size_t(i) * stride + p, stride, 1, v, size_t(k),
                                   a.y + (h * R + i) * HD, a.tmp, p ? GO_ON : FIRST);
            }
        }
    }

    // Compact files. Scores and weighted sums are exact integers, so the core and the tiles of the matrix unit cannot
    // differ. Unpacked keys act as a weight matrix with one column per position, values as one with one input per
    // position.
    void recall(int l, int r, int e, int j, Arena& a) {
        const zd_session& s = *line[size_t(r)].s;
        const Slot& c = m.l[size_t(l)].slot[size_t(j)];
        int8_t* digit = reinterpret_cast<int8_t*>(a.codes);
        const int k = e - r, end = line[size_t(e - 1)].place + 1, panels = (end + R - 1) / R, len = (end + 3) & ~3;
        const size_t stride = size_t(panels) * R, half = stride * R, L = size_t(len);
        const auto last = [&](int i) { return line[size_t(r + i)].pos + 1; };
        int8_t *key = a.open, *val = key + size_t(2 * S) * half;
        float *ks = reinterpret_cast<float*>(val + size_t(2 * S) * half), *vs = ks + stride;
        alignas(16) uint8_t room[Slot::scales + 2 * 16 * 256];
        for (int p = 0; p < panels; p++) {
            const uint8_t* o = s.read(l, p, c.at, c.bytes(), room);
            halves(o, 0, ks + p * R);
            halves(o, R, vs + p * R);
            keys(c, o + Slot::scales, key + p * R * hd);
            values(c, o + Slot::scales + c.keys, val + p * R * R, half);
        }
        for (int h = j * group; h < (j + 1) * group; h++)
            for (int i = 0; i < k; i += R / 2) {
                const int u = std::min(R / 2, k - i);
                float qs[R / 2];
                for (int b = 0; b < u; b++)
                    qs[b] = digits(head(r + i + b, h), digit + 2 * b * hd, digit + (2 * b + 1) * hd, hd);
                m.isa->pack(a.codes, 2 * u, size_t(hd), a.packed);
                for (int p = 0; p < panels; p += 8) {
                    const int v = std::min(8, panels - p);
                    m.isa->pairs(a.packed, 2 * u, size_t(hd), key + p * R * hd, size_t(v), a.acc);
                    for (int g = 0; g < v; g++)
                        for (int b = 0; b < u; b++)
                            rescale(a.acc + (g * (R / 2) + b) * R, ks + (p + g) * R,
                                    a.score + size_t(b) * stride + (p + g) * R, R);
                }
                for (int b = 0; b < u; b++) {
                    float* p = a.score + size_t(b) * stride;
                    const Line& q = line[size_t(r + i + b)];
                    const int t = last(i + b);
                    int8_t *hi = digit + size_t(2 * b) * L, *lo = hi + L;
                    if (!q.way) {
                        qs[b] = weigh(p, vs, t, len, qs[b] * root, hi, lo);
                        continue;
                    }
                    // As if the other rows were not there. Then the weights go to the places of the values.
                    float own[ROWS];
                    std::copy(vs + s.n, vs + end, own);
                    gather(q, p + s.n, p + s.n);
                    gather(q, own, vs + s.n);
                    qs[b] = weigh(p, vs, t, len, qs[b] * root, hi, lo);
                    std::copy_n(own, end - s.n, vs + s.n);
                    for (int8_t* to : {hi, lo}) {
                        int8_t moved[ROWS];
                        std::copy(to + s.n, to + t, moved);
                        std::fill(to + s.n, to + len, int8_t(0));
                        for (int d = 0; d < t - s.n; d++) to[q.way[d]] = moved[d];
                    }
                }
                m.isa->pack(a.codes, 2 * u, L, a.packed);
                for (int d = 0; d < 2 * S; d++) {
                    m.isa->scores(a.packed, 2 * u, L, val + size_t(d) * half, 1, a.acc);
                    for (int b = 0; b < u; b++)
                        merge(a.acc + 2 * b * R, a.acc + (2 * b + 1) * R, qs[b], head(r + i + b, h) + d * R, R);
                }
            }
    }

    void attend(int l, bool disk) {
        const int looks = (int(run.size()) - 1) * G, T = z.pool.size();
        // The longest ones first.
        if (!direct || !light(n) || total || disk || !branch.empty() || looks % T == 0 || line[0].pos < 256) {
            z.pool.run(looks, [&](int i, int id) {
                i = looks - 1 - i;
                attention(l, run[size_t(i / G)], run[size_t(i / G + 1)], i % G, z.arena[size_t(id)]);
            });
            return;
        }
        // Enough parts for all threads, and small ones if there are slow cores.
        const int parts = looks * 2 < T ? PARTS : T > 2 ? 4 : 2, less = m.compact ? parts : std::min(parts, 4);
        if (!look) look.reset(new Look[size_t(looks)]);
        uint8_t* room = z.arena[0].share;
        for (int i = 0; i < looks; i++)
            room += prepare(look[i], l, run[size_t(i / G)], run[size_t(i / G + 1)], i % G, parts, room);
        const auto share = [&](int count, auto&& f, auto&& end) {
            z.pool.run(looks * count, [&](int i, int id) {
                Look& o = look[i / count];
                f(o, i % count, z.arena[size_t(id)]);
                if (o.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    o.left = o.parts = less;
                    end(o);
                }
            });
        };
        share(parts, [&](Look& o, int part, Arena& a) { scores(o, part, a); }, [&](Look& o) { weights(o); });
        share(less, [&](Look& o, int part, Arena&) { sums(o, part); }, [&](Look& o) { finish(o); });
    }

    // Room for the rows. Called after every change of them.
    void count() {
        n = int(line.size());
        direct = n <= FEW && !(m.flags & ZD_SCALAR);
        range.resize(size_t(n));
        scale.resize(size_t(n));
        shift.resize(size_t(n));
        reach.resize(size_t(n) * z.arena.size());
        run.clear();
        for (int r = 0; r < n; r++)
            if (!r || line[size_t(r)].s != line[size_t(r - 1)].s ||
                line[size_t(r)].place / R != line[size_t(r - 1)].place / R)
                run.push_back(r);
        run.push_back(n);
        if (!m.compact) bits.resize(run.size() * size_t(32 * G));
    }

    // Nothing follows the last layer: only rows with a result go on after their cache rows.
    void results() {
        size_t k = 0;
        for (size_t r = 0; r < line.size(); r++)
            if (line[r].hidden) {
                if (k < r) {
                    line[k] = line[r];
                    std::memcpy(x + k * size_t(D), x + r * size_t(D), size_t(D) * 4);
                    std::memcpy(w + k * size_t(width), w + r * size_t(width), size_t(A) * 4);
                }
                k++;
            }
        line.resize(k);
        count();
    }

    // Exact files: keeps the new keys and values. All: copies the record that is not full.
    void enter(int l, Branch& b) {
        zd_session& s = *b.s;
        for (int i = 0; i < b.count && !m.compact; i++) {
            float* to = tried(s, l);
            to[i] = scale[size_t(b.first + i)];
            std::memcpy(to + b.count + size_t(i) * size_t(2 * G * HD), head(b.first + i, H), size_t(2 * G * HD) * 4);
        }
        if (!(s.n % R)) return;
        const uint8_t* o = s.own(l, s.split);
        std::memcpy(s.side, o, s.size(l, o));
        if (!m.compact) b.size = s.at(l, s.split + 1);
    }

    void pass(Spill* spill, const int32_t* cancel) {
        const int L = int(m.h.layers), qp = A / R;
        if (m.feed) m.feed->start(0);
        for (int l = 0; l < L; l++) {
            need(!(cancel && __atomic_load_n(cancel, __ATOMIC_RELAXED)), "cancelled");
            need(l != 1 || !m.fault.exchange(false, std::memory_order_relaxed), "interrupted");
            Layer& f = m.l[size_t(l)];
            m.enter(l);
            if (l) foresee(l);
            input(l, false);
            need(!broken, "the weight file is damaged or cannot be read");
            product(f.m[0], 1, [&](int p, Arena& a, int r, int c) {
                float* o = head(r, 0) + p * R;
                const float s = m.compact ? 1.f : f.q;
                if (m.compact || p < qp) {
                    times(f.m[0], p, a, r, c, s, s, o, width, false);
                    return;
                }
                dots(f.m[0], p, a, r, c);
                neon_whole(a.acc, c, direct ? nullptr : a.sum, &shift[size_t(r)], reinterpret_cast<int32_t*>(o),
                           size_t(width));
            });
            if (!l) foresee(l); // its rows have come from the token table just now
            if (spill) spill->acquire(l);
            for (Branch& b : branch) enter(l, b);
            const int runs = int(run.size()) - 1;
            each(runs, [&](int i, Arena&) {
                turn(l, run[size_t(i)], run[size_t(i + 1)]);
                if (!m.compact) measure(l, i);
            });
            if (!m.compact) {
                places(l);
                each(runs, [&](int i, Arena& a) { write(l, i, a); });
            }
            if (l + 1 == L && !total) results();
            attend(l, spill);
            // The size that the session knows is that of its own record.
            if (!m.compact)
                for (Branch& b : branch)
                    if (b.s->n % R) b.s->at(l, b.s->split + 1) = b.size;
            if (spill) spill->release(l);
            if (!n) return;
            encode(A, width, [&](int r, int c, Arena&, Range* v) {
                for (int i = 0; i < c; i++) {
                    float* b = head(r + i, 0);
                    if (m.compact)
                        for (int d = 0; d < A; d += 4)
                            vst1q_f32(b + d, vsubq_f32(vmulq_f32(vld1q_f32(b + d), load(f.ao + d)), load(f.zo + d)));
                    v[i] = span(b, A);
                }
                return head(r, 0);
            });
            product(f.m[1], 1, [&](int p, Arena& a, int r, int c) {
                times(f.m[1], p, a, r, c, f.so, f.so, x + size_t(r) * size_t(D) + p * R, D, true);
            });
            copied = plain;
            input(l, true);
            copied = false;
            if (m.h.experts) {
                experts(l);
                need(!broken, "an expert in the weight file is damaged or cannot be read");
                continue;
            }
            std::fill(reach.begin(), reach.end(), Extent{vdupq_n_f32(0), vdupq_n_f32(0)});
            // A panel holds 16 gate columns and the 16 matching up columns.
            product(f.m[2], 2, [&](int p, Arena& a, int r, int c) {
                times(f.m[2], p, a, r, c, f.g, f.u, a.row, R, false);
                Extent* v = &reach[size_t(&a - z.arena.data()) * size_t(n) + size_t(r)];
                for (int i = 0; i < c; i++)
                    gate(a.row + i * R, f.zd ? f.zd + p * 16 : nullptr, w + size_t(r + i) * size_t(M) + p * 16, v[i]);
            });
            encode(M, M, [&](int r, int c, Arena&, Range* v) {
                for (int i = 0; i < c; i++) {
                    Extent y = reach[size_t(r + i)];
                    for (size_t t = size_t(n + r + i); t < reach.size(); t += size_t(n)) {
                        y.lo = vminq_f32(y.lo, reach[t].lo);
                        y.hi = vmaxq_f32(y.hi, reach[t].hi);
                    }
                    v[i] = {vminvq_f32(y.lo), vmaxvq_f32(y.hi)};
                }
                return w + size_t(r) * size_t(M);
            });
            product(f.m[3], 1, [&](int p, Arena& a, int r, int c) {
                times(f.m[3], p, a, r, c, f.d, f.d, x + size_t(r) * size_t(D) + p * R, D, true);
            });
        }
        for (int r = 0; r < n; r++)
            if (float* o = line[size_t(r)].hidden) {
                Range v;
                norm(x + size_t(r) * size_t(D), m.at<float>(m.h.norm), o, 1, D, m.h.eps, &v);
            }
    }

    // From the beginning to the end of a pass the buffer for experts gives nothing back to the system.
    struct Turn {
        Store* store;

        Turn(Store* s, int rows) : store(s) {
            if (store) store->clear(rows);
        }
        ~Turn() {
            if (store) store->rest();
        }
    };

    // The pass on a GPU. The table of the input tokens stays in the file, so its rows come from here.
    void graphics(const int32_t* cancel) {
        Gpu& gpu = *m.card->operator->();
        n = int(line.size());
        const size_t wide = size_t(D), all = 2 * size_t(n) * wide * 4;
        if (z.work.n < all) z.work = Map(all);
        x = reinterpret_cast<float*>(z.work.p);
        float* last = x + size_t(n) * wide;
        z.pool.run((n + 15) / 16, [&](int i, int) {
            try {
                for (int r = 16 * i; r < std::min(n, 16 * i + 16); r++)
                    token(line[size_t(r)].token, x + size_t(r) * wide);
            } catch (...) {
                broken = true;
            }
        });
        need(!broken, "the weight file is damaged or cannot be read");
        const Turn turn(m.store.get(), n);
        std::vector<GpuRow> row;
        for (int r = 0; r < n; r++) {
            const Line& q = line[size_t(r)];
            row.push_back({q.s->cache, q.pos, q.place, q.way ? q.s->n : q.pos, q.way,
                           q.hidden ? last + size_t(r) * wide : nullptr});
        }
        for (int at = 0, c; at < n; at += c) {
            c = std::min(gpu.rows(), n - at);
            sure(gpu.pass(row.data() + at, c, x + size_t(at) * wide, cancel));
        }
        Range v;
        for (int r = 0; r < n; r++)
            if (float* o = line[size_t(r)].hidden)
                norm(last + size_t(r) * wide, m.at<float>(m.h.norm), o, 1, D, m.h.eps, &v);
    }

    // Runs the pass for the rows in line. Rows of a session follow each other.
    void go(const int32_t* cancel) {
        if (m.card) return graphics(cancel);
        int far = 0;
        for (auto& i : line) far = std::max(far, i.pos + 1);
        m.reach(far);
        // Single tokens need little memory.
        count();
        if (direct && z.big) {
            z.work = Map();
            for (auto& a : z.arena) a.raw.clear();
        }
        z.big = !direct;
        const size_t N = size_t(n), own = N * size_t(D) * 4, wide = N * size_t(std::max(width, M)) * 4,
                     packed = direct ? 0 : (N + R - 1) / R * R * size_t(std::max({D, M, A})),
                     also = m.h.experts && !direct ? N * size_t(D) : 0, all = own + wide + packed + also + spare(N);
        if (z.work.n < all) z.work = Map(all);
        x = reinterpret_cast<float*>(z.work.p);
        w = reinterpret_cast<float*>(z.work.p + own);
        codes = z.work.p + own + wide;
        plain = also ? codes + packed : nullptr;
        extra = codes + packed + also;
        const Turn turn(m.store.get(), n);

        struct Undo {
            std::vector<Branch>& branch;

            ~Undo() {
                for (Branch& b : branch) b.s->split = zd_session::NONE;
            }
        } undo{branch};

        Map side = aside();
        store(true, [&](Spill* spill) { pass(spill, cancel); });
    }

    // Working space for experts: scores, choice and shares, and for a few rows the hidden units with their codes and all
    // results. The last layer of a long pass can have a few rows.
    size_t spare(size_t N) const {
        const size_t E = size_t(m.h.experts), K = size_t(m.h.top);
        return E ? N * (E + 2 * K) * 4 + std::min(N, size_t(FEW)) * (K * size_t(7 * M + 4 * D) +
                                                                     size_t(AHEAD) * (size_t(7 * D) + 4 * E + 8 * K))
                 : 0;
    }

    // f(spill) while the temporary files are in use. f(null): all records are in memory.
    template <class Fn> void store(bool read, Fn&& f) {
        Spill* spill = m.spill.get();
        if (!spill) {
            f(spill);
            return;
        }

        struct Part {
            zd_session* s;
            int first, count; // new records, none with branches
        };

        std::vector<Part> part;
        for (size_t r = 0, e; r < line.size(); r = e) {
            for (e = r + 1; e < line.size() && line[e].s == line[r].s;) e++;
            part.push_back({line[r].s, line[r].pos, line[r].way ? 0 : int(e - r)});
        }
        for (const Part& p : part) p.s->hold(p.first + p.count);
        if (std::all_of(part.begin(), part.end(), [](const Part& p) { return p.first + p.count <= p.s->held * R; })) {
            for (const Part& p : part) {
                need(p.first == p.s->stored, "unexpected position");
                p.s->sealed = 0;
            }
            f(nullptr);
            for (const Part& p : part) p.s->stored = p.first + p.count;
            return;
        }
        std::exception_ptr error;
        try {
            for (const Part& p : part) spill->begin(p.s, p.first, p.count, read);
            spill->run();
            f(spill);
        } catch (...) {
            error = std::current_exception();
        }
        spill->end(!error);
        if (error) std::rethrow_exception(error);
    }

    // The memory for the records of all branches and, in exact files, for what their keys are turned by.
    Map aside() {
        const auto panels = [](const Branch& b) { return size_t((b.s->n + b.count + R - 1) / R - b.s->n / R); };
        constexpr size_t TURN = 2048;
        size_t bytes = 0;
        for (Branch& b : branch) bytes += panels(b) * (m.most + (m.compact ? 0 : TURN * 4) + 64);
        Map all(bytes);
        uint8_t* p = all.p;
        for (Branch& b : branch) {
            zd_session& s = *b.s;
            const size_t c = panels(b);
            s.tried = Map(room(b.count));
            if (!m.compact) {
                float* to = reinterpret_cast<float*>(p);
                const float* from = m.at<float>(m.h.turn);
                const auto spot = [](int i) { return size_t(i / 16 * 1024 + i % 16); };
                const int start = s.n / R * R;
                for (int i = start; i < s.n + b.count; i++) {
                    const int pos = i < s.n ? i : line[size_t(b.first + i - s.n)].pos;
                    for (size_t d = 0; d < 64; d++) to[spot(i - start) + d * 16] = from[spot(pos) + d * 16];
                }
                s.turn = to;
                p += c * TURN * 4;
            }
            s.side = p;
            s.split = s.n / R;
            p += (c * m.most + 63) / 64 * 64;
        }
        return all;
    }

    void append(zd_session& s, const int64_t* ids, int count, float* hidden, const int32_t* cancel) {
        // Ends with a panel of cache rows, except for the last one.
        for (int at = 0, c; at < count; at += c) {
            c = std::min(m.batch - (s.n + at) % R, count - at);
            line.clear();
            for (int i = at; i < at + c; i++)
                line.push_back({&s, s.n + i, ids[i], i == count - 1 ? hidden : nullptr, s.n + i});
            go(cancel);
        }
    }

    // parent: see zd_run_tree, or null.
    void lanes(const zd_lane* v, const int32_t* parent, int count) {
        for (int i = 0, k = 0; i < count; i++) {
            k = i && v[i - 1].session == v[i].session ? k + 1 : 0;
            line.push_back({v[i].session, v[i].session->n + k, v[i].token, v[i].hidden, v[i].session->n + k});
        }
        if (parent)
            for (int i = 0, e; i < count; i = e) {
                for (e = i + 1; e < count && v[e].session == v[i].session;) e++;
                if (parent[i] == -1) grow(parent, i, e - i);
            }
        go(nullptr);
    }

    void grow(const int32_t* parent, int first, int count) {
        zd_session& s = *line[size_t(first)].s;
        branch.push_back({&s, first, count});
        ways.reserve(line.size() * (line.size() + 1) / 2); // so nothing moves
        for (int i = first; i < first + count; i++) {
            Line& q = line[size_t(i)];
            const int* way = ways.data() + ways.size();
            if (i > first) {
                const Line& before = line[size_t(parent[i])];
                q.pos = before.pos + 1;
                ways.insert(ways.end(), before.way, before.way + (q.pos - s.n));
            }
            ways.push_back(q.place);
            q.way = way;
            s.parent.push_back(i > first ? parent[i] - first : -1);
        }
    }

    // Appends rows of the last pass with branches, whose keys and values are known.
    void keep(zd_session& s, const int32_t* row, int rows) {
        for (int i = 0; i < rows; i++) line.push_back({&s, s.n + i, 0, nullptr, s.n + i});
        count();
        const size_t all = size_t(n) * size_t(width) * 4, step = size_t(2 * G * HD);
        if (!m.compact && z.work.n < all) z.work = Map(all);
        w = reinterpret_cast<float*>(z.work.p);
        store(false, [&](Spill* spill) {
            for (int l = 0; l < int(m.h.layers); l++) {
                if (spill) spill->acquire(l);
                const int runs = int(run.size()) - 1;
                if (m.compact) {
                    for (int i = 0; i < runs; i++) collect(s, l, row, run[size_t(i)], run[size_t(i + 1)]);
                } else {
                    const float* from = tried(s, l);
                    for (int i = 0; i < n; i++) {
                        scale[size_t(i)] = from[row[i]];
                        std::memcpy(head(i, H), from + s.parent.size() + size_t(row[i]) * step, step * 4);
                    }
                    for (int i = 0; i < runs; i++) measure(l, i);
                    places(l);
                    each(runs, [&](int i, Arena& a) { write(l, i, a); });
                }
                if (spill) spill->release(l);
            }
        });
    }

    void collect(const zd_session& s, int l, const int32_t* row, int r, int e) {
        const int at = line[size_t(r)].place;
        for (int j = 0; j < G; j++) {
            alignas(16) uint8_t room[R * Rows::MOST];
            const Rows to(room, R, hd), all = tried(s, l, j);
            for (int i = r; i < e; i++) {
                const Rows one = all.from(row[i]);
                std::memcpy(to.k + (i - r) * hd, one.k, size_t(hd));
                std::memcpy(to.v + (i - r) * hd, one.v, size_t(hd));
                to.ks[i - r] = *one.ks;
                to.vs[i - r] = *one.vs;
            }
            put(m.l[size_t(l)].slot[size_t(j)], s.record(l, at / R), at % R, e - r, to);
        }
    }

    // Every activation tensor has one scale for the whole prompt.
    void prompt(zd_session& s, const int64_t* ids, int count, float* hidden, const int32_t* cancel) {
        total = count;
        for (int i = 0; i < count; i++) line.push_back({&s, i, ids[i], i == count - 1 ? hidden : nullptr, i});
        go(cancel);
    }
};

void finite(const float* x, int64_t n) {
    for (int64_t i = 0; i < n; i++) need(std::isfinite(x[i]), "nonfinite result");
}
} // namespace

float zd_model::column(const Matrix& w, int spot, int16_t* row) const {
    const int p = spot / R;
    Tree t = w.t;
    t.base = base;
    if (feed) { // the part of the table with this panel may not be in memory
        t.base = nullptr;
        if (!w.part.empty())
            t.base = feed->kept(
                std::find_if(w.part.begin(), w.part.end(), [&](const Part& x) { return p < x.last; })->piece);
        if (!t.base) {
            thread_local Map raw;
            const Piece one{w.start(p), w.start(p + 1)};
            if (raw.n < room(one)) raw = Map(room(one));
            t.base = load(feed->fd(), one, raw.p);
        }
    }
    const Names* o = reinterpret_cast<const Names*>(t.base + w.start(p));
    if (w.part.empty()) { // it was not checked when the file was opened
        uint32_t sum;
        std::memcpy(&sum, o->norm, 4);
        const uint8_t* from = reinterpret_cast<const uint8_t*>(o->scale);
        need(tree_check(t, p, w.start(p), w.start(p + 1)) &&
                 checksum(from, size_t(t.base + w.start(p + 1) - from)) == sum,
             "the weight file is damaged: a part of the token table is wrong");
    }
    tree_rows(t, p, spot % R, 1, row);
    return compact ? float(o->scale[spot % R]) * w.unit : 1.f;
}

// Likely tokens after the last ones, the best one first. The longest context that the table knows comes first, and the
// shorter ones share what its tokens leave.
int zd_model::likely(const int64_t* end, int count, Likely* out, int room, float lowest) const {
    if (!guesses.pages || count < 1) return 0;
    const uint64_t a = uint64_t(end[-1]), b = count > 1 ? uint64_t(end[-2]) << 20 | a : 0,
                   c = count > 2 ? uint64_t(end[-3]) << 40 | b : 0;
    const int bits = int(guesses.bits);
    alignas(GuessFile::PAGE) uint8_t copy[GuessFile::PAGE];
    const auto mix = [](uint64_t order, uint64_t z) {
        z |= order << 60;
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ z >> 27) * 0x94D049BB133111EBull;
        return z ^ z >> 31;
    };
    const auto page = [&](uint64_t code) {
        const int64_t at = 1 + int64_t((code >> 32) * guesses.pages >> 32);
        if (hint) return hint + at * GuessFile::PAGE;
        transfer(feed->fd(), false, copy, GuessFile::PAGE, (h.guess + at) * GuessFile::PAGE,
                 "cannot read the weight file");
        return static_cast<const uint8_t*>(copy);
    };
    Likely all[3 * GuessFile::SLOTS];
    int n = 0;
    float left = 1;
    const auto add = [&](const uint8_t* p, uint64_t code) {
        const uint32_t *e = reinterpret_cast<const uint32_t*>(p) + code % GuessFile::SETS * GuessFile::SLOTS,
                       check = uint32_t(code >> 6) & ((1u << (29 - bits)) - 1);
        float sum = 0;
        for (int i = 0; i < GuessFile::SLOTS && e[i]; i++) {
            const int64_t token = e[i] & ((1u << bits) - 1);
            if (e[i] >> (bits + 3) != check || token >= h.vocab) continue;
            const float x = (float(e[i] >> bits & 7) + .5f) * .125f;
            sum += x;
            Likely* old = std::find_if(all, all + n, [&](const Likely& v) { return v.token == token; });
            if (old == all + n) all[n++] = {token, 0};
            old->chance += left * x;
        }
        left *= std::max(0.f, 1 - sum);
    };
    if (count > 1) {
        const uint64_t two = mix(2, b);
        const uint8_t* p = page(two);
        if (count > 2) add(p, mix(3, c));
        add(p, two);
    }
    const uint64_t one = mix(1, a);
    if (hint || left > lowest) add(page(one), one);
    std::sort(all, all + n, [](const Likely& x, const Likely& y) {
        return x.chance > y.chance || (x.chance == y.chance && x.token < y.token);
    });
    n = std::min(n, room);
    std::copy_n(all, n, out);
    return n;
}

void zd_model::enter(int i) {
    const Layer& y = l[size_t(i)];
    if (feed) std::memcpy(front.p, feed->take(y.m[0].part[0].piece) + y.front, vectors);
}

void zd_model::reach(int positions) {
    if (compact || !feed || positions <= turned) return;
    const int to = std::min(int(h.positions + 15) / 16 * 16, (positions + 127) / 128 * 128);
    const int64_t at = h.turn + int64_t(turned) * 256;
    transfer(feed->fd(), false, const_cast<uint8_t*>(base) + at, size_t(to - turned) * 256, at,
             "cannot read the weight file");
    turned = to;
}

// memory: limit for weights and working space in bytes, 0 for none. Without a limit the file is mapped, so its pages
// belong to the system and all processes share them. Otherwise some weights stay in memory and the others are read in
// every pass.
void zd_model::open(const char* path, int64_t memory, bool graphics) {
    struct Handle {
        int n;

        ~Handle() {
            if (n >= 0) ::close(n);
        }
    } f{::open(path, O_RDONLY | O_CLOEXEC)};
    struct stat s;
    need(f.n >= 0, "cannot open the weight file");
    alignas(64) uint8_t top[HEAD];
    need(!fstat(f.n, &s) && S_ISREG(s.st_mode) && s.st_size >= HEAD && pread(f.n, top, HEAD, 0) == HEAD,
         "cannot read the weight file");
    std::memcpy(&h, top, sizeof h);
    const bool large = h.kind == 2;
    need(!std::memcmp(h.magic, "ZDARBOR", 8) && (large ? h.version == 6 || h.version == 7 : h.version == 5) &&
             h.kind >= 0 && h.kind <= 2 &&
             h.storage >= 0 && h.storage <= (large ? 0 : 1),
         "not a ZeroDRAM weight file of this version");
    compact = h.kind != 0;
    // The part of the file that opening reads.
    const int64_t stop = large ? h.far : h.bytes;
    need(h.bytes == s.st_size && h.small >= HEAD && h.small % 64 == 0 && stop >= HEAD && stop <= h.bytes &&
             stop % HEAD == 0 && h.small <= stop - SPARE,
         "the weight file is not complete");
    hd = large ? int(h.head) : HD;
    need(h.layers > 0 && h.layers <= 128 && h.dim > 0 && h.dim <= 8192 && h.dim % R == 0 && h.hidden > 0 &&
             h.hidden <= GROUPS * 4 && h.hidden % R == 0 && h.kv > 0 && h.kv <= h.heads && h.heads % h.kv == 0 &&
             h.heads <= 8 * h.kv && h.heads <= 128 && (hd == HD || hd == WIDE) && h.heads * hd <= GROUPS * 4 &&
             (large || h.heads * HD == h.dim) && h.vocab > 0 && h.vocab <= 1 << 20 && h.vocab % R == 0 &&
             h.positions > 0 && h.positions <= (large ? 1 << 17 : 1 << 20) && h.eps > 0 && h.scale >= 1e-8f &&
             h.scale <= 1e4f && h.zero >= 0 && h.zero <= 255,
         "unsupported geometry");
    need(large ? h.experts >= 0 && h.experts <= 1024 && h.experts % R == 0 && h.top >= 0 && h.top <= 32 &&
                     h.top <= h.experts && !h.top == !h.experts && h.share >= 0 && h.share * float(h.top) < .99f
               : !h.head && !h.experts && !h.top && !h.far && !h.first.tree && !h.seat && !h.expert && !h.share,
         "unsupported geometry");
    skip = h.share;
    const int64_t turns = (h.positions + 15) / 16 * 4096, G = h.kv, W = (h.heads + 2 * G) * hd, A = h.heads * hd,
                  K = std::max({h.dim, h.hidden, A}), E = h.experts;
    const int64_t last = h.guess ? int64_t(h.guess) * GuessFile::PAGE : stop;
    need(h.guess >= 0 && last >= h.small + SPARE && last <= stop - (h.guess ? 2 * GuessFile::PAGE : 0), DAMAGED);
    need(compact || (h.turn >= h.small && h.turn % 64 == 0 && h.turn <= last && turns <= last - h.turn), DAMAGED);
    const Piece rest{h.small, compact ? last : h.turn};
    vectors = size_t(compact ? (4 * h.dim + 2 * A + (E ? 0 : h.hidden) + (large ? 2 * G * hd : 0)) * 2 : h.dim * 8);
    // Pages that a pass touches at most, for conversations of up to 2048 tokens: scratch of the threads and rows of a
    // prompt.
    const int64_t longest = std::min<int64_t>((h.positions + R - 1) / R * R, 2048),
                  row = 4 * (h.dim + std::max(W, h.hidden)) + K,
                  own = compact ? longest * (4 * hd + 16)
                                : longest * (128 * h.heads / G + 64) + CHUNK * HD * 4 + h.heads / G * R * HD * 8;
    batch = SEGMENT / 8;
    // Experts: a thread has the rows of one, and a few rows need the results of all.
    const auto crowd = [&](int64_t t, int64_t rows) {
        return E ? t * std::min<int64_t>(rows, CHUNKS) * (K + 4 * h.hidden + 4 * h.dim) +
                       rows * h.dim + FEW * h.top * (7 * h.hidden + 4 * h.dim) + rows * 4 * (E + 2 * h.top)
                 : 0;
    };
    const auto space = [&](int64_t t) {
        return t * (R * (2 * K + std::max<int64_t>(4 * h.dim, 1024)) + own + 20 * PAGE) + batch * row + FEW * 3 * K +
               crowd(t, batch);
    };
    // If all weights must be read again, the disk decides the speed, and every thread costs memory. Of the experts most
    // stay in memory.
    if (!threads) {
        threads = crew();
        if (memory && memory < (E ? 8 * space(threads) : space(threads) + h.bytes)) threads = std::min(threads, 4);
    }
    least = space(threads);
    const bool whole = !memory || (memory >= 2 * (h.bytes + least) && !large);
    if (whole) batch = SEGMENT;
    if (whole) {
        void* p = mmap(nullptr, size_t(h.bytes), PROT_READ, MAP_SHARED, f.n, 0);
        need(p != MAP_FAILED, "cannot map the weight file");
        file.p = static_cast<uint8_t*>(p);
        file.n = size_t(h.bytes);
        base = file.p;
    } else {
#if defined(__APPLE__)
        fcntl(f.n, F_NOCACHE, 1);
#endif
        file = Map(room({h.small, stop}));
        base = load(f.n, rest, file.p);
        front = Map(vectors);
    }
    // Every offset, count and group number is checked here once, so the kernels never leave the file.
    auto inside = [&](int64_t o, int64_t n, int64_t align) {
        need(n >= 0 && o >= h.small && o % align == 0 && n <= rest.to && o <= rest.to - n, DAMAGED);
    };
    auto numbers = [&](const auto* v, int64_t n) {
        for (int64_t i = 0; i < n; i++) need(std::fabs(float(v[i])) < (sizeof *v == 2 ? 65505.f : 1e12f), DAMAGED);
    };
    auto floats = [&](int64_t o, int64_t n) {
        inside(o, n * 4, 64);
        numbers(at<float>(o), n);
    };
    if (h.storage) {
        inside(h.codes, SHAPES * 256 + 16, 64);
        codes.reset(new Codes);
        need(tree_codes(at<uint8_t>(h.codes), at<uint8_t>(h.codes) + SHAPES * 256, compact, *codes), DAMAGED);
    }
    auto matrix = [&](const MatrixFile& m, int64_t k, int64_t n, int offset, size_t lead, int64_t from = HEAD,
                      int64_t to = 0) {
        if (!to) to = h.small;
        Matrix w;
        w.t.base = base;
        w.t.codes = codes.get();
        w.t.k = int(k);
        w.t.panels = int(n / R);
        w.t.top = offset;
        w.t.compact = compact;
        w.t.narrow = k <= 1024;
        w.lead = int(lead);
        w.unit = m.unit;
        w.base = m.base;
        inside(m.tree, n / R * int64_t(large ? 4 : codes ? 8 : sizeof(Panel)), 8);
        if (large)
            w.t.grid = at<uint32_t>(m.tree);
        else if (codes)
            w.t.at = at<int64_t>(m.tree);
        else
            w.t.dir = at<Panel>(m.tree);
        for (int i = 0; i < w.t.panels; i++) {
            const int64_t o = w.start(i);
            need(o >= from && o < to && o % 16 == 0, DAMAGED);
        }
        need(std::fabs(w.unit) < 1e12f && std::fabs(w.base) < 1e12f, DAMAGED);
        return w;
    };
    table = matrix(h.table, h.dim, h.vocab, compact ? 0 : h.zero - 128, Names::bytes(compact, h.vocab));
    floats(h.norm, h.dim);
    inside(h.layer, h.layers * int64_t(sizeof(LayerFile)), 64);
    if (compact) {
        floats(h.cos, (128 + (h.positions + 127) / 128) * hd / 2);
        floats(h.sin, (128 + (h.positions + 127) / 128) * hd / 2);
        floats(h.input, h.dim);
        need(table.unit > 0 && table.base > 0, DAMAGED);
        const bool wide = h.vocab > 65536;
        inside(h.place, h.vocab * (wide ? 4 : 2), 64);
        where = {base + h.place, wide};
    }
    const ExpertFile* expert = nullptr;
    int64_t largest = 0, area = 0;
    if (E) {
        inside(h.expert, h.layers * E * int64_t(sizeof(ExpertFile)), 64);
        expert = at<ExpertFile>(h.expert);
        for (int64_t i = 0; i < h.layers * E; i++) {
            const ExpertFile& y = expert[i];
            need(y.at() >= h.far && (h.version > 6 || !y.often()) && y.bytes <= h.bytes - y.at(), DAMAGED);
            largest = std::max<int64_t>(largest, y.bytes);
            area += (y.bytes + SPARE + PAGE - 1) / PAGE * PAGE;
        }
    }
    if (h.first.tree) {
        first = matrix(h.first, h.dim, h.vocab, 0, sizeof(Names), h.far, h.bytes);
        const bool wide = h.vocab > 65536;
        inside(h.seat, h.vocab * (wide ? 4 : 2), 64);
        seat = {base + h.seat, wide};
        for (int64_t i = 0; i < h.vocab; i++) need(seat[i] < uint32_t(h.vocab), DAMAGED);
        for (int i = 1; i < first.t.panels; i++) need(first.start(i) > first.start(i - 1), DAMAGED);
        first.end = E ? expert->at() : h.bytes;
        need(first.unit > 0 && first.end > first.start(first.t.panels - 1) && first.end <= h.bytes, DAMAGED);
    }
    if (h.text) {
        inside(h.text, sizeof(NamedFile), 8);
        const int64_t n = at<NamedFile>(h.text)->mark < 0 ? at<NamedFile>(h.text)->bytes : at<TextFile>(h.text)->bytes;
        inside(h.text, n, 8);
        text.open(at<uint8_t>(h.text), n, h.vocab);
    }
    if (h.note) {
        inside(h.note, 4, 8);
        const uint32_t n = *at<uint32_t>(h.note);
        inside(h.note, int64_t(n) + 4, 8);
        note.assign(at<char>(h.note) + 4, n);
    }
    const size_t lead = compact ? sizeof(Side) : 0;
    most = Exact::most(int(G));
    usual = Exact::head(int(G)) + size_t(2 * G) * (16 + 16 * 16 * 17);
    for (int64_t i = 0; i < h.layers; i++) {
        const LayerFile& y = at<LayerFile>(h.layer)[i];
        need(y.front >= HEAD && y.front % 64 == 0 && y.front <= h.small - int64_t(vectors), DAMAGED);
        const uint8_t* p = whole ? base + y.front : front.p;
        const float* n = compact ? nullptr : reinterpret_cast<const float*>(p);
        const float16_t* v = compact ? reinterpret_cast<const float16_t*>(p) : nullptr;
        const int64_t D = h.dim;
        const auto half = [&](int64_t offset) { return v ? v + offset : nullptr; };
        Layer o{{},
                {matrix(y.m[0], D, W, 0, lead), matrix(y.m[1], A, D, 0, lead),
                 matrix(y.m[2], D, E ? E : 2 * h.hidden, 0, lead), E ? Matrix{} : matrix(y.m[3], h.hidden, D, 0, lead)},
                y.front,
                n,
                n ? n + D : nullptr,
                half(0),
                half(D),
                half(2 * D),
                half(3 * D),
                half(4 * D),
                half(4 * D + A),
                E ? nullptr : half(4 * D + 2 * A),
                y.q,
                y.k,
                y.v,
                y.so,
                y.g,
                y.u,
                y.d};
        if (large) {
            o.nk = half(int64_t(vectors / 2) - G * hd);
            o.nq = o.nk - G * hd;
        }
        if (compact) {
            inside(y.cache, G * hd / 2, 16);
            const uint8_t* b = at<uint8_t>(y.cache);
            auto stream = [&] {
                Stream c;
                for (int g = 0; g < 16; g++, b++) {
                    need(*b >= 2 && *b <= 8, DAMAGED);
                    c.bits[g] = *b;
                    c.at[g] = uint16_t(c.bytes);
                    c.bytes += 16 * *b;
                    c.limit[g] = 1.f / float(((1 << (*b - 1)) - 1) << (8 - *b));
                    c.fine[g] = 1.f / float(1 << (8 - *b));
                    c.up[g] = (8 - *b) * 0x01010101;
                }
                return c;
            };
            place.push_back(segment);
            for (int g = 0; g < G; g++) {
                Slot c{};
                c.at = segment - place.back();
                for (int j = 0; j < hd / HD; j++) c.keys += (c.k[j] = stream()).bytes;
                for (int j = 0; j < hd / HD; j++) c.values += (c.v[j] = stream()).bytes;
                segment += c.bytes();
                o.slot.push_back(c);
            }
        }
        l.push_back(std::move(o));
    }
    if (compact) {
        place.push_back(segment);
        most = 0;
        for (size_t i = 0; i + 1 < place.size(); i++) most = std::max(most, width(int(i)));
        usual = most;
    }
    // Pieces in the order of a pass: the layers, then the token table, which comes first in the file. The matrices
    // follow each other.
    std::vector<Matrix*> all{&table};
    for (auto& y : l)
        for (auto& w : y.m)
            if (w.t.panels) all.push_back(&w);
    const size_t each = E ? 3 : 4; // matrices of a layer
    const auto begin = [&](size_t i) {
        return !i ? HEAD : i == all.size() ? h.small : i % each == 1 ? l[i / each].front : all[i]->start(0);
    };
    for (size_t i = 0; i < all.size(); i++) all[i]->end = begin(i + 1);
    std::vector<Piece> piece;
    size_t widest = 0;
    for (size_t i = 1; i <= all.size(); i++) {
        Matrix& w = *all[i % all.size()];
        const int64_t from = begin(i % all.size());
        need(i % each != 1 || i == all.size() || w.start(0) >= from + int64_t(vectors), DAMAGED);
        for (int p = 0, n = w.t.panels; p < n;) {
            Piece c{p ? w.start(p) : from, w.end};
            int e = p + 1;
            while (e < n && (whole || room({c.from, w.start(e + 1)}) <= WIDTH)) e++;
            c.to = w.start(e);
            need(c.from >= from && c.from <= c.to && c.to <= w.end, DAMAGED);
            w.part.push_back({p, e, int(piece.size())});
            piece.push_back(c);
            widest = std::max(widest, room(c));
            p = e;
        }
    }
    std::vector<bool> keep(piece.size());
    size_t kept = 0, buffer = 0, windows = 0;
    int slots = 3;
    if (!whole && E) {
        buffer = Store::least(size_t(largest), threads);
        least += int64_t(buffer);
    }
    if (!whole) {
        // The routers stay in memory: they know early which experts must be read.
        for (size_t i = 0; E && i < all.size(); i++)
            for (const Part& c : all[i]->part)
                if (i && i % each == 0) {
                    keep[size_t(c.piece)] = true;
                    kept += room(piece[size_t(c.piece)]);
                }
        if (E) ways = Map(size_t(h.layers * h.dim * 4));
        least += int64_t(kept + ways.n);
        const size_t routers = kept;
        double sum = 0, seen = 0;
        for (size_t i = 0; i < piece.size(); i++)
            if (!keep[i]) sum += double(room(piece[i]));
        least += int64_t(room(rest) + vectors + widest * size_t(slots)) + (compact ? 0 : longest * 256);
        if (flags & ZD_DISK) {
            windows = size_t(talks * 2 * (longest / R * int64_t(usual) + 2 * PAGE));
            least += int64_t(windows) + talks * 2 * (compact ? int64_t(segment)
                                                             : h.layers * ((int64_t(usual) + PAGE - 1) / PAGE * PAGE));
        }
        if (memory < 0) return;
        // A megabyte of the table of guesses saves more time than one of the weights.
        if (h.guess && memory - least >= stop - last) {
            memory -= stop - last;
            hints = Map(size_t(stop - last));
            hint = hints.p;
        }
        // More rows per pass and more reading ahead, if at least as much is left for weights. For experts this matters
        // more, because the rows of a prompt need nearly all of them.
        while (batch < (E ? 4 * SEGMENT : SEGMENT / 4)) {
            const int64_t more = batch * row + int64_t(widest) + crowd(threads, 2 * batch) - crowd(threads, batch);
            if (memory - least <= (E ? 4 : 2) * more) break;
            memory -= more;
            batch *= 2;
            slots = 4;
        }
        const double share = graphics ? 0 : std::max(0., double(memory - least) / sum);
        // Evenly spread, so reading overlaps with computing.
        for (size_t i = 0; i < piece.size(); i++) {
            const size_t n = room(piece[i]);
            if (keep[i]) continue;
            seen += double(n);
            if (double(kept - routers + n) <= share * seen) {
                keep[i] = true;
                kept += n;
            }
        }
        if (kept) held = Map(kept);
        // What is left is for the experts, and what the conversations will need, as long as they do not need it.
        if (E) {
            buffer += size_t(std::max<int64_t>(0, memory - least - int64_t(kept - routers))) + windows;
            const size_t talk = flags & ZD_DISK ? size_t(talks * (longest / R)) * segment : 0;
            buffer = std::min(buffer, size_t(area) + Store::least(size_t(largest), threads) + windows + talk);
        }
    }
    Seal seal(large);
    std::memset(top + offsetof(Header, digest), 0, sizeof h.digest);
    seal.add(top, HEAD);
    int64_t at = HEAD;
    Map one(whole ? 0 : std::max(widest, WIDTH));
    kept = 0;
    // The pieces that stay, in the order of the file.
    for (size_t i = 0; i < all.size(); i++)
        for (const Part& c : all[i]->part) {
            Matrix& w = *all[i];
            Piece& p = piece[size_t(c.piece)];
            const bool stays = keep[size_t(c.piece)];
            need(p.from == at, DAMAGED);
            at = p.to;
            if (!whole) {
                w.t.base = load(f.n, p, stays ? held.p + kept : one.p);
                if (stays) {
                    p.base = w.t.base;
                    kept += room(p);
                }
            }
            seal.add(w.t.base + p.from, size_t(p.to - p.from));
            if (i % each == 1 && !c.first) {
                const uint8_t* v = w.t.base + p.from;
                if (compact)
                    numbers(reinterpret_cast<const float16_t*>(v), int64_t(vectors / 2));
                else
                    numbers(reinterpret_cast<const float*>(v), int64_t(vectors / 4));
                if (ways.n) std::memcpy(ways.p + i / each * size_t(h.dim) * 4, v + h.dim * 4, size_t(h.dim) * 4);
            }
            for (int j = c.first; j < c.last; j++) {
                need(w.start(j) >= p.from && tree_check(w.t, j, p.from, p.to), DAMAGED);
                if (i && compact) numbers(w.side<Side>(j)->scale, 2 * R);
                if (i) continue;
                const Names& o = *w.side<Names>(j);
                numbers(o.norm, compact ? 2 * R : R);
                if (compact)
                    for (int k = 0; k < R; k++) {
                        const uint32_t v = o.number(k, where.wide);
                        need(float(o.scale[k]) > 0 && v < h.vocab && where[v] == uint32_t(j * R + k), DAMAGED);
                    }
            }
        }
    seal.add(base + h.small, size_t(rest.to - h.small));
    // The sines of exact files and the table of likely next tokens.
    for (int64_t o = rest.to, n; o < stop; o += n) {
        n = std::min<int64_t>(stop - o, WIDTH);
        const uint8_t* p = whole ? base + o : one.p;
        if (!whole) transfer(f.n, false, one.p, size_t(n), o, "cannot read the weight file");
        seal.add(p, size_t(n));
        if (!compact && o < h.turn + turns)
            numbers(reinterpret_cast<const float*>(p), std::min(n, h.turn + turns - o) / 4);
        const int64_t from = std::max(o, last);
        if (hints.n && from < o + n) std::memcpy(hints.p + (from - last), p + (from - o), size_t(o + n - from));
    }
    uint8_t digest[32];
    seal.end(digest);
    need(at == h.small && !std::memcmp(digest, h.digest, 32),
         "the weight file is damaged: its checksum does not match");
    if (h.guess) {
        GuessFile g;
        if (whole) hint = base + last;
        if (!hint) transfer(f.n, false, one.p, GuessFile::PAGE, last, "cannot read the weight file");
        std::memcpy(&g, hint ? hint : one.p, sizeof g);
        need(
            g.pages > 0 && int64_t(g.pages) + 1 <= (stop - last) / GuessFile::PAGE && (g.bits == 16 || g.bits == 20),
            DAMAGED);
        guesses = g;
    }
    if (E) {
        const int copy = whole ? -1 : dup(f.n);
        need(whole || copy >= 0, "cannot read the weight file");
        store.reset(new Store(copy, base, expert, int(h.layers * E), int(E), whole ? 0 : buffer,
                              Store::least(size_t(largest), threads), windows,
                              [this](int e, const uint8_t* p) { return sound(e, p); }));
    }
    // The feed closes it.
    if (!whole) {
        resident = room(rest) + vectors + held.n + hints.n;
        feed.reset(new Feed(f.n, piece, slots));
        f.n = -1;
    }
}

// Is this expert what the converter has written, and do its kernels stay inside of it?
bool zd_model::sound(int e, const uint8_t* p) const {
    const ExpertFile& f = at<ExpertFile>(h.expert)[e];
    const int D = int(h.dim), M = int(h.hidden), P = (2 * M + D) / R;
    const int64_t top = int64_t(sizeof(ExpertHead)) + 2 * M + 4 * P;
    if (f.bytes < top || checksum(p, f.bytes) != f.check) return false;
    const Expert x(p, D, M);
    const uint32_t* start = x.t[0].grid;
    for (int i = 0; i < P; i++) {
        const int64_t from = i ? int64_t(start[i]) * 16 : top + 128,
                      to = i + 1 < P ? int64_t(start[i + 1]) * 16 - 128 : f.bytes;
        if (int64_t(start[i]) * 16 < from || to > f.bytes) return false;
        const int part = i >= 2 * M / R;
        if (!tree_check(x.t[part], part ? i - 2 * M / R : i, from, to)) return false;
        const float16_t* v = reinterpret_cast<const Side*>(p + int64_t(start[i]) * 16)[-1].scale;
        for (int j = 0; j < 2 * R; j++)
            if (!std::isfinite(float(v[j]))) return false;
    }
    for (int i = 0; i < M; i++)
        if (!std::isfinite(float(x.mean[i]))) return false;
    for (int i = 0; i < 2; i++)
        if (!std::isfinite(x.h->unit[i]) || !std::isfinite(x.h->base[i])) return false;
    return true;
}

extern "C" {
const char* zd_error(void) { return message.c_str(); }
}

zd_model* open_model(const char* path, int threads, int flags, int64_t memory, int talks, int gpu, int64_t gpu_memory) {
    zd_model* out = nullptr;
    guard([&] {
        need(path && threads >= 0 && threads <= 64 && !(flags & ~15) && memory >= 0 && gpu_memory >= 0,
             "invalid arguments");
        need(gpu < 0 || !(flags & ZD_DISK), "conversations cannot be on the disk and on a GPU");
        std::unique_ptr<zd_model> m(new zd_model);
        m->threads = threads;
        m->flags = flags;
        m->talks = talks;
        m->fault = flags & ZD_FAULT;
        m->isa = flags & ZD_SCALAR ? scalar_isa() : flags & ZD_NEON || !sme_isa() ? neon_isa() : sme_isa();
        m->open(path, memory, gpu >= 0);
        if (gpu >= 0) {
            need(m->h.kind == 2, "only files of large models can use a GPU");
            m->card.reset(new Card(*m, gpu, gpu_memory));
            m->batch = (*m->card)->rows();
        }
        if (flags & ZD_DISK) {
            need(Cipher::usable(), "conversations on the disk need a CPU with AES instructions");
            m->spill.reset(new Spill(*m));
        }
        out = m.release();
    });
    return out;
}

int64_t least_memory(const char* path, int threads, int flags, int talks) {
    int64_t out = -1;
    guard([&] {
        zd_model m;
        m.threads = threads;
        m.flags = flags;
        m.talks = talks;
        m.isa = neon_isa();
        m.open(path, -1);
        out = m.least;
    });
    return out;
}

extern "C" {
zd_model* zd_open(const char* path, int threads, int flags, int64_t memory) {
    return open_model(path, threads, flags, memory, 1);
}

zd_model* zd_open_gpu(const char* path, int threads, int flags, int64_t memory, int gpu, int64_t gpu_memory) {
    return open_model(path, threads, flags, memory, gpu < 0 ? 1 : 8, gpu, gpu_memory); // eight conversations at once
}

void zd_close(zd_model* m) {
    if (m && m->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete m;
}

int zd_skip(zd_model* m, float least) {
    return guard([&] {
        need(m && m->h.experts, "only models with experts can leave some out");
        need(least >= 0 && least * float(m->h.top) < .99f, "the share is too large");
        m->skip = std::max(least, m->h.share);
        if (m->card) (*m->card)->skip(m->skip);
    });
}

int zd_guess(const zd_model* m, const int64_t* tokens, int64_t n, int most, int64_t* token, float* chance) {
    int count = -1;
    guard([&] {
        need(m && n >= 0 && most >= 0, "invalid arguments");
        for (int64_t i = std::max<int64_t>(0, n - 3); i < n; i++)
            need(tokens[i] >= 0 && tokens[i] < m->h.vocab, "invalid token");
        std::vector<Likely> all(size_t(std::min(most, 3 * GuessFile::SLOTS)));
        const int k = m->likely(tokens + n, int(std::min<int64_t>(n, 3)), all.data(), int(all.size()));
        for (int i = 0; i < k; i++) {
            token[i] = all[size_t(i)].token;
            chance[i] = all[size_t(i)].chance;
        }
        count = k;
    });
    return count;
}

int64_t zd_size(const zd_session* s) { return int64_t(s->bytes()); }

int64_t zd_filed(const zd_session* s) { return int64_t(s->filed()); }

int zd_info(const zd_model* m, int64_t* o) {
    const auto& h = m->h;
    const int64_t v[] = {
        h.layers,
        h.dim,
        h.hidden,
        h.kv,
        h.heads,
        h.vocab,
        h.positions,
        h.bytes,
        h.kind,
        int64_t(m->compact ? m->segment
                           : size_t(h.layers) * (Exact::head(int(h.kv)) + size_t(2 * h.kv) * (16 + 16 * 16 * 15))),
        m->hd,
        h.experts,
        h.top};
    std::copy(std::begin(v), std::end(v), o);
    return 0;
}

const char* zd_tier(const zd_model* m) { return m->card ? (*m->card)->name() : m->isa->name; }

zd_session* zd_session_open(zd_model* m, int cap) {
    zd_session* s = nullptr;
    guard([&] {
        need(m && cap > 0 && cap <= m->h.positions, "invalid capacity");
        s = new zd_session(m, cap);
    });
    return s;
}

void zd_session_close(zd_session* s) { delete s; }

int zd_length(const zd_session* s) { return s->n; }

int zd_truncate(zd_session* s, int n) {
    return guard([&] {
        Busy b;
        b.take(s);
        need(n >= 0 && n <= s->n, "invalid length");
        s->rewind(n);
        s->n = n;
    });
}

int zd_append(zd_session* s, const int64_t* ids, int n, int domain, float* hidden, const int32_t* cancel) {
    return guard([&] {
        need(s && ids && hidden && n > 0 && (domain == ZD_ROW || domain == ZD_PROMPT), "invalid arguments");
        Busy b;
        b.take(s);
        need(n <= s->limit - s->n, "the session is full");
        for (int i = 0; i < n; i++) need(ids[i] >= 0 && ids[i] < s->m->h.vocab, "invalid token");
        need(domain == ZD_ROW || (!s->m->compact && !s->m->feed),
             "the prompt domain needs an exact weight file and no memory limit");
        need(domain == ZD_ROW || !s->n || n == 1, "the prompt domain needs the whole prompt in one call");
        try {
            Lease z(s->m);
            Decoder d(*s->m, *z);
            if (domain == ZD_PROMPT && n > 1)
                d.prompt(*s, ids, n, hidden, cancel);
            else
                d.append(*s, ids, n, hidden, cancel);
        }
        // A part of the prompt may be in the file already.
        catch (...) {
            try {
                s->rewind(s->n);
            } catch (...) {
                s->stored = -1;
            }
            throw;
        }
        finite(hidden, s->m->h.dim);
        s->n += n;
    });
}

int zd_run(const zd_lane* v, int n) { return zd_run_tree(v, nullptr, n); }

int zd_run_tree(const zd_lane* v, const int32_t* parent, int n) {
    return guard([&] {
        need(v && n > 0 && n <= ROWS, "invalid lanes");
        Busy b;
        for (int i = 0; i < n; i++) {
            need(v[i].session && v[i].session->m == v[0].session->m, "invalid lane");
            need(v[i].token >= 0 && v[i].token < v[0].session->m->h.vocab, "invalid token");
            if (!i || v[i - 1].session != v[i].session) {
                b.take(v[i].session);
                int e = i;
                while (e < n && v[e].session == v[i].session) e++;
                need(e - i <= v[i].session->limit - v[i].session->n, "the session is full");
                for (int k = i; k < e && parent; k++)
                    need(k == i               ? parent[k] == -1 || parent[k] == -2
                         : parent[i] == -2 ? parent[k] == k - 1
                                              : parent[k] >= i && parent[k] < k,
                         "invalid branches");
            }
        }
        zd_model* m = v[0].session->m;
        try {
            Lease z(m);
            Decoder d(*m, *z);
            d.lanes(v, parent, n);
            for (int i = 0; i < n; i++)
                if (v[i].hidden) finite(v[i].hidden, m->h.dim);
        } catch (...) {
            for (int i = 0; i < n; i++) v[i].session->forget();
            throw;
        }
        for (int i = 0; i < n; i++)
            if (v[i].session->parent.empty()) v[i].session->n++;
    });
}

int zd_keep(zd_session* s, const int32_t* lane, int count) {
    return guard([&] {
        need(s && lane && count > 0, "invalid arguments");
        Busy b;
        b.take(s, false);
        for (int i = 0; i < count; i++)
            need(lane[i] >= 0 && lane[i] < int(s->parent.size()) &&
                     s->parent[size_t(lane[i])] == (i ? lane[i - 1] : -1),
                 "the session has no such branch");
        if (s->m->card) {
            std::lock_guard<std::mutex> g(s->m->pass);
            sure((*s->m->card)->keep(s->cache, s->n, lane, count));
        } else {
            Lease z(s->m);
            Decoder d(*s->m, *z);
            d.keep(*s, lane, count);
        }
        s->n += count;
        s->forget();
    });
}

zd_session* zd_fork(const zd_session* s) {
    zd_session* c = nullptr;
    guard([&] {
        Busy b;
        b.take(const_cast<zd_session*>(s));
        std::unique_ptr<zd_session> o(new zd_session(s->m, s->limit));
        o->start = s->start;
        if (s->m->card) {
            std::lock_guard<std::mutex> g(s->m->pass);
            sure((*s->m->card)->copy(s->cache, o->cache, s->n));
            o->n = s->n;
            c = o.release();
            return;
        }
        if (s->file >= 0) {
            zd_model& m = *s->m;
            const int L = int(m.h.layers), full = s->stored / R, both = std::min(full, s->held);
            o->stamp = s->stamp;
            o->stamp.resize(std::max(o->stamp.size(), size_t(full)));
            {
                std::lock_guard<std::mutex> g(m.pass);
                const int fit = o->claim((s->stored + R - 1) / R);
                for (int p = 0; p < fit; p++)
                    for (int l = 0; l < L; l++) s->fetch(l, p, 0, m.width(l), o->among(o->ram, l, p));
                o->held = fit;
                for (int p = fit; p < both; p++) o->stamp[size_t(p)] = m.spill->fresh();
            }
            std::vector<uint8_t> part(std::max(size_t(1) << 20, m.most));
            const auto write = [&](int l, size_t at, size_t n) {
                transfer(o->file, true, part.data(), n, o->region(l) + int64_t(at), NO_FILE);
            };
            for (int l = 0; l < L; l++) {
                // Records that are in memory here, but the copy has no room for them.
                for (int p = o->held; p < both; p++) {
                    m.spill->cipher.apply(o->stamp[size_t(p)], uint64_t(l) << 32, s->among(s->ram, l, p), part.data(),
                                          m.width(l));
                    write(l, o->spot(l, p), m.width(l));
                }
                for (size_t at = s->spot(l, std::max(o->held, both)), all = s->spot(l, full), k; at < all; at += k) {
                    k = std::min(part.size(), all - at);
                    transfer(s->file, false, part.data(), k, s->region(l) + int64_t(at), NO_FILE);
                    write(l, at, k);
                }
                if (s->stored % R && full >= o->held) {
                    const uint8_t* r = full < s->held ? s->among(s->ram, l, full) : s->open_record(l, s->kv);
                    std::memcpy(o->open_record(l, o->kv), r, s->size(l, r));
                }
            }
            o->stored = s->stored;
            o->n = s->n;
            c = o.release();
            return;
        }
#if defined(__APPLE__)
        // Pages are shared until either side writes.
        mach_vm_address_t a = reinterpret_cast<mach_vm_address_t>(o->kv.p);
        vm_prot_t cur, max;
        need(mach_vm_remap(mach_task_self(), &a, o->kv.n, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(),
                           reinterpret_cast<mach_vm_address_t>(s->kv.p), TRUE, &cur, &max,
                           VM_INHERIT_DEFAULT) == KERN_SUCCESS,
             "cannot share the cache");
#else
        const int panels = (s->n + R - 1) / R;
        if (s->m->compact)
            std::memcpy(o->kv.p, s->kv.p, size_t(panels) * s->m->segment);
        else
            for (int l = 0; l < int(s->m->h.layers); l++)
                std::memcpy(o->kv.p + o->region(l), s->kv.p + s->region(l), s->spot(l, panels));
#endif
        o->n = s->n;
        c = o.release();
    });
    return c;
}

int zd_export_kv(const zd_session* s, int l, int value, float* o) {
    return guard([&] {
        const zd_model& m = *s->m;
        need(l >= 0 && l < m.h.layers, "invalid layer");
        const int G = int(m.h.kv);
        if (m.card) {
            std::lock_guard<std::mutex> pass(s->m->pass);
            std::vector<int8_t> b(size_t(s->n) * size_t(m.hd));
            std::vector<float> scale(static_cast<size_t>(s->n));
            for (int g = 0; g < G; g++) {
                sure((*m.card)->read(s->cache, l, g, value, s->n, b.data(), scale.data()));
                for (size_t i = 0; i < b.size(); i++) *o++ = scale[i / size_t(m.hd)] * float(b[i]);
            }
            return;
        }
        std::vector<uint8_t> raw(m.most);
        const Layer& f = m.l[size_t(l)];
        for (int g = 0; g < G; g++)
            for (int p = 0; p * R < s->n; p++) {
                const int k = std::min(R, s->n - p * R);
                if (m.compact) { // in the units of the file
                    const Slot& c = f.slot[size_t(g)];
                    s->fetch(l, p, c.at, c.bytes(), raw.data());
                    int8_t b[R * WIDE];
                    const uint8_t* from = raw.data() + Slot::scales + (value ? c.keys : 0);
                    for (int i = 0; i < m.hd / HD; i++) {
                        const Stream& y = value ? c.v[i] : c.k[i];
                        cache_read(y, from, b + i * R * HD, {8 * 4 * R, 4 * R, 16});
                        from += y.bytes;
                    }
                    for (int t = 0; t < k; t++, o += m.hd) {
                        const float x = float(reinterpret_cast<const float16_t*>(raw.data())[value * R + t]);
                        for (int d = 0; d < m.hd; d++)
                            o[d] = x *
                                   float(b[d / 4 * 128 + t / 4 * 16 + (value ? d % 4 * 4 + t % 4 : t % 4 * 4 + d % 4)]);
                    }
                    continue;
                }
                alignas(16) uint8_t part[Exact::PART];
                float sc[R], x[R * HD];
                s->fetch(l, p, 0, Exact::head(G), raw.data());
                const uint32_t* at = reinterpret_cast<const uint32_t*>(raw.data() + R * 4) + 2 * g + (value != 0);
                s->fetch(l, p, size_t(at[0]) * 16, size_t(at[1] - at[0]) * 16, part);
                for (int t = 0; t < R; t++) sc[t] = reinterpret_cast<const float*>(raw.data())[t] * (value ? f.v : f.k);
                if (value)
                    exact_values(part, sc, x);
                else
                    exact_keys(part, sc, m.at<float>(m.h.turn) + size_t(p) * 2048, x);
                for (int t = 0; t < k; t++, o += HD)
                    for (int d = 0; d < HD; d++) o[d] = value ? x[t * HD + d] : x[t / 16 * 1024 + d * 16 + t % 16];
            }
    });
}

int zd_names(const zd_model* m, uint32_t* token, float* scale) {
    return guard([&] {
        need(!m->feed, "needs a model without a memory limit");
        for (int i = 0; i < int(m->h.vocab); i++) {
            const Names& o = *m->table.side<Names>(i / R);
            token[i] = m->compact ? o.number(i % R, m->where.wide) : uint32_t(i);
            scale[i] = m->compact ? float(o.scale[i % R]) * m->table.unit : m->h.scale;
        }
    });
}

int zd_unfold(const zd_model* m, int l, int i, int16_t* o) {
    return guard([&] {
        need(l >= -1 && l < m->h.layers && i >= 0 && !m->feed &&
                 (l < 0 ? i < 1 + (m->first.t.panels > 0) : i < 4 + 2 * m->h.experts),
             "invalid matrix, or a model with a memory limit");
        const int e = int(l * m->h.experts) + (i - 4) / 2;
        const Tree t = l < 0   ? (i ? m->first : m->table).t
                       : i < 4 ? m->l[size_t(l)].m[i].t
                               : Expert(m->store->take(e), int(m->h.dim), int(m->h.hidden)).t[i & 1];
        const size_t n = size_t(t.k) * R;
        std::vector<int8_t> a(n), b(n);
        std::vector<uint16_t> list(size_t(t.k / 4));
        alignas(16) int32_t sum[R];
        for (int p = 0; p < t.panels; p++, o += n) {
            const int two = tree_unfold(t, p, a.data(), sum, list.data(), b.data());
            for (size_t j = 0; j < n; j++) o[j] = a[j];
            for (size_t j = 0; j < size_t(two) * 128; j++) {
                int16_t& v = o[size_t(list[j / 128]) * 128 + j % 128];
                v = int16_t(v + 128 * b[j]);
            }
        }
    });
}

int64_t zd_encode(const zd_model* m, const char* text, int64_t n, int special, int64_t* ids, int64_t cap) {
    int64_t c = -1;
    guard([&] {
        need(m && n >= 0 && (text || !n), "invalid text");
        need(m->text.ready(), "the weight file has no tokenizer");
        std::vector<int64_t> v;
        m->text.encode({text, size_t(n)}, special, v);
        c = int64_t(v.size());
        if (c <= cap) std::copy(v.begin(), v.end(), ids);
    });
    return c;
}

int64_t zd_decode(const zd_model* m, const int64_t* ids, int64_t n, char* text, int64_t cap) {
    int64_t c = -1;
    guard([&] {
        need(m && n >= 0, "invalid tokens");
        need(m->text.ready(), "the weight file has no tokenizer");
        std::string s;
        for (int64_t i = 0; i < n; i++) m->text.decode(ids[i], s);
        c = int64_t(s.size());
        if (c <= cap) std::copy(s.begin(), s.end(), text);
    });
    return c;
}

int64_t zd_chat(const zd_model* m, const char* const* roles, const char* const* texts, int n, int64_t* ids,
                int64_t cap) {
    int64_t c = -1;
    guard([&] {
        need(m && n > 0, "no messages");
        need(m->text.ready(), "the weight file has no tokenizer");
        std::vector<Message> talk;
        for (int i = 0; i < n; i++) talk.push_back({roles[i], texts[i]});
        const std::vector<int64_t> v = m->text.prompt(talk, false);
        c = int64_t(v.size());
        if (c <= cap) std::copy(v.begin(), v.end(), ids);
    });
    return c;
}

const char* zd_note(const zd_model* m) { return m->note.c_str(); }

int zd_stats(zd_model* m, int64_t* o) {
    std::fill_n(o, 12, 0);
    if (m->store) {
        o[8] = m->store->uses;
        o[9] = m->store->reads;
    }
    if (m->card) {
        std::lock_guard<std::mutex> g(m->pass);
        int64_t v[4];
        (*m->card)->stats(v);
        o[8] = v[2];
        o[10] = v[0];
        o[11] = v[3];
    }
    std::lock_guard<std::mutex> g(m->lock);
    o[0] = m->h.bytes;
    for (auto& s : m->idle) {
        o[1] += int64_t(s->work.n);
        for (auto& a : s->arena) o[1] += int64_t(a.raw.n);
    }
    o[2] = m->sets;
    o[3] = m->selections;
    o[4] = m->exact;
    o[5] = m->feed ? int64_t(m->resident + m->feed->bytes() + (m->store ? m->store->bytes() : 0)) : 0;
    o[6] = m->spill ? int64_t(m->spill->bytes()) : 0;
    o[7] = m->feed ? m->least : 0;
    return 0;
}
}
