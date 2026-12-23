// The forward pass, opening of weight files, sessions, and the C interface.
#include "session.hpp"
#include "sha.hpp"
#include <sys/stat.h>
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
    const size_t D = size_t(h.dim), K = size_t(std::max(h.dim, h.hidden)), P = size_t(h.positions + 63) / 32 * 32,
                 Q = h.kind ? 1 : size_t(h.heads / h.kv);
    size_t n = 0;
    auto take = [&](size_t b) {
        const size_t at = n;
        n += (b + 127) / 64 * 64;
        return at;
    };
    const size_t o[] = {take(R * std::max(K, P)), take(R * (std::max(D, P) + 64)), take(CHUNKS * K), take(R * K),
                        take(R * K), take(h.kind ? 2 * P * (HD + 4) : size_t((CHUNK + R) * HD * 4)), take(FEW * K),
                        take(std::max(2 * CHUNKS * R, 8 * R * R) * 4), take(FEW * K),
                        take(R * std::max(size_t(CHUNKS), D) * 4), take(Q * HD * R * 4), take(Q * R * P * 4),
                        take(Q * R * HD * 4), take(16 * (P + 32) * 4), take(K / 2),
                        take(h.kind ? 0 : Exact::most(int(h.kv))),
                        // Four rows with all heads, see prepare().
                        take(4 * size_t(h.kv) * (P * (6 * size_t(h.heads / h.kv) + 4) + 256) +
                             4 * size_t(h.heads * PARTS * 2 * HD * 4))};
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
}

Scratch::Scratch(const Header& h, int threads) : pool(threads) {
    for (int i = 0; i < threads; i++) arena.emplace_back(h);
}

zd_model::zd_model() = default;
zd_model::~zd_model() = default;

zd_session::zd_session(zd_model* model, int c) : m(model), limit(c), cap((c + R - 1) / R * R) {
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

size_t zd_session::bytes() const {
    const int panels = (n + R - 1) / R;
    if (m->compact) return size_t(panels) * m->segment;
    size_t sum = 0;
    for (int l = 0; l < int(m->h.layers); l++) sum += spot(l, panels);
    return sum;
}

const uint8_t* zd_session::read(int l, int panel, size_t from, size_t bytes, uint8_t* room) const {
    const uint8_t* p = record(l, panel) + from;
    if (panel >= sealed) return p;
    m->spill->cipher.apply(stamp[size_t(panel)], (uint64_t(l) << 32) + from, p, room, bytes);
    return room;
}

void zd_session::fetch(int l, int panel, size_t from, size_t bytes, uint8_t* to) const {
    if (file < 0 || panel >= stored / R) {
        std::memcpy(to, (file < 0 ? record(l, panel) : open_record(l, kv)) + from, bytes);
        return;
    }
    transfer(file, false, to, bytes, region(l) + int64_t(spot(l, panel) + from), NO_FILE);
    m->spill->cipher.apply(stamp[size_t(panel)], (uint64_t(l) << 32) + from, to, to, bytes);
}

void zd_session::rewind(int k) {
    if (file < 0) return;
    // These records are not finished any more.
    if (k % R && k / R != stored / R) {
        Map back(open_size());
        for (int l = 0; l < int(m->h.layers); l++)
            fetch(l, k / R, 0, spot(l, k / R + 1) - spot(l, k / R), open_record(l, back));
        std::swap(kv, back);
    }
    stored = k;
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
    const int D, M, H, G, group, width;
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

    Decoder(zd_model& model, Scratch& s)
        : m(model),
          z(s),
          D(int(m.h.dim)),
          M(int(m.h.hidden)),
          H(int(m.h.heads)),
          G(int(m.h.kv)),
          group(H / G),
          width((H + 2 * G) * HD) {}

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
                if (!direct) continue;
                int8_t* rest = to.rest + at * size_t(k);
                int32_t* sum = to.xs + at * size_t(k / 4);
                few[at] = {reinterpret_cast<int8_t*>(o), rest, sum};
                const uint8x8_t zero = vdup_n_u8(uint8_t(q.zero));
                // Code - zero as a sum of two signed bytes.
                for (int j = 0; j < k; j += 16) {
                    const uint8x16_t y = vld1q_u8(o + j);
                    const int16x8_t e = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(y), zero)),
                                    d = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(y), zero));
                    const int8x8_t s = vqmovn_s16(e), t = vqmovn_s16(d);
                    vst1q_s8(reinterpret_cast<int8_t*>(o + j), vcombine_s8(s, t));
                    vst1q_s8(rest + j, vcombine_s8(vqmovn_s16(vsubw_s8(e, s)), vqmovn_s16(vsubw_s8(d, t))));
                    vst1q_s32(sum + j / 4, vpaddlq_s16(vpaddq_s16(e, d)));
                }
            }
            if (!direct) m.isa->pack(a.codes, c, size_t(k), codes + size_t(r) * size_t(k));
        });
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

    void embed(int first, int c, float* out, Range* v) {
        const F sc = vdupq_n_f32(m.h.scale);
        const float *n1 = m.l[0].n1, *in = m.at<float>(m.h.input);
        alignas(16) int16_t e[8192];
        for (int r = 0; r < c; r++) {
            const int64_t id = line[size_t(first + r)].token;
            float unit;
            try {
                unit = m.column(int(m.compact ? m.where[id] : id), e);
            } catch (...) {
                broken = true;
                return;
            }
            float *y = x + size_t(first + r) * size_t(D), *b = out + size_t(r) * size_t(D);
            if (m.compact) {
                const F u = vdupq_n_f32(unit);
                for (int d = 0; d < D; d += 4)
                    vst1q_f32(y + d,
                              vmulq_f32(vcvtq_f32_s32(vmovl_s16(vld1_s16(e + d))), vmulq_f32(vld1q_f32(in + d), u)));
                norm(y, m.l[0].h1, m.l[0].z1, b, 1, D, m.h.eps, v + r);
                continue;
            }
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

    // The query of head h of row r, later its result.
    float* head(int r, int h) const { return w + size_t(r) * size_t(width) + h * HD; }

    // Exact files: the keys (even k) or values (odd k) of key/value head k/2 as integers.
    int32_t* sums(int r, int k) const { return reinterpret_cast<int32_t*>(head(r, H + (k & 1 ? G : 0) + k / 2)); }

    // Turns queries by their position and, in compact files, writes the cache rows. The rows share a session and 32
    // positions.
    void turn(int l, int r, int e) {
        const Layer& f = m.l[size_t(l)];
        const int first = line[size_t(r)].place % R;
        float t[R][2][32];
        for (int i = r; i < e; i++) {
            const size_t pos = size_t(line[size_t(i)].pos);
            float *c = t[i - r][0], *s = t[i - r][1];
            if (m.compact) {
                // Sum of two angles.
                const float *c0 = m.at<float>(m.h.cos) + pos % 128 * 32, *s0 = m.at<float>(m.h.sin) + pos % 128 * 32,
                            *c1 = m.at<float>(m.h.cos) + (128 + pos / 128) * 32,
                            *s1 = m.at<float>(m.h.sin) + (128 + pos / 128) * 32;
                for (int d = 0; d < 32; d += 4) {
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
            for (int j = 0; j < H; j++) rope(head(i, j), head(i, j), c, s, m.compact ? 16 : 32);
        }
        if (!m.compact) return;
        const zd_session& s = *line[size_t(r)].s;
        for (int j = 0; j < G; j++) {
            const Slot& c = f.slot[size_t(j)];
            alignas(16) uint8_t room[R * Rows::SIZE];
            // Rows that may be kept later stay in memory.
            Rows to(room, R);
            if (line[size_t(r)].way) to = tried(s, l, j).from(line[size_t(r)].place - s.n);
            for (int i = 0; i < e - r; i++) {
                float key[HD];
                rope(head(r + i, H + j), key, t[i][0], t[i][1], 16);
                to.ks[i] = bytes(key, c.k, to.k + i * HD);
                to.vs[i] = bytes(head(r + i, H + G + j), c.v, to.v + i * HD);
            }
            put(c, s.record(l, line[size_t(r)].place / R), first, e - r, to);
        }
    }

    // Compact files: keys and values of one head as integers, before they are packed, and their scales.
    struct Rows {
        static constexpr size_t SIZE = 2 * HD + 4;
        int8_t *k, *v;
        float16_t *ks, *vs;

        Rows(uint8_t* p, int count) {
            const size_t bytes = size_t(count) * HD;
            k = reinterpret_cast<int8_t*>(p);
            v = k + bytes;
            ks = reinterpret_cast<float16_t*>(v + bytes);
            vs = ks + count;
        }

        Rows from(int row) const {
            Rows o = *this;
            o.k += row * HD;
            o.v += row * HD;
            o.ks += row;
            o.vs += row;
            return o;
        }
    };

    static void put(const Slot& c, uint8_t* record, int first, int count, const Rows& x) {
        float16_t* scale = reinterpret_cast<float16_t*>(record + c.at);
        uint8_t* to = record + c.at + Slot::scales;
        std::copy_n(x.ks, count, scale + first);
        std::copy_n(x.vs, count, scale + R + first);
        cache_write(c.k, to, first, count, x.k, false);
        cache_write(c.v, to + c.k.bytes, first, count, x.v, true);
    }

    // The keys and values of a pass with branches, until some are kept. Exact files: for every layer the scales of the
    // rows, then their integers.
    Rows tried(const zd_session& s, int l, int j) const {
        const size_t count = s.parent.size();
        return {s.tried.p + size_t(l * G + j) * count * Rows::SIZE, int(count)};
    }

    float* tried(const zd_session& s, int l) const {
        return reinterpret_cast<float*>(s.tried.p) + size_t(l) * s.parent.size() * size_t(1 + 2 * G * HD);
    }

    size_t room(int count) const { // for all of them
        return size_t(m.h.layers * count) * (m.compact ? size_t(G) * Rows::SIZE : size_t(1 + 2 * G * HD) * 4);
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
        if (panel >= o.panels || m.spill) return;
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
        o.sum = reinterpret_cast<int32_t*>(take(size_t(parts) * 2 * Q * HD * 4));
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
        const size_t values = t.at + Slot::scales + size_t(t.k.bytes);
        const int all = (o.panels + C - 1) / C;
        alignas(64) int8_t open[C * R * HD], q[2 * Look::MOST * HD];
        alignas(16) uint8_t room[Slot::scales + 16 * 128];
        float unit[Look::MOST], ks[C * R];
        for (int h = 0; h < Q; h++)
            unit[h] = digits(head(o.r + h / group, o.j * group + h % group), q + h * HD, q + (Q + h) * HD);
        if (!part) std::copy_n(unit, Q, o.unit);
        for (int p = all * part / o.parts * C; p < std::min(o.panels, all * (part + 1) / o.parts * C); p += C) {
            const int u = std::min(C, o.panels - p);
            for (int i = 0; i < u; i++) {
                const uint8_t* b = o.s->read(o.l, p + i, t.at, values - t.at, room);
                halves(b, 0, ks + i * R);
                halves(b, R, o.scale + (p + i) * R);
                cache_read(t.k, b + Slot::scales, open + i * R * HD, {8 * 4 * R, 4 * R, 16});
            }
            neon_scores(q, 2 * Q, HD, HD, open, R * HD, size_t(u), a.acc, C * R);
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
                o.unit[h] = weigh(v, o.scale, t, (o.end + 3) & ~3, o.unit[h] * .125f, o.digit + size_t(h) * o.stride,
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
        const size_t values = t.at + Slot::scales + size_t(t.k.bytes);
        const int all = (o.panels + C - 1) / C, len = (o.end + 3) & ~3;
        alignas(64) int8_t open[C * R * HD];
        alignas(16) uint8_t room[16 * 128];
        alignas(16) int32_t y[2 * Look::MOST * HD];
        int32_t* sum = o.sum + size_t(part * 2 * Q * HD);
        std::fill_n(sum, 2 * Q * HD, 0);
        for (int p = all * part / o.parts * C; p < std::min(o.panels, all * (part + 1) / o.parts * C); p += C) {
            for (int i = 0; i < std::min(C, o.panels - p); i++)
                cache_read(t.v, o.s->read(o.l, p + i, values, size_t(t.v.bytes), room), open + i * R * R,
                           {C * R * R, 16, 4 * R});
            neon_scores(o.digit + p * R, 2 * Q, size_t(std::min(C * R, len - p * R)), o.stride, open, C * R * R, 2, y,
                        HD);
            for (int i = 0; i < 2 * Q * HD; i += 4) vst1q_s32(sum + i, vaddq_s32(vld1q_s32(sum + i), vld1q_s32(y + i)));
        }
    }

    void finish(Look& o) const {
        if (!m.compact) return;
        const int Q = (o.e - o.r) * group, all = 2 * Q * HD;
        for (int k = 1; k < o.parts; k++)
            for (int i = 0; i < all; i += 4)
                vst1q_s32(o.sum + i, vaddq_s32(vld1q_s32(o.sum + i), vld1q_s32(o.sum + k * all + i)));
        for (int h = 0; h < Q; h++)
            merge(o.sum + h * HD, o.sum + (Q + h) * HD, o.unit[h], head(o.r + h / group, o.j * group + h % group), HD);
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
        int8_t *key = a.open, *val = key + 2 * half;
        float *ks = reinterpret_cast<float*>(val + 2 * half), *vs = ks + stride;
        alignas(16) uint8_t room[Slot::scales + 2 * 16 * 128];
        for (int p = 0; p < panels; p++) {
            const uint8_t* o = s.read(l, p, c.at, Slot::scales + size_t(c.k.bytes + c.v.bytes), room);
            halves(o, 0, ks + p * R);
            halves(o, R, vs + p * R);
            cache_read(c.k, o + Slot::scales, key + size_t(p) * R * HD, {8 * 4 * R, 4 * R, 16});
            cache_read(c.v, o + Slot::scales + c.k.bytes, val + size_t(p) * R * R, {half, 16, 4 * R});
        }
        for (int h = j * group; h < (j + 1) * group; h++)
            for (int i = 0; i < k; i += R / 2) {
                const int u = std::min(R / 2, k - i);
                float qs[R / 2];
                for (int b = 0; b < u; b++)
                    qs[b] = digits(head(r + i + b, h), digit + 2 * b * HD, digit + (2 * b + 1) * HD);
                m.isa->pack(a.codes, 2 * u, HD, a.packed);
                for (int p = 0; p < panels; p += 8) {
                    const int v = std::min(8, panels - p);
                    m.isa->pairs(a.packed, 2 * u, HD, key + size_t(p) * R * HD, size_t(v), a.acc);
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
                        qs[b] = weigh(p, vs, t, len, qs[b] * .125f, hi, lo);
                        continue;
                    }
                    // As if the other rows were not there. Then the weights go to the places of the values.
                    float own[ROWS];
                    std::copy(vs + s.n, vs + end, own);
                    gather(q, p + s.n, p + s.n);
                    gather(q, own, vs + s.n);
                    qs[b] = weigh(p, vs, t, len, qs[b] * .125f, hi, lo);
                    std::copy_n(own, end - s.n, vs + s.n);
                    for (int8_t* to : {hi, lo}) {
                        int8_t moved[ROWS];
                        std::copy(to + s.n, to + t, moved);
                        std::fill(to + s.n, to + len, int8_t(0));
                        for (int d = 0; d < t - s.n; d++) to[q.way[d]] = moved[d];
                    }
                }
                m.isa->pack(a.codes, 2 * u, L, a.packed);
                for (int d = 0; d < 2; d++) {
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
                    std::memcpy(w + k * size_t(width), w + r * size_t(width), size_t(D) * 4);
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
        const int L = int(m.h.layers), qp = H * HD / R;
        if (m.feed) m.feed->start(0);
        for (int l = 0; l < L; l++) {
            need(!(cancel && __atomic_load_n(cancel, __ATOMIC_RELAXED)), "cancelled");
            need(l != 1 || !m.fault.exchange(false, std::memory_order_relaxed), "interrupted");
            Layer& f = m.l[size_t(l)];
            m.enter(l);
            input(l, false);
            need(!broken, "cannot read the weight file");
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
            encode(D, width, [&](int r, int c, Arena&, Range* v) {
                for (int i = 0; i < c; i++) {
                    float* b = head(r + i, 0);
                    if (m.compact)
                        for (int d = 0; d < D; d += 4)
                            vst1q_f32(b + d, vsubq_f32(vmulq_f32(vld1q_f32(b + d), load(f.ao + d)), load(f.zo + d)));
                    v[i] = span(b, D);
                }
                return head(r, 0);
            });
            product(f.m[1], 1, [&](int p, Arena& a, int r, int c) {
                times(f.m[1], p, a, r, c, f.so, f.so, x + size_t(r) * size_t(D) + p * R, D, true);
            });
            input(l, true);
            std::fill(reach.begin(), reach.end(), Extent{vdupq_n_f32(0), vdupq_n_f32(0)});
            // A panel holds 16 gate columns and the 16 matching up columns.
            product(f.m[2], 2, [&](int p, Arena& a, int r, int c) {
                times(f.m[2], p, a, r, c, f.g, f.u, a.row, R, false);
                Extent* v = &reach[size_t(&a - z.arena.data()) * size_t(n) + size_t(r)];
                const float16_t* mean = f.zd ? f.zd + p * 16 : nullptr;
                for (int i = 0; i < c; i++) {
                    const float* y = a.row + i * R;
                    float* o = w + size_t(r + i) * size_t(M) + p * 16;
                    F lo = v[i].lo, hi = v[i].hi;
                    for (int g = 0; g < 16; g += 4) {
                        const F u = vld1q_f32(y + g);
                        F t = vmulq_f32(vmulq_f32(u, sigmoid(u)), vld1q_f32(y + 16 + g));
                        if (mean) t = vsubq_f32(t, load(mean + g));
                        vst1q_f32(o + g, t);
                        lo = vminq_f32(lo, t);
                        hi = vmaxq_f32(hi, t);
                    }
                    v[i] = {lo, hi};
                }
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

    // Runs the pass for the rows in line. Rows of a session follow each other.
    void go(const int32_t* cancel) {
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
                     all = own + wide + (direct ? 0 : (N + R - 1) / R * R * size_t(std::max(D, M)));
        if (z.work.n < all) z.work = Map(all);
        x = reinterpret_cast<float*>(z.work.p);
        w = reinterpret_cast<float*>(z.work.p + own);
        codes = z.work.p + own + wide;

        struct Undo {
            std::vector<Branch>& branch;

            ~Undo() {
                for (Branch& b : branch) b.s->split = zd_session::NONE;
            }
        } undo{branch};

        Map side = aside();
        store(true, [&](Spill* spill) { pass(spill, cancel); });
    }

    // f(spill) while the temporary files are in use.
    template <class Fn> void store(bool read, Fn&& f) {
        Spill* spill = m.spill.get();
        if (!spill) {
            f(spill);
            return;
        }
        std::exception_ptr error;
        try {
            for (size_t r = 0, e; r < line.size(); r = e) {
                for (e = r + 1; e < line.size() && line[e].s == line[r].s;) e++;
                spill->begin(line[r].s, line[r].pos, line[r].way ? 0 : int(e - r), read);
            }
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
            alignas(16) uint8_t room[R * Rows::SIZE];
            const Rows to(room, R), all = tried(s, l, j);
            for (int i = r; i < e; i++) {
                const Rows one = all.from(row[i]);
                std::memcpy(to.k + (i - r) * HD, one.k, HD);
                std::memcpy(to.v + (i - r) * HD, one.v, HD);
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

float zd_model::column(int spot, int16_t* row) const {
    const int p = spot / R;
    Tree t = table.t;
    t.base = base;
    if (feed) { // the part of the table with this panel may not be in memory
        const Part& c = *std::find_if(table.part.begin(), table.part.end(), [&](const Part& x) { return p < x.last; });
        t.base = feed->kept(c.piece);
        if (!t.base) {
            thread_local Map raw;
            const Piece one{table.start(p), table.start(p + 1)};
            if (raw.n < room(one)) raw = Map(room(one));
            t.base = load(feed->fd(), one, raw.p);
        }
    }
    tree_row(t, p, spot % R, row);
    return compact ? float(reinterpret_cast<const Names*>(t.base + table.start(p))->scale[spot % R]) * table.unit : 1.f;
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
void zd_model::open(const char* path, int64_t memory) {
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
    need(!std::memcmp(h.magic, "ZDARBOR", 8) && h.version == 5 && (h.kind == 0 || h.kind == 1) &&
             (h.storage == 0 || h.storage == 1),
         "not a ZeroDRAM weight file of this version");
    compact = h.kind == 1;
    need(h.bytes == s.st_size && h.small >= HEAD && h.small % 64 == 0 && h.small <= h.bytes - SPARE,
         "the weight file is not complete");
    need(h.layers > 0 && h.layers <= 128 && h.dim > 0 && h.dim <= 8192 && h.dim % R == 0 && h.hidden > 0 &&
             h.hidden <= GROUPS * 4 && h.hidden % R == 0 && h.kv > 0 && h.kv <= h.heads && h.heads % h.kv == 0 &&
             h.heads <= 8 * h.kv && h.heads <= h.dim && h.heads * HD == h.dim && h.vocab > 0 && h.vocab <= 1 << 20 &&
             h.vocab % R == 0 && h.positions > 0 && h.positions <= 1 << 20 && h.eps > 0 && h.scale >= 1e-8f &&
             h.scale <= 1e4f && h.zero >= 0 && h.zero <= 255,
         "unsupported geometry");
    const int64_t turns = (h.positions + 15) / 16 * 4096, G = h.kv, W = (h.heads + 2 * G) * HD,
                  K = std::max(h.dim, h.hidden);
    const int64_t last = h.guess ? int64_t(h.guess) * GuessFile::PAGE : h.bytes;
    need(h.guess >= 0 && last >= h.small + SPARE && last <= h.bytes - (h.guess ? 2 * GuessFile::PAGE : 0), DAMAGED);
    need(compact || (h.turn >= h.small && h.turn % 64 == 0 && h.turn <= last && turns <= last - h.turn), DAMAGED);
    const Piece rest{h.small, compact ? last : h.turn};
    vectors = size_t(compact ? (6 * h.dim + h.hidden) * 2 : h.dim * 8);
    // Pages that a pass touches at most, for conversations of up to 2048 tokens: scratch of the threads and rows of a
    // prompt.
    const int64_t longest = std::min<int64_t>((h.positions + R - 1) / R * R, 2048),
                  row = 4 * (h.dim + std::max(W, h.hidden)) + K,
                  own = compact ? longest * 272
                                : longest * (128 * h.heads / G + 64) + CHUNK * HD * 4 + h.heads / G * R * HD * 8;
    batch = SEGMENT / 8;
    const auto space = [&](int64_t t) {
        return t * (R * (2 * K + std::max<int64_t>(4 * h.dim, 1024)) + own + 20 * PAGE) + batch * row + FEW * 3 * K;
    };
    // If weights must be read again, the disk decides the speed, and every thread costs memory.
    if (!threads) {
        threads = crew();
        if (memory && memory < space(threads) + h.bytes) threads = std::min(threads, 4);
    }
    least = space(threads);
    const bool whole = !memory || memory >= 2 * (h.bytes + least);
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
        file = Map(room({h.small, h.bytes}));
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
    auto matrix = [&](const MatrixFile& m, int64_t k, int64_t n, int offset, size_t lead) {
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
        inside(m.tree, n / R * int64_t(codes ? 8 : sizeof(Panel)), 8);
        if (codes)
            w.t.at = at<int64_t>(m.tree);
        else
            w.t.dir = at<Panel>(m.tree);
        for (int i = 0; i < w.t.panels; i++) {
            const int64_t o = w.start(i);
            need(o >= HEAD && o < h.small && o % 16 == 0, DAMAGED);
        }
        need(std::fabs(w.unit) < 1e12f && std::fabs(w.base) < 1e12f, DAMAGED);
        return w;
    };
    table = matrix(h.table, h.dim, h.vocab, compact ? 0 : h.zero - 128, Names::bytes(compact, h.vocab));
    floats(h.norm, h.dim);
    inside(h.layer, h.layers * int64_t(sizeof(LayerFile)), 64);
    if (compact) {
        floats(h.cos, (128 + (h.positions + 127) / 128) * 32);
        floats(h.sin, (128 + (h.positions + 127) / 128) * 32);
        floats(h.input, h.dim);
        need(table.unit > 0, DAMAGED);
        const bool wide = h.vocab > 65536;
        inside(h.place, h.vocab * (wide ? 4 : 2), 64);
        where = {base + h.place, wide};
    }
    if (h.text) {
        inside(h.text, sizeof(TextFile), 8);
        const int64_t n = at<TextFile>(h.text)->bytes;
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
        const auto half = [&](int64_t part) { return v ? v + part * D : nullptr; };
        Layer o{{},
                {matrix(y.m[0], D, W, 0, lead), matrix(y.m[1], D, D, 0, lead), matrix(y.m[2], D, 2 * h.hidden, 0, lead),
                 matrix(y.m[3], h.hidden, D, 0, lead)},
                y.front,
                n,
                n ? n + D : nullptr,
                half(0),
                half(1),
                half(2),
                half(3),
                half(4),
                half(5),
                half(6),
                y.q,
                y.k,
                y.v,
                y.so,
                y.g,
                y.u,
                y.d};
        if (compact) {
            inside(y.cache, G * 32, 16);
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
                Slot c{stream(), {}, segment - place.back()};
                c.v = stream();
                segment += Slot::scales + size_t(c.k.bytes + c.v.bytes);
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
        for (auto& w : y.m) all.push_back(&w);
    const auto begin = [&](size_t i) {
        return !i ? HEAD : i == all.size() ? h.small : i % 4 == 1 ? l[i / 4].front : all[i]->start(0);
    };
    for (size_t i = 0; i < all.size(); i++) all[i]->end = begin(i + 1);
    std::vector<Piece> piece;
    size_t widest = 0;
    for (size_t i = 1; i <= all.size(); i++) {
        Matrix& w = *all[i % all.size()];
        const int64_t from = begin(i % all.size());
        need(i % 4 != 1 || i == all.size() || w.start(0) >= from + int64_t(vectors), DAMAGED);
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
    size_t kept = 0;
    int slots = 3;
    if (!whole) {
        double sum = 0, seen = 0;
        for (auto& p : piece) sum += double(room(p));
        least += int64_t(room(rest) + vectors + widest * size_t(slots)) + (compact ? 0 : longest * 256);
        if (flags & ZD_DISK)
            least += talks * 2 *
                     (longest / R * int64_t(usual) +
                      (compact ? int64_t(segment) : h.layers * ((int64_t(usual) + PAGE - 1) / PAGE * PAGE)));
        if (memory < 0) return;
        // A megabyte of the table of guesses saves more time than one of the weights.
        if (h.guess && memory - least >= h.bytes - last) {
            memory -= h.bytes - last;
            hints = Map(size_t(h.bytes - last));
            hint = hints.p;
        }
        // More rows per pass and more reading ahead, if at least as much is left for weights.
        const int64_t more = batch * row + int64_t(widest);
        if (memory - least > 2 * more) {
            memory -= more;
            batch *= 2;
            slots = 4;
        }
        const double share = std::max(0., double(memory - least) / sum);
        // Evenly spread, so reading overlaps with computing.
        for (size_t i = 0; i < piece.size(); i++) {
            const size_t n = room(piece[i]);
            seen += double(n);
            if (double(kept + n) <= share * seen) {
                keep[i] = true;
                kept += n;
            }
        }
        if (kept) held = Map(kept);
    }
    Sha sha;
    std::memset(top + offsetof(Header, digest), 0, sizeof h.digest);
    sha.add(top, HEAD);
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
            sha.add(w.t.base + p.from, size_t(p.to - p.from));
            if (i % 4 == 1 && !c.first) {
                const uint8_t* v = w.t.base + p.from;
                if (compact)
                    numbers(reinterpret_cast<const float16_t*>(v), int64_t(vectors / 2));
                else
                    numbers(reinterpret_cast<const float*>(v), int64_t(vectors / 4));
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
    sha.add(base + h.small, size_t(rest.to - h.small));
    // The sines of exact files and the table of likely next tokens.
    for (int64_t o = rest.to, n; o < h.bytes; o += n) {
        n = std::min<int64_t>(h.bytes - o, WIDTH);
        const uint8_t* p = whole ? base + o : one.p;
        if (!whole) transfer(f.n, false, one.p, size_t(n), o, "cannot read the weight file");
        sha.add(p, size_t(n));
        if (!compact && o < h.turn + turns)
            numbers(reinterpret_cast<const float*>(p), std::min(n, h.turn + turns - o) / 4);
        const int64_t from = std::max(o, last);
        if (hints.n && from < o + n) std::memcpy(hints.p + (from - last), p + (from - o), size_t(o + n - from));
    }
    uint8_t digest[32];
    sha.end(digest);
    need(at == h.small && !std::memcmp(digest, h.digest, 32),
         "the weight file is damaged: its checksum does not match");
    if (h.guess) {
        GuessFile g;
        if (whole) hint = base + last;
        if (!hint) transfer(f.n, false, one.p, GuessFile::PAGE, last, "cannot read the weight file");
        std::memcpy(&g, hint ? hint : one.p, sizeof g);
        need(
            g.pages > 0 && int64_t(g.pages) + 1 <= (h.bytes - last) / GuessFile::PAGE && (g.bits == 16 || g.bits == 20),
            DAMAGED);
        guesses = g;
    }
    // The feed closes it.
    if (!whole) {
        resident = room(rest) + vectors + held.n + hints.n;
        feed.reset(new Feed(f.n, piece, slots));
        f.n = -1;
    }
}

extern "C" {
const char* zd_error(void) { return message.c_str(); }
}

zd_model* open_model(const char* path, int threads, int flags, int64_t memory, int talks) {
    zd_model* out = nullptr;
    guard([&] {
        need(path && threads >= 0 && threads <= 64 && !(flags & ~15) && memory >= 0, "invalid arguments");
        std::unique_ptr<zd_model> m(new zd_model);
        m->threads = threads;
        m->flags = flags;
        m->talks = talks;
        m->fault = flags & ZD_FAULT;
        m->isa = flags & ZD_SCALAR ? scalar_isa() : flags & ZD_NEON || !sme_isa() ? neon_isa() : sme_isa();
        m->open(path, memory);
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

void zd_close(zd_model* m) {
    if (m && m->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete m;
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
                           : size_t(h.layers) * (Exact::head(int(h.kv)) + size_t(2 * h.kv) * (16 + 16 * 16 * 15)))};
    std::copy_n(v, 10, o);
    return 0;
}

const char* zd_tier(const zd_model* m) { return m->isa->name; }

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
        {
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
        if (s->file >= 0) {
            std::vector<uint8_t> part(size_t(1) << 20);
            o->stamp = s->stamp;
            for (int l = 0; l < int(s->m->h.layers); l++) {
                for (size_t at = 0, all = s->spot(l, s->stored / R), k; at < all; at += k) {
                    k = std::min(part.size(), all - at);
                    transfer(s->file, false, part.data(), k, s->region(l) + int64_t(at), NO_FILE);
                    transfer(o->file, true, part.data(), k, s->region(l) + int64_t(at), NO_FILE);
                }
                if (s->stored % R) {
                    const uint8_t* r = s->open_record(l, s->kv);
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
        std::vector<uint8_t> raw(m.most);
        const Layer& f = m.l[size_t(l)];
        for (int g = 0; g < G; g++)
            for (int p = 0; p * R < s->n; p++) {
                const int k = std::min(R, s->n - p * R);
                if (m.compact) { // in the units of the file
                    const Slot& c = f.slot[size_t(g)];
                    s->fetch(l, p, c.at, Slot::scales + size_t(c.k.bytes + c.v.bytes), raw.data());
                    int8_t b[R * HD];
                    cache_read(value ? c.v : c.k, raw.data() + Slot::scales + (value ? c.k.bytes : 0), b,
                               {8 * 4 * R, 4 * R, 16});
                    for (int t = 0; t < k; t++, o += HD) {
                        const float x = float(reinterpret_cast<const float16_t*>(raw.data())[value * R + t]);
                        for (int d = 0; d < HD; d++)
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
        need(l >= -1 && l < m->h.layers && i >= 0 && i < 4 && !m->feed,
             "invalid matrix, or a model with a memory limit");
        const Matrix& w = l < 0 ? m->table : m->l[size_t(l)].m[i];
        const size_t n = size_t(w.t.k) * R;
        std::vector<int8_t> a(n), b(n);
        std::vector<uint16_t> list(size_t(w.t.k / 4));
        alignas(16) int32_t sum[R];
        for (int p = 0; p < w.t.panels; p++, o += n) {
            const int two = tree_unfold(w.t, p, a.data(), sum, list.data(), b.data());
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
        std::vector<int64_t> v;
        if (std::strcmp(roles[0], "system")) m->text.message("system", m->text.system(), v);
        for (int i = 0; i < n; i++) m->text.message(roles[i], texts[i], v);
        m->text.answer(v);
        c = int64_t(v.size());
        if (c <= cap) std::copy(v.begin(), v.end(), ids);
    });
    return c;
}

const char* zd_note(const zd_model* m) { return m->note.c_str(); }

int zd_stats(zd_model* m, int64_t* o) {
    std::fill_n(o, 8, 0);
    std::lock_guard<std::mutex> g(m->lock);
    o[0] = m->h.bytes;
    for (auto& s : m->idle) {
        o[1] += int64_t(s->work.n);
        for (auto& a : s->arena) o[1] += int64_t(a.raw.n);
    }
    o[2] = m->sets;
    o[3] = m->selections;
    o[4] = m->exact;
    o[5] = m->feed ? int64_t(m->resident + m->feed->bytes()) : 0;
    o[6] = m->spill ? int64_t(m->spill->bytes()) : 0;
    o[7] = m->feed ? m->least : 0;
    return 0;
}
}
