// The forward pass, opening of weight files, sessions, and the C interface.
#include "deep.hpp"
#include "hybrid.hpp"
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
// Most rows of a prompt in one pass, fewer with a memory limit. This bounds the workspace and cannot change a result.
constexpr int SEGMENT = 1024;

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
    // The attention of kinds 3 and 4 needs nothing from here.
    const bool deep = h.kind >= 3;
    const size_t wide = deep ? 0 : size_t(h.head ? h.head : HD), D = size_t(h.dim),
                 K = deep ? size_t(GROUPS * 4) : std::max({D, size_t(h.hidden), size_t(h.heads) * wide}),
                 P = deep ? size_t(R) : size_t(h.positions + 63) / 32 * 32, Q = h.kind ? 1 : size_t(h.heads / h.kv);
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
                        // See prepare(): up to four rows with all heads, and in compact files, with up to two rows, the sums.
                        take(4 * size_t(h.kv) * (P * (4 * size_t(h.heads / h.kv) + 4) + 256) +
                             size_t(2 * h.kv * PARTS * 2 * ((h.heads / h.kv + 7) & ~7)) * wide * 4),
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
    if (m->shape) {
        past = m->shape->make();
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
    past.reset();
    zd_close(m);
}

size_t zd_session::bytes() const {
    if (m->card) return size_t((*m->card)->bytes(n));
    if (past) return past->bytes();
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
    if (past) past->cut(k);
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
    std::shared_ptr<Source> source; // of a file that has not arrived completely
    if (f.n < 0 && errno == ENOENT && (source = Source::of(path))) {
        need(source->now().ready(), "the download of this model has only begun");
        f.n = ::open((std::string(path) + ".part").c_str(), O_RDONLY | O_CLOEXEC);
        if (f.n < 0) f.n = ::open(path, O_RDONLY | O_CLOEXEC); // it has just been completed
    }
    struct stat s;
    need(f.n >= 0, "cannot open the weight file");
    alignas(64) uint8_t top[HEAD];
    need(!fstat(f.n, &s) && S_ISREG(s.st_mode) && s.st_size >= HEAD && pread(f.n, top, HEAD, 0) == HEAD,
         "cannot read the weight file");
    std::memcpy(&h, top, sizeof h);
    const bool deep4 = h.kind == 3, mixed = h.kind == 4, large = h.kind >= 2;
    need(!std::memcmp(h.magic, "ZDARBOR", 8) && h.kind >= 0 && h.kind <= 4 &&
             (mixed    ? h.version == 9
              : deep4 ? h.version == 8
              : large ? h.version == 6 || h.version == 7 || h.version == 10
                      : h.version == 5) &&
             h.storage >= 0 && h.storage <= (large && !h.experts ? 0 : 1),
         "not a ZeroDRAM weight file of this version");
    compact = h.kind != 0;
    if (h.version != 10) h.ways = h.window = 0;
    need(h.ways < 2 * SINKS && (!(h.ways & (BOUNDED | FOURS)) || h.experts) && !(h.ways & FOURS && h.storage), "unsupported geometry");
    // The part of the file that opening reads.
    const int64_t stop = large ? h.far : h.bytes;
    need(h.bytes == (source ? source->now().bytes : int64_t(s.st_size)) && h.small >= HEAD && h.small % 64 == 0 && stop >= HEAD && stop <= h.bytes &&
             stop % HEAD == 0 && h.small <= stop - SPARE,
         "the weight file is not complete");
    hd = large ? int(h.head) : HD;
    need(h.layers > 0 && h.layers <= 128 && h.dim > 0 && h.dim <= 8192 && h.dim % R == 0 && h.hidden > 0 &&
             h.hidden <= GROUPS * 4 && h.hidden % R == 0 && h.kv > 0 && h.kv <= h.heads && h.heads % h.kv == 0 &&
             h.heads <= 128 &&
             (deep4   ? hd == Past::WIDE && h.kv == 1
              : mixed ? hd >= HD && hd <= 512 && hd % HD == 0 && h.heads * hd <= GROUPS * 4
                      : h.heads <= 8 * h.kv && (hd == HD || hd == WIDE) && h.heads * hd <= GROUPS * 4) &&
             (large || h.heads * HD == h.dim) && h.vocab > 0 && h.vocab <= 1 << 20 && h.vocab % R == 0 &&
             h.positions > 0 && h.positions <= (large ? 1 << 17 : 1 << 20) && h.eps > 0 && h.scale >= 1e-8f &&
             h.scale <= 1e4f && h.zero >= 0 && h.zero <= 255,
         "unsupported geometry");
    need(large ? h.experts >= 0 && h.experts <= 1024 && h.experts % R == 0 && h.top >= 0 && h.top <= 32 &&
                     h.top <= h.experts && !h.top == !h.experts && h.share >= 0 && h.share * float(h.top) < .99f
               : !h.head && !h.experts && !h.top && !h.far && !h.first.tree && !h.seat && !h.expert && !h.share,
         "unsupported geometry");
    skip = h.share;
    if (deep4) {
        std::memcpy(&d, top + sizeof h, sizeof d);
        need(h.experts && h.experts <= 256 && d.parts == DeepLayerFile::PARTS && h.heads % d.parts == 0 &&
                 h.heads / d.parts * hd <= GROUPS * 4 && d.query > 0 && d.query <= h.dim && d.query % R == 0 &&
                 d.rank > 0 && d.rank % R == 0 && d.parts * d.rank <= GROUPS * 4 && d.choice > 0 &&
                 d.choice <= h.positions && d.limit > 0 && d.limit < 1e4f && d.scale > 0 && d.scale < 1e4f,
             "unsupported geometry");
    }
    const auto padded = [](int64_t n) { return (n + R - 1) / R * R; };
    // Hybrid models: numbers of the four branches, those of a recurrence and of an attention.
    constexpr int64_t UNIT = FlowShape::UNIT;
    int64_t four = 4 * h.dim, flows = 0, looks = 0;
    if (mixed) {
        std::memcpy(&hy, top + sizeof h, sizeof hy);
        need(h.experts && four <= GROUPS * 4 && hy.rank > 0 && hy.rank <= GROUPS * 4 && hy.rank % R == 0 && hy.keys > 0 &&
                 hy.keys <= 128 && hy.twins > 0 && hy.twins <= 128 && hy.keys * hy.twins * UNIT <= GROUPS * 4 && hy.asks > 0 &&
                 hy.asks <= 64 && hy.reach > 0 && hy.grams >= 0 && hy.grams <= 64 && hy.grams % 2 == 0,
             "unsupported geometry");
        need(!hy.grams || (hy.place >= 0 && hy.place < h.layers && hy.size > 0 && hy.size % R == 0 &&
                          hy.grams * int64_t(hy.size) <= GROUPS * 4 && hy.count > 0 && hy.count <= 16 && hy.size % hy.count == 0 &&
                          hy.window > 0 && hy.window <= 16 && hy.step > 0 && hy.step <= hy.window &&
                          hy.size / hy.count * hy.step % 8 == 0 && hy.size / hy.count * hy.step <= 8192),
             "unsupported geometry");
        const int64_t V = hy.keys * hy.twins;
        flows = 2 * (hy.keys + V) * UNIT + 2 * padded(V);
        looks = 2 * (h.heads + h.kv) * hd + (hy.asks + 1) * UNIT;
    }
    if (deep4 || mixed) {
        shared = 1;
        flags &= ~ZD_DISK; // conversations always stay in memory
    }
    const int64_t turns = (h.positions + 15) / 16 * 4096, G = h.kv, W = (h.heads + 2 * G) * hd, A = h.heads * hd,
                  K = shared ? GROUPS * 4 : std::max({h.dim, h.hidden, A}), E = h.experts,
                  each1 = E + shared; // experts of a layer
    const int64_t last = h.guess ? int64_t(h.guess) * GuessFile::PAGE : stop;
    need(h.guess >= 0 && last >= h.small + SPARE && last <= stop - (h.guess ? 2 * GuessFile::PAGE : 0), DAMAGED);
    need(compact || (h.turn >= h.small && h.turn % 64 == 0 && h.turn <= last && turns <= last - h.turn), DAMAGED);
    const Piece rest{h.small, compact ? last : h.turn};
    vectors = size_t(shared ? 0 : compact ? (4 * h.dim + 2 * A + (E ? 0 : h.hidden) + (large && !(h.ways & RAW) ? 2 * G * hd : 0) + (h.ways & SINKS ? h.heads : 0)) * 2 : h.dim * 8);
    // Pages that a pass touches at most, for conversations of up to 2048 tokens: scratch of the threads and rows of a
    // prompt.
    const int64_t longest = std::min<int64_t>((h.positions + R - 1) / R * R, 2048),
                  row = deep4   ? 4 * (6 * h.dim + d.query + 9 * Past::WIDE + 2 * h.heads + A + h.heads * Past::INDEX +
                                       d.parts * d.rank) + K
                        : mixed ? 4 * (2 * four + 2 * h.dim + 8 + std::max(flows, looks) +
                                       std::max({hy.keys * hy.twins * UNIT, A, int64_t(hy.grams * hy.size)})) + K
                                : 4 * (h.dim + std::max(W, h.hidden)) + K,
                  own = shared ? 0
                        : compact ? longest * (4 * hd + 16)
                                : longest * (128 * h.heads / G + 64) + CHUNK * HD * 4 + h.heads / G * R * HD * 8;
    batch = SEGMENT / 8;
    // Experts: a thread has the rows of one, and a few rows need the results of all.
    chunk = size_t(K + 4 * h.hidden + 4 * h.dim);
    line = size_t(row + h.dim + 4 * (E + 2 * (h.top + shared)));
    const auto crowd = [&](int64_t t, int64_t rows) {
        return E ? t * std::min<int64_t>(rows, CHUNKS) * int64_t(chunk) + rows * (int64_t(line) - row) +
                       FEW * (h.top + shared) * (7 * h.hidden + 4 * h.dim)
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
    if (source) {
        need(!graphics || shared, "a GPU needs the complete file, and the download has only begun");
        need(E, "the download of this model has only begun");
        if (!memory) memory = h.bytes + h.bytes / 4 + 2 * least; // room for everything, but not as a mapping
    }
    // Packed experts cannot be used where they lie in the file, and those that go to a GPU leave the memory.
    if (((h.storage && large) || (graphics && shared)) && !memory) {
        const int64_t all = int64_t(sysconf(_SC_PHYS_PAGES)) * sysconf(_SC_PAGESIZE);
        memory = std::min(2 * h.bytes, all / 4 * 3) + 2 * least;
    }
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
#if defined(__APPLE__)
        if (E && !source) { // the buffer for experts consists of pages of the file, see Store
            void* p = mmap(nullptr, size_t(h.bytes), PROT_READ, MAP_SHARED, f.n, 0);
            need(p != MAP_FAILED, "cannot map the weight file");
            distant.p = static_cast<uint8_t*>(p);
            distant.n = size_t(h.bytes);
        }
#endif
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
    if (h.storage && !large) {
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
    floats(h.norm, mixed ? four : h.dim);
    if (deep4)
        inside(d.layer, h.layers * int64_t(sizeof(DeepLayerFile)), 64);
    else if (mixed)
        inside(hy.layer, h.layers * int64_t(sizeof(HybridLayerFile)), 64);
    else
        inside(h.layer, h.layers * int64_t(sizeof(LayerFile)), 64);
    if (compact) {
        const int64_t angles = (128 + (h.positions + 127) / 128) * (shared ? Branched::PAIRS : hd / 2);
        floats(h.cos, angles);
        floats(h.sin, angles);
        if (deep4) {
            floats(d.cos, angles);
            floats(d.sin, angles);
        }
        floats(h.input, h.dim);
        need(table.unit > 0 && table.base > 0, DAMAGED);
        const bool wide = h.vocab > 65536;
        inside(h.place, h.vocab * (wide ? 4 : 2), 64);
        where = {base + h.place, wide};
    }
    const ExpertFile* expert = nullptr;
    int64_t largest = 0, packed = 0, area = 0;
    if (E) {
        inside(h.expert, h.layers * each1 * int64_t(sizeof(ExpertFile)), 64);
        expert = at<ExpertFile>(h.expert);
        for (int64_t i = 0; i < h.layers * each1; i++) {
            const ExpertFile& y = expert[i];
            need(y.at() >= h.far && (h.version > 6 || !y.often()) && y.bytes <= h.bytes - y.at() && !y.units() == !h.storage, DAMAGED);
            need(y.room() <= 6 * h.dim * h.hidden + 64 * PAGE || !h.storage, DAMAGED);
            largest = std::max(largest, y.room());
            if (h.storage) packed = std::max<int64_t>(packed, y.bytes);
            area += (y.room() + SPARE + PAGE - 1) / PAGE * PAGE;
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
    for (int64_t i = 0; deep4 && i < h.layers; i++) {
        const DeepLayerFile& y = at<DeepLayerFile>(d.layer)[i];
        need(!y.ratio || y.ratio == 4 || y.ratio == 128, DAMAGED);
        const bool two = y.ratio == 4;
        const int64_t D = h.dim, Q = d.query, V = Past::WIDE, I = Past::INDEX, both = two ? 2 : 1;
        DeepLayer o{};
        o.ratio = y.ratio;
        o.m[0] = matrix(y.m[0], D, padded(Q + V + (y.ratio ? 2 * both * V : 0) + (two ? h.heads + 4 * I : 0)), 0, lead);
        o.m[1] = matrix(y.m[1], Q, A + (two ? h.heads * I : 0), 0, lead);
        for (int g = 0; g < d.parts; g++) o.m[2 + g] = matrix(y.m[2 + g], A / d.parts, d.rank, 0, lead);
        o.m[2 + d.parts] = matrix(y.m[2 + d.parts], d.parts * d.rank, D, 0, lead);
        o.m[3 + d.parts] = matrix(y.m[3 + d.parts], D, E, 0, lead);
        int64_t spot = y.half;
        const auto half = [&](int64_t n) {
            const int64_t p = std::exchange(spot, spot + 2 * n);
            inside(p, 2 * n, 2);
            numbers(at<float16_t>(p), n);
            return at<float16_t>(p);
        };
        const auto full = [&](int64_t n) {
            const int64_t p = std::exchange(spot, spot + 4 * n);
            inside(p, 4 * n, 4);
            numbers(at<float>(p), n);
            return at<float>(p);
        };
        for (auto& v : o.mix) v = half(Deep::BRANCHES * D * Deep::MIX);
        for (auto* v : {&o.n1, &o.z1, &o.n2, &o.z2}) *v = half(D);
        for (auto* v : {&o.qn, &o.zq}) *v = half(Q);
        for (auto* v : {&o.ao, &o.zo}) *v = half(A);
        o.kn = half(V);
        if (y.ratio) {
            o.cn = half(V);
            o.place = half(y.ratio * both * V);
        }
        if (two) {
            o.icn = half(I);
            o.iplace = half(y.ratio * both * I);
        }
        spot = y.whole;
        for (auto& v : o.base) v = full(Deep::MIX);
        o.sink = full(h.heads);
        if (y.hash) {
            inside(y.hash, h.vocab * h.top, 1);
            o.hash = at<uint8_t>(y.hash);
            for (int64_t j = 0; j < h.vocab * h.top; j++) need(o.hash[j] < E, DAMAGED);
        } else
            o.bias = full(E);
        deep.push_back(o);
    }
    if (mixed) {
        int64_t spot;
        const auto half = [&](int64_t n) {
            const int64_t p = std::exchange(spot, spot + 2 * n);
            inside(p, 2 * n, 2);
            numbers(at<float16_t>(p), n);
            return at<float16_t>(p);
        };
        const int64_t D = h.dim, V = hy.keys * hy.twins * UNIT;
        for (int64_t i = 0; i < h.layers; i++) {
            const HybridLayerFile& part = at<HybridLayerFile>(hy.layer)[i];
            HybridLayer o{};
            o.looks = hy.looks[i / 64] >> i % 64 & 1;
            const bool grams = hy.grams && i == hy.place;
            const int64_t size[HybridLayerFile::COUNT][2] = {
                {hy.grams * hy.size, grams ? four + D : 0}, {four, padded(hy.rank + 4)}, {hy.rank, four},
                {D, o.looks ? looks : flows},             {o.looks ? A : V, D},       {four, padded(hy.rank + 4)},
                {hy.rank, four},                           {D, padded(E + 1)}};
            for (int j = 0; j < HybridLayerFile::COUNT; j++)
                if (size[j][1]) o.m[j] = matrix(part.m[j], size[j][0], size[j][1], 0, lead);
            spot = part.front;
            for (int j = 0; j < 2; j++) {
                Gate& g = o.gate[j];
                for (auto* v : {&g.n, &g.z, &g.w}) *v = half(four);
                g.s = half(D);
            }
            for (auto* v : {&o.ao, &o.zo}) *v = half(size[4][0]);
            if (o.looks) {
                for (auto* v : {&o.nq, &o.nk}) *v = half(G * hd);
                for (auto* v : {&o.iq, &o.ik}) *v = half(UNIT);
            } else {
                o.conv = half(4 * (2 * hy.keys * UNIT + V));
                o.rate = half(V / UNIT);
                for (int64_t j = 0; j < V / UNIT; j++) need(float(o.rate[j]) <= 0, DAMAGED);
            }
            if (grams) {
                o.pg = half(four);
                o.pc = half(4 * four);
            }
            hybrid.push_back(o);
        }
        tail.m[0] = matrix(hy.last[0], four, hy.rank, 0, lead);
        tail.m[1] = matrix(hy.last[1], hy.rank, four, 0, lead);
        spot = hy.front;
        for (auto* v : {&tail.g.n, &tail.g.z}) *v = half(four);
        if (hy.grams) {
            floats(hy.book, int64_t(hy.count) << hy.window);
            inside(hy.prime, hy.grams * 16, 8);
            int64_t rows = 0;
            for (int j = 0; j < hy.grams; j++) {
                const int64_t *p = at<int64_t>(hy.prime) + 2 * j;
                need(p[0] > 0 && p[0] < int64_t(1) << 40 && p[1] >= 0 && p[1] < int64_t(1) << 40, DAMAGED);
                rows = std::max(rows, p[0] + p[1]);
            }
            const int64_t fit = (Hybrid::SHEET - 4) / (hy.size / hy.count * hy.step / 8),
                          bytes = (rows + fit - 1) / fit * Hybrid::SHEET;
            need(hy.gram >= h.far && hy.gram % Hybrid::SHEET == 0 && bytes <= h.bytes && hy.gram <= h.bytes - bytes, DAMAGED);
        }
    }
    for (int64_t i = 0; !shared && i < h.layers; i++) {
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
        int64_t back = int64_t(vectors / 2);
        if (h.ways & SINKS) o.sink = half(back -= h.heads);
        if (large && !(h.ways & RAW)) {
            o.nk = half(back -= G * hd);
            o.nq = half(back -= G * hd);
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
    if (deep4) shape.reset(new PastShape(*this));
    if (mixed) shape.reset(new FlowShape(*this));
    if (shape) segment = shape->bytes;
    // Pieces in the order of a pass: the layers, then the token table, which comes first in the file. The matrices
    // follow each other.
    std::vector<Matrix*> all{&table};
    for (auto& y : l)
        for (auto& w : y.m)
            if (w.t.panels) all.push_back(&w);
    for (auto& y : deep)
        for (auto& w : y.m) all.push_back(&w);
    for (auto& y : hybrid)
        for (auto& w : y.m)
            if (w.t.panels) all.push_back(&w);
    for (auto& w : tail.m)
        if (w.t.panels) all.push_back(&w);
    const size_t each = E ? 3 : 4; // matrices of a layer, not of kinds 3 and 4
    const auto router = [&](size_t i) {
        for (auto& y : deep)
            if (all[i] == y.m + DeepLayerFile::COUNT - 1) return true;
        for (auto& y : hybrid)
            if (all[i] == y.m + HybridLayerFile::COUNT - 1) return true;
        return !shape && E && i && i % each == 0;
    };
    const auto begin = [&](size_t i) {
        return !i                      ? HEAD
               : i == all.size()       ? h.small
               : i % each == 1 && !shape ? l[i / each].front
                                       : all[i]->start(0);
    };
    for (size_t i = 0; i < all.size(); i++) all[i]->end = begin(i + 1);
    std::vector<Piece> piece;
    size_t widest = 0;
    for (size_t i = 1; i <= all.size(); i++) {
        Matrix& w = *all[i % all.size()];
        const int64_t from = begin(i % all.size());
        need(shape || i % each != 1 || i == all.size() || w.start(0) >= from + int64_t(vectors), DAMAGED);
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
    size_t kept = 0, buffer = 0, windows = 0, rows = 0;
    int slots = 3;
    if (!whole && E) {
        buffer = Store::least(size_t(largest), threads, size_t(packed));
        // The buffer lends memory to conversations. Those of kinds 3 and 4 have no other place, so there is always enough
        // for one with several thousand tokens. Longer ones and more of them take the memory of experts, and they wait for
        // each other if there is no more: see Scheduler::less.
        if (shape) buffer += shape->room(int(std::min<int64_t>((h.positions + R - 1) / R * R, 8192)));
        least += int64_t(buffer);
    }
    if (!whole) {
        // The routers stay in memory: they know early which experts must be read.
        for (size_t i = 0; E && i < all.size(); i++)
            if (router(i))
                for (const Part& c : all[i]->part) {
                    keep[size_t(c.piece)] = true;
                    kept += room(piece[size_t(c.piece)]);
                }
        if (E && (!shape || mixed)) ways = Map(size_t(h.layers * h.dim * (mixed ? 16 : 4)));
        for (size_t i = 0; i < hybrid.size() && ways.n; i++) // gates that are half open
            for (size_t c = size_t(4 * h.dim), k = 0; k < c; k++)
                reinterpret_cast<float*>(ways.p)[i * c + k] = .5f * float(hybrid[i].gate[1].w[k]);
        if (E && shape) foresight.shape(int(h.layers), int(h.experts));
        least += int64_t(kept + ways.n + foresight.bytes());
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
        while (batch < (shape ? SEGMENT : E ? 4 * SEGMENT : SEGMENT / 4)) {
            const int64_t more = batch * row + int64_t(widest) + crowd(threads, 2 * batch) - crowd(threads, batch);
            if (memory - least <= (E ? 4 : 2) * more) break;
            memory -= more;
            batch *= 2;
            slots = 4;
        }
        const double share = graphics && !shared ? 0 : std::max(0., double(memory - least) / sum);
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
        // Neighbours that stay become one piece. So a product is one job for the threads, not one for every piece, and
        // less memory is lost between them.
        std::vector<Piece> joined;
        std::vector<bool> stays;
        kept = 0;
        for (size_t i = 1; i <= all.size(); i++) {
            std::vector<Part> part;
            for (const Part& c : all[i % all.size()]->part) {
                const Piece& p = piece[size_t(c.piece)];
                const bool stay = keep[size_t(c.piece)];
                if (!part.empty() && stay && stays.back()) {
                    kept -= room(joined.back());
                    joined.back().to = p.to;
                    part.back().last = c.last;
                } else {
                    part.push_back({c.first, c.last, int(joined.size())});
                    joined.push_back(p);
                    stays.push_back(stay);
                }
                if (stay) kept += room(joined.back());
            }
            all[i % all.size()]->part = std::move(part);
        }
        piece = std::move(joined);
        keep = std::move(stays);
        if (kept) held = Map(kept);
        // What is left is for the experts, and what the conversations will need, as long as they do not need it.
        if (E) {
            buffer += size_t(std::max<int64_t>(0, memory - least + int64_t(routers) - int64_t(kept))) + windows;
            const size_t talk = flags & ZD_DISK ? size_t(talks * (longest / R)) * segment : 0;
            if (!shape) buffer = std::min(buffer, size_t(area) + Store::least(size_t(largest), threads, size_t(packed)) + windows + talk);
            // The rows of a long pass have their own part of the limit, which is free most of the time.
            rows = loan(*this, batch);
            buffer += rows;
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
            if (!shape && i % each == 1 && !c.first) {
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
    if (source && flags & ZD_LOCAL) {
        for (int64_t e = 0; e < h.layers * each1; e++) gone.push_back(!source->has(int(e)));
        for (int64_t i = 0; i < h.layers; i++) {
            const uint8_t* const g = without(i);
            need(std::count(g, g + E, 0) >= h.top && !std::count(g + E, g + each1, 1),
                 "too little of this model is on the computer to use it without the network");
        }
    }
    if (E) {
        const Tight::Form form{int(h.dim), int(h.hidden), deep4};
        CopyFile lighter; // the habits are those with the original
        std::memcpy(&lighter, top + COPY, sizeof lighter);
        const int copy = whole ? -1 : dup(f.n);
        need(whole || copy >= 0, "cannot read the weight file");
        store.reset(new Store(copy, whole ? base : distant.p, expert, int(h.layers * each1), int(each1), whole ? 0 : buffer,
                              Store::least(size_t(largest), threads, size_t(packed)), windows, rows,
                              [this](int e, const uint8_t* p, size_t n) { return sound(e, p, int64_t(n)); }, std::move(source),
                              h.storage ? &form : nullptr,
                              flags & ZD_LEARN ? std::make_unique<Habits>(path, lighter.good() ? lighter.bytes : h.bytes, size_t(h.layers * each1)) : nullptr));
    }
    // The feed closes it.
    if (!whole) {
        resident = room(rest) + vectors + held.n + hints.n;
        feed.reset(new Feed(f.n, piece, slots));
        f.n = -1;
    }
}

// Is this expert with so many bytes what the converter has written, and do its kernels stay inside of it? The checksums of a
// packed one have been compared already.
bool zd_model::sound(int e, const uint8_t* p, int64_t bytes) const {
    const int D = int(h.dim), M = int(h.hidden), P = (2 * M + D) / R;
    const bool sized = h.kind == 3;
    const int64_t top = int64_t(sizeof(ExpertHead)) + (sized ? 4 : 2) * M + 4 * P;
    if (bytes < top || (!h.storage && checksum(p, size_t(bytes)) != at<ExpertFile>(h.expert)[e].check)) return false;
    const Expert x(p, D, M, sized, h.ways & FOURS);
    const uint32_t* start = x.t[0].grid;
    for (int i = 0; i < P; i++) {
        const int64_t from = i ? int64_t(start[i]) * 16 : top + 128,
                      to = i + 1 < P ? int64_t(start[i + 1]) * 16 - 128 : bytes;
        if (int64_t(start[i]) * 16 < from || to > bytes) return false;
        const int part = i >= 2 * M / R;
        if (!tree_check(x.t[part], part ? i - 2 * M / R : i, from, to)) return false;
        const float16_t* v = reinterpret_cast<const Side*>(p + int64_t(start[i]) * 16)[-1].scale;
        for (int j = 0; j < 2 * R; j++)
            if (!std::isfinite(float(v[j]))) return false;
    }
    for (int i = 0; i < M; i++)
        if (!std::isfinite(float(x.mean[i])) || (x.size && !std::isfinite(float(x.size[i])))) return false;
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
        need(path && threads >= 0 && threads <= 64 && !(flags & ~63) && memory >= 0 && gpu_memory >= 0,
             "invalid arguments");
        need(gpu < 0 || !(flags & ZD_DISK), "conversations cannot be on the disk and on a GPU");
        std::unique_ptr<zd_model> m(new zd_model);
        m->threads = threads;
        m->flags = flags;
        m->talks = talks;
        m->fault = flags & ZD_FAULT;
        m->isa = flags & ZD_SCALAR ? scalar_isa() : flags & ZD_NEON || !sme_isa() ? neon_isa() : sme_isa();
        m->open(path, memory, gpu >= 0);
        if (gpu >= 0 && m->shared) {
            m->aide = helper(*m, gpu, gpu_memory);
            m->store->share(*m->aide);
        } else if (gpu >= 0) {
            need(m->h.kind == 2, "only files of large models can use a GPU");
            need(m->h.version != 10, "a GPU cannot run this model yet");
            m->card.reset(new Card(*m, gpu, gpu_memory));
            m->batch = (*m->card)->rows();
        }
        if (m->flags & ZD_DISK) {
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

int zd_prefer(zd_model* m, float margin) {
    return guard([&] {
        need(m && m->h.experts, "only models with experts can prefer some");
        need(!m->card, "the experts on a GPU are always the best ones");
        need(margin >= 0 && margin <= 100, "the margin is too large");
        m->prefer = margin;
    });
}

int zd_rough(zd_model* m, float share) {
    return guard([&] {
        need(m && m->h.experts && m->h.storage, "only models with packed experts can read them without their last bits");
        need(!m->card, "a GPU needs all bits");
        need(share >= 0 && share <= 1, "the share is too large");
        m->rough = share;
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

const char* zd_tier(const zd_model* m) { return m->card ? (*m->card)->name() : m->aide ? m->aide->name() : m->isa->name; }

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

// The pass of a file of kind 3 or 4.
static std::unique_ptr<Branched> branched(zd_model& m, Scratch& z) {
    if (m.h.kind == 4) return std::make_unique<Hybrid>(m, z);
    return std::make_unique<Deep>(m, z);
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
            if (s->past)
                branched(*s->m, *z)->append(*s, ids, n, hidden, cancel);
            else {
                Decoder d(*s->m, *z);
                if (domain == ZD_PROMPT && n > 1)
                    d.prompt(*s, ids, n, hidden, cancel);
                else
                    d.append(*s, ids, n, hidden, cancel);
            }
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
                need(!parent || parent[i] == -2 || !v[i].session->past, "this model cannot try several ways at once");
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
            if (m->shape)
                branched(*m, *z)->lanes(v, n);
            else
                Decoder(*m, *z).lanes(v, parent, n);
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
        if (s->past) { // the records are shared
            o->past->follow(*s->past);
            o->n = s->n;
            c = o.release();
            return;
        }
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

int zd_unfold(zd_model* m, int l, int i, int16_t* o) {
    return guard([&] {
        need(m, "no model");
        const int kind = int(m->h.kind), E = int(m->h.experts) + m->shared,
                  first = kind == 4 ? HybridLayerFile::COUNT : kind == 3 ? DeepLayerFile::COUNT : 4; // then the experts
        need(l >= -1 && l < m->h.layers && i >= 0 &&
                 (l < 0 ? i < 1 + (m->first.t.panels > 0) + (kind == 4 ? 2 : 0) : i < first + 2 * E),
             "invalid matrix");
        const auto some = [&](const Tree& t, int from, int to) {
            const size_t n = size_t(t.k) * R;
            std::vector<int8_t> a(n), b(n);
            std::vector<uint16_t> list(size_t(t.k / 4));
            alignas(16) int32_t sum[R];
            for (int p = from; p < to; p++) {
                const int two = tree_unfold(t, p, a.data(), sum, list.data(), b.data());
                int16_t* const q = o + size_t(p) * n;
                for (size_t j = 0; j < n; j++) q[j] = a[j];
                for (size_t j = 0; j < size_t(two) * 128; j++) {
                    int16_t& v = q[size_t(list[j / 128]) * 128 + j % 128];
                    v = int16_t(v + 128 * b[j]);
                }
            }
        };
        std::lock_guard<std::mutex> g(m->pass);
        if (l >= 0 && i >= first) {
            const int e = l * E + (i - first) / 2;
            m->store->clear(0);
            m->store->plan(&e, nullptr, 1);
            const Tree t = Expert(m->store->take(e), int(m->h.dim), int(m->h.hidden), kind == 3, m->h.ways & FOURS).t[i & 1];
            some(t, 0, t.panels);
            m->store->drop(e);
            m->store->rest();
            return;
        }
        const Matrix& x = l < 0        ? (!i ? m->table : i == 1 && m->first.t.panels ? m->first : m->tail.m[i & 1])
                          : kind == 4 ? m->hybrid[size_t(l)].m[i]
                          : kind == 3 ? m->deep[size_t(l)].m[i]
                                      : m->l[size_t(l)].m[i];
        Tree t = x.t;
        if (m->feed && !x.part.empty()) {
            m->feed->start(x.part[0].piece);
            for (const Part& p : x.part) {
                t.base = m->feed->take(p.piece);
                some(t, p.first, p.last);
                m->feed->drop(p.piece);
            }
            m->feed->start(0);
            return;
        }
        Map raw;
        if (m->feed) { // this one stays in the file
            const Piece all{x.start(0), x.start(t.panels)};
            raw = Map(room(all));
            t.base = load(m->feed->fd(), all, raw.p);
        }
        some(t, 0, t.panels);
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

int64_t zd_moved(const zd_model* m) { return (m->store ? m->store->moved.load() : 0) + (m->feed ? m->feed->moved() : 0); }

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
    if (m->aide) {
        int64_t v[2];
        m->aide->stats(v);
        o[10] = v[0];
        o[11] = m->store->lifted();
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
