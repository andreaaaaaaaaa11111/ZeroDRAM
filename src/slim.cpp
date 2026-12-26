// See slim.hpp.
#include "slim.hpp"
#include "experts.hpp"
#include "habits.hpp"
#include "lighten.hpp"
#include "sha.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <numeric>
#include <span>
#include <sys/file.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

namespace zd {
namespace {
constexpr char NOTE[8] = {'Z', 'D', 'S', 'L', 'I', 'M', '0', '1'};
constexpr int64_t UNIT = Source::UNIT, PIECE = 16 << 20; // bytes of a request
constexpr int64_t LIST = 128 * 1025;                     // most experts of a file
constexpr int64_t SETTLE = 512 << 20;                    // so much may be lost if the power fails
constexpr int EPOCH = 256;                               // experts. After so many the steps of the others are chosen again
constexpr int STEPS = 9;
constexpr float STEP[STEPS] = {1, 1.5f, 1.75f, 2, 2.5f, 3, 4, 6, 8};

// Bits of a weight of an expert, and what every step after the first makes of its size and does to its weights: the mean square
// of the changes, in squares of half the distance between two numbers. The numbers of the original are OWN such squares away
// from the weights as they were before they were compressed.
constexpr float OWN = .28f;

struct Effect {
    float bits, size[STEPS - 1], harm[STEPS - 1];
};

// Measured with 400 experts of Qwen4 35B.
constexpr Effect USUAL[] = {
    {.45f, {.375f, .357f, .322f, .302f, .290f, .275f, .265f, .264f},
     {.328f, .346f, .390f, .420f, .445f, .485f, .539f, .556f}},
    {1.31f, {.273f, .242f, .153f, .087f, .063f, .043f, .036f, .035f},
     {.970f, 1.050f, 1.290f, 1.522f, 1.657f, 1.828f, 1.935f, 1.954f}},
    {1.79f, {.448f, .400f, .283f, .169f, .116f, .058f, .032f, .027f},
     {1.048f, 1.221f, 1.660f, 2.212f, 2.635f, 3.308f, 3.887f, 4.090f}},
    {2.23f, {.571f, .515f, .391f, .237f, .169f, .081f, .037f, .026f},
     {1.041f, 1.304f, 1.904f, 2.842f, 3.529f, 4.823f, 6.087f, 6.696f}},
    {2.76f, {.675f, .606f, .502f, .358f, .271f, .146f, .062f, .035f},
     {1.01f, 1.40f, 2.03f, 3.14f, 4.23f, 6.56f, 9.63f, 11.52f}},
    {3.27f, {.741f, .670f, .584f, .464f, .372f, .220f, .096f, .050f},
     {.99f, 1.46f, 2.10f, 3.21f, 4.59f, 8.03f, 13.56f, 17.52f}},
    {3.71f, {.779f, .714f, .642f, .541f, .452f, .307f, .150f, .084f},
     {1.00f, 1.48f, 2.09f, 3.17f, 4.67f, 8.47f, 16.56f, 23.12f}},
    {4.43f, {.826f, .768f, .714f, .629f, .552f, .426f, .263f, .162f},
     {.97f, 1.47f, 2.03f, 3.09f, 4.61f, 8.62f, 18.94f, 31.05f}},
    {5.31f, {.870f, .815f, .781f, .707f, .648f, .545f, .402f, .296f},
     {.89f, 1.48f, 1.92f, 3.03f, 4.44f, 8.32f, 19.22f, 34.84f}},
};

// With 330 of DeepSeek V4 Flash. The sizes are those of packed experts, compared with packed ones.
constexpr Effect DEEP[] = {
    {.51f, {.100f, .092f, .073f, .062f, .057f, .052f, .050f, .049f},
     {.443f, .451f, .472f, .489f, .501f, .517f, .532f, .538f}},
    {.98f, {.163f, .147f, .092f, .056f, .043f, .031f, .025f, .024f},
     {.833f, .865f, .981f, 1.079f, 1.136f, 1.213f, 1.279f, 1.301f}},
    {1.57f, {.379f, .344f, .242f, .142f, .102f, .053f, .028f, .021f},
     {1.039f, 1.158f, 1.497f, 1.922f, 2.209f, 2.725f, 3.260f, 3.551f}},
    {1.99f, {.529f, .480f, .355f, .216f, .162f, .078f, .032f, .020f},
     {1.032f, 1.246f, 1.786f, 2.532f, 3.028f, 4.165f, 5.321f, 5.880f}},
    {2.53f, {.652f, .593f, .485f, .307f, .236f, .132f, .050f, .028f},
     {1.02f, 1.34f, 1.95f, 3.16f, 4.00f, 5.81f, 8.53f, 10.02f}},
    {2.99f, {.750f, .667f, .582f, .439f, .347f, .196f, .086f, .040f},
     {.96f, 1.46f, 2.04f, 3.24f, 4.51f, 7.59f, 11.98f, 15.57f}},
    {3.52f, {.800f, .729f, .655f, .544f, .459f, .299f, .147f, .082f},
     {.96f, 1.47f, 2.07f, 3.18f, 4.56f, 8.49f, 15.64f, 21.66f}},
    {4.12f, {.835f, .772f, .719f, .630f, .551f, .420f, .248f, .151f},
     {.97f, 1.49f, 2.03f, 3.12f, 4.64f, 8.51f, 18.39f, 29.06f}},
    {4.88f, {.863f, .806f, .767f, .692f, .632f, .528f, .382f, .272f},
     {.91f, 1.49f, 1.94f, 3.07f, 4.53f, 8.42f, 18.96f, 33.72f}},
    {5.97f, {.871f, .828f, .792f, .728f, .684f, .605f, .497f, .414f},
     {.88f, 1.47f, 1.88f, 3.07f, 4.36f, 8.01f, 18.40f, 33.76f}},
};

std::span<const Effect> effects(int kind) { return kind == 3 ? std::span<const Effect>(DEEP) : std::span<const Effect>(USUAL); }

// Between the lines of a table.
float effect(std::span<const Effect> t, float bits, int step, bool size) {
    size_t i = 0;
    while (i + 2 < t.size() && bits > t[i + 1].bits) i++;
    const auto v = [&](const Effect& e) { return (size ? e.size : e.harm)[step - 1]; };
    return std::lerp(v(t[i]), v(t[i + 1]), std::clamp((bits - t[i].bits) / (t[i + 1].bits - t[i].bits), 0.f, 1.f));
}

int64_t up(int64_t n) { return (n + UNIT - 1) / UNIT * UNIT; }

double clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void put(int file, const void* from, int64_t n, int64_t at) {
    const char* p = static_cast<const char*>(from);
    while (n) {
        const ssize_t k = pwrite(file, p, size_t(n), at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) fail(errno == ENOSPC ? "the disk is full" : "cannot write to the disk");
        p += k;
        at += k;
        n -= k;
    }
}

void whole_read(int file, void* to, int64_t n, int64_t at) {
    char* p = static_cast<char*>(to);
    while (n) {
        const ssize_t k = pread(file, p, size_t(n), at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) fail("cannot read the disk");
        p += k;
        at += k;
        n -= k;
    }
}

// What has been written is on the disk now.
void settle_file(int file) {
#if defined(__APPLE__)
    if (!fcntl(file, F_FULLFSYNC)) return;
#endif
    if (fsync(file)) fail("cannot write to the disk");
}

// The work goes on for long and nobody waits for it: on a Mac it stays on the slow cores, or fast ones with a lower clock.
void calm() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
}

constexpr int64_t ENTRIES = (LIST * int64_t(sizeof(ExpertFile)) + UNIT - 1) / UNIT * UNIT, BYTES = (LIST + UNIT - 1) / UNIT * UNIT;
int64_t length(int64_t bytes) { return up(bytes) + 2 * ENTRIES + BYTES + 2 * UNIT; }
} // namespace

bool Slim::read(int file, int64_t size, Note& out) {
    static_assert(sizeof(Note) <= size_t(UNIT));
    bool good = false;
    for (int slot = 1; slot <= 2; slot++) {
        Note n;
        if (size < 2 * UNIT || pread(file, &n, sizeof n, size - slot * UNIT) != ssize_t(sizeof n) || std::memcmp(n.magic, NOTE, 8) ||
            n.check != checksum(reinterpret_cast<const uint8_t*>(&n), offsetof(Note, check)) || n.bytes <= 0 || length(n.bytes) != size)
            continue;
        if (!good || n.turn > out.turn) out = n;
        good = true;
    }
    return good;
}

bool Slim::look(const std::string& path, Now& out) {
    const int f = open(place(path).c_str(), O_RDONLY | O_CLOEXEC);
    if (f < 0) return false;
    struct stat s;
    Note n;
    const bool good = !fstat(f, &s) && read(f, s.st_size, n);
    if (good) {
        out = {};
        out.bytes = n.bytes;
        out.wish = n.wish;
        out.done = n.front + n.tail;
        std::vector<ExpertFile> list; // the original sizes are not here: about the same part of the experts
        Header h;
        std::memcpy(&h, n.top, sizeof h);
        if (const int64_t all = n.front ? h.layers * (h.experts + (h.kind >= 3)) : 0; all > 0 && n.done)
            out.done += int64_t(double(n.bytes - n.front - n.tail) * double(n.done) / double(all));
    }
    close(f);
    return good;
}

bool Slim::ready(const std::string& path, Now& out) {
    const int f = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f < 0) return false;
    struct stat s;
    Header h;
    CopyFile c;
    const bool good = !fstat(f, &s) && pread(f, &h, sizeof h, 0) == ssize_t(sizeof h) && h.bytes == s.st_size &&
                      pread(f, &c, sizeof c, COPY) == ssize_t(sizeof c) && c.good();
    close(f);
    if (!good) return false;
    out = {};
    out.bytes = out.done = c.bytes;
    out.whole = true;
    out.wish.bytes = c.size;
    std::copy_n(c.kind, Kinds::MOST, out.wish.kind);
    out.harm = c.harm;
    return true;
}

Slim::Slim(const std::string& p, const std::string& whole_file, const std::string& url, int64_t bytes, const Wish& w)
    : path(p), pull{url, bytes}, wish(w) {
    const std::string name = place(path);
    struct Guard {
        Slim* s;
        ~Guard() {
            if (!s) return;
            if (s->file >= 0) close(s->file);
            if (s->original >= 0) close(s->original);
        }
    } guard{this};
    if (!whole_file.empty()) {
        struct stat s;
        original = open(whole_file.c_str(), O_RDONLY | O_CLOEXEC);
        if (original < 0 || fstat(original, &s) || s.st_size != bytes) fail(("this is not the whole file: " + whole_file).c_str());
    } else
        cache = Source::of(path);
    file = open(name.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (file < 0) fail(("cannot write to the folder of " + name).c_str());
    if (flock(file, LOCK_EX | LOCK_NB)) fail("another program is making this copy");
    struct stat s;
    if (fstat(file, &s)) fail(("cannot read " + name).c_str());
    if (Now n; ready(name, n) && n.bytes == bytes) { // only its name is missing
        if (rename(name.c_str(), path.c_str())) fail("cannot write to the disk");
        working = false;
        whole = true;
        guard.s = nullptr;
        return;
    }
    if (!read(file, s.st_size, note) || note.bytes != bytes) {
        if (ftruncate(file, 0) || ftruncate(file, length(bytes))) fail("cannot write to the disk");
        note = {};
        std::memcpy(note.magic, NOTE, 8);
        note.bytes = bytes;
    }
    if (std::memcmp(&note.wish, &wish, sizeof wish)) { // the experts begin again
        note.wish = wish;
        note.done = note.at = note.tail = 0;
    }
    settled = note.done;
    table = up(bytes);
    stairs = table + ENTRIES;
    before = stairs + BYTES;
#if defined(__APPLE__)
    for (int f : {file, original}) // the memory is for the programs that somebody uses
        if (f >= 0) fcntl(f, F_NOCACHE, 1);
#endif
    if (cache) cache->load(false);
    times.assign(1, {clock(), 0});
    guard.s = nullptr;
    thread = std::thread([this] { run(); });
}

Slim::~Slim() {
    quit = true;
    if (thread.joinable()) thread.join();
    close(file);
    if (original >= 0) close(original);
}

Slim::Now Slim::now() {
    std::lock_guard<std::mutex> g(lock);
    Now n;
    n.bytes = pull.bytes;
    n.done = whole ? pull.bytes : used;
    n.wish = wish;
    n.working = working;
    n.whole = whole;
    n.error = error;
    const double t = clock();
    if (t > times.front().first + .2) n.speed = double(moved - times.front().second) / (t - times.front().first);
    n.dry = working && dry && n.speed <= 0;
    if (t > times.back().first + .5) {
        times.emplace_back(t, moved);
        if (times.size() > 40) times.pop_front();
    }
    return n;
}

void Slim::done(int64_t n) {
    std::lock_guard<std::mutex> g(lock);
    used += n;
    moved += n;
}

void Slim::run() {
    calm();
    std::string why;
    try {
        begin();
        front();
        experts();
        tail();
        finish();
    } catch (const Quit&) {
    } catch (const std::exception& e) { why = e.what(); }
    if (!whole) {
        try {
            settle();
        } catch (const std::exception&) {}
    }
    std::lock_guard<std::mutex> g(lock);
    working = false;
    error = why;
}

// Bytes of the original.
void Slim::get(int64_t at, int64_t n, uint8_t* to, bool again) {
    if (quit) throw Quit{};
    if (original >= 0) return whole_read(original, to, n, at);
    if (cache && !again && cache->read(at, n, to)) return;
    std::string why;
    const int64_t from = at;
    const auto take = [&](const char* p, int64_t k) {
        dry = false;
        begun = true;
        std::memcpy(to + (at - from), p, size_t(k));
    };
    const auto tries = [&] {
        dry = true;
        return begun ? Pull::PATIENT : Pull::TRIES;
    };
    if (pull(at, from + n, [&] { return !quit; }, take, tries, why)) return;
    if (quit) throw Quit{};
    throw std::runtime_error("a part of the model cannot come from the network: " + why);
}

// The results of `job` for the numbers below n. They are made side by side, and taken in their order.
void Slim::each(int64_t n, const std::function<Made(int64_t)>& job, const std::function<void(int64_t, Made&)>& take) {
    std::mutex m;
    std::condition_variable turn;
    int64_t next = 0, taken = 0;
    std::exception_ptr bad;
    const auto work = [&] {
        calm();
        std::unique_lock<std::mutex> g(m);
        while (!bad && next < n) {
            const int64_t i = next++;
            g.unlock();
            Made made;
            std::exception_ptr wrong;
            try {
                made = job(i);
            } catch (...) { wrong = std::current_exception(); }
            g.lock();
            turn.wait(g, [&] { return bad || taken == i; });
            if (bad) break;
            try {
                if (wrong) std::rethrow_exception(wrong);
                take(i, made);
            } catch (...) { bad = std::current_exception(); }
            taken++;
            turn.notify_all();
        }
    };
    const int fast = std::max(1, int(std::thread::hardware_concurrency()));
    std::vector<std::thread> crew;
    // Those that wait for the network do not compute.
    for (int64_t i = 1; i < std::min<int64_t>(n, original >= 0 ? std::clamp(fast / 2, 1, 4) : 6); i++) crew.emplace_back(work);
    work();
    for (auto& t : crew) t.join();
    if (bad) std::rethrow_exception(bad);
}

// The header and the table of the experts.
void Slim::begin() {
    if (!note.known) get(0, HEAD, note.top);
    std::memcpy(&h, note.top, sizeof h);
    const bool good = !std::memcmp(h.magic, "ZDARBOR", 8) && h.bytes == pull.bytes && h.kind >= 2 && h.kind <= 4 && h.version != 10 && h.experts > 0 && h.experts <= 1024 &&
                      h.layers > 0 && h.layers <= 128 && h.dim > 0 && h.dim <= 8192 && h.dim % R == 0 && h.hidden > 0 && h.hidden <= 32768 &&
                      h.hidden % R == 0 && h.far >= HEAD && h.far <= h.bytes && h.expert >= HEAD;
    const int64_t n = good ? h.layers * (h.experts + (h.kind >= 3)) : 0;
    if (!good || h.expert > h.far - n * int64_t(sizeof(ExpertFile))) fail("this model cannot get lighter");
    if (std::any_of(note.top + COPY, note.top + HEAD, [](uint8_t b) { return b; })) fail("this is a lighter copy already");
    old.resize(size_t(n));
    if (const int64_t size = n * int64_t(sizeof(ExpertFile)); note.known == n) {
        whole_read(file, old.data(), size, before);
    } else {
        get(h.expert, size, reinterpret_cast<uint8_t*>(old.data()));
        put(file, old.data(), size, before);
        note.known = n;
        settle();
    }
    order.resize(old.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return old[size_t(a)].at() < old[size_t(b)].at(); });
    first = old[size_t(order[0])].at();
    last = first;
    for (int e : order) {
        const ExpertFile& f = old[size_t(e)];
        if (f.at() != up(last) || !f.bytes) fail("this model cannot get lighter");
        last = f.at() + f.bytes;
    }
    if (first < h.far || first % UNIT || last > h.bytes || h.first.tree >= last) fail("this model cannot get lighter");
    // What has been made before.
    fresh = old;
    step.assign(old.size(), 0);
    if (note.done) {
        std::vector<ExpertFile> f(size_t(note.done));
        std::vector<uint8_t> s(size_t(note.done));
        whole_read(file, f.data(), int64_t(f.size() * sizeof f[0]), table);
        whole_read(file, s.data(), int64_t(s.size()), stairs);
        for (size_t i = 0; i < f.size(); i++) fresh[size_t(order[i])] = f[i], step[size_t(order[i])] = s[i];
    }
    int64_t n0 = note.front + note.tail;
    for (int64_t i = 0; i < note.done; i++) n0 += old[size_t(order[size_t(i)])].bytes;
    std::lock_guard<std::mutex> g(lock);
    used = n0;
}

// What lies before the experts stays the same.
void Slim::front() {
    if (note.front == first) return;
    const int64_t from = note.front;
    each((first - from + PIECE - 1) / PIECE,
         [&](int64_t i) {
             Made m;
             m.data.resize(size_t(std::min(PIECE, first - from - i * PIECE)));
             get(from + i * PIECE, int64_t(m.data.size()), m.data.data());
             return m;
         },
         [&](int64_t, Made& m) {
             put(file, m.data.data(), int64_t(m.data.size()), note.front);
             note.front += int64_t(m.data.size());
             done(int64_t(m.data.size()));
             if ((written += int64_t(m.data.size())) >= SETTLE && note.front < first) settle();
         });
    // The checksum tells whether all of it has arrived as it should. Until then its last byte does not count.
    note.front = first - 1;
    Seal seal(true);
    std::vector<uint8_t> b(4 << 20), top(note.top, note.top + HEAD);
    std::memset(top.data() + offsetof(Header, digest), 0, sizeof h.digest);
    seal.add(top.data(), top.size());
    for (int64_t at = HEAD, n; at < h.far; at += n) {
        whole_read(file, b.data(), n = std::min(int64_t(b.size()), h.far - at), at);
        seal.add(b.data(), size_t(n));
    }
    uint8_t digest[32];
    seal.end(digest);
    if (std::memcmp(digest, h.digest, 32)) {
        note.front = 0;
        fail("the model has arrived damaged: its checksum is wrong");
    }
    note.front = first;
    settle();
}

// How much every expert is needed for the wish, compared with its usual share.
std::vector<float> Slim::worth() const {
    // Uses that are always added, and the part of all other texts: what a model can do must not depend on a few chosen subjects.
    constexpr float ADD = .3f, REST = .4f;
    float tokens = 0, all = 0;
    std::vector<std::pair<std::vector<float>, float>> some; // shares, weight
    for (int k = 0; k < Kinds::MOST; k++) {
        if (!(wish.kind[k] > 0)) continue;
        float n = 0;
        auto s = Kinds::share(pull.bytes, old.size(), k, n);
        if (s.empty()) continue;
        tokens += n;
        some.emplace_back(std::move(s), wish.kind[k]);
    }
    // What this computer has done with the model counts like one more kind.
    const Habits habits(path, pull.bytes, old.size());
    if (!some.empty() && habits.known() > 0) {
        std::vector<float> s(old.size());
        for (size_t i = 0; i < s.size(); i++) s[i] = habits.own(int(i));
        tokens += habits.known();
        some.emplace_back(std::move(s), std::min(1.f, habits.known() / 3000));
    }
    for (const auto& x : some) all += x.second;
    std::vector<float> r(old.size(), 1);
    if (!(all > 0)) return r;
    for (size_t i = 0; i < r.size(); i++) {
        float s = 0;
        for (const auto& x : some) s += x.first[i] * x.second / all;
        r[i] = (1 - REST) * (tokens * s + ADD) / (tokens * old[i].usual() + ADD) + REST;
    }
    return r;
}

// The steps for all experts from number `from` in the order of the file on, if the first of them will be at `start`: those that
// do the least harm for the size of the wish.
std::vector<uint8_t> Slim::plan(int64_t from, int64_t start) const {
    const size_t n = order.size() - size_t(from);
    const double weights = 3. * double(h.dim) * double(h.hidden), mean = double(last - first) / double(order.size());
    const int64_t behind = h.bytes - last;
    const float pack = h.kind == 3 && !h.storage ? .9f : 1;
    const auto size = [&](int e, int s) {
        const float b = float(old[size_t(e)].bytes);
        return b * pack * (s ? effect(effects(h.kind), float(b * 8 / weights), s, true) : 1);
    };
    const auto own = [&](int e) { return h.kind >= 3 && e % (h.experts + 1) == h.experts; }; // every token uses it
    // How far the sizes were from what the table says.
    double real[2] = {32 * mean, 32 * mean}, expected[2] = {32 * mean, 32 * mean};
    for (int64_t i = 0; i < from; i++) {
        const int e = order[size_t(i)], s = step[size_t(e)];
        real[s > 0] += double(fresh[size_t(e)].bytes);
        expected[s > 0] += size(e, s);
    }
    const double most = double(wish.bytes - behind - start);
    std::vector<float> bytes(n * STEPS), loss(n * STEPS);
    for (size_t i = 0; i < n; i++) {
        const int e = order[size_t(from) + i];
        const float bits = float(double(old[size_t(e)].bytes) * 8 / weights);
        for (int s = 0; s < STEPS; s++) {
            bytes[i * STEPS + size_t(s)] = std::max(float(UNIT), float(size(e, s) * real[s > 0] / expected[s > 0]) + float(UNIT) / 2);
            loss[i * STEPS + size_t(s)] = s ? value[size_t(e)] * effect(effects(h.kind), bits, s, false) : 0;
        }
    }
    std::vector<uint8_t> r(n);
    const auto choose = [&](double price) { // of a byte. Returns the size
        double sum = 0;
        for (size_t i = 0; i < n; i++) {
            const float *b = &bytes[i * STEPS], *l = &loss[i * STEPS];
            int best = 0;
            for (int s = 1; s < STEPS && !own(order[size_t(from) + i]); s++)
                if (l[s] + price * b[s] < l[best] + price * b[best]) best = s;
            r[i] = uint8_t(best);
            sum += b[best];
        }
        return sum;
    };
    if (choose(0) <= most) return r;
    double low = 1e-9 / mean, high = 1e6 / mean;
    if (choose(high) > most) {
        if (!from) fail("a copy of this model cannot be that small");
        return r; // the last experts have got larger than expected: so does the file
    }
    for (int i = 0; i < 60; i++) {
        const double middle = std::sqrt(low * high);
        (choose(middle) > most ? low : high) = middle;
    }
    choose(high);
    return r;
}

// The lighter form of the experts from one place in the order to another, which lie side by side.
Slim::Made Slim::make(int64_t from, int64_t to, const std::vector<uint8_t>& steps) {
    const Tight::Form form{int(h.dim), int(h.hidden), h.kind == 3};
    const auto entry = [&](int64_t i) -> const ExpertFile& { return old[size_t(order[size_t(i)])]; };
    const int64_t start = entry(from).at();
    std::vector<uint8_t> all(size_t(entry(to - 1).at() + entry(to - 1).bytes - start) + SPARE);
    const auto good = [&](int64_t i) { return checksum(all.data() + (entry(i).at() - start), entry(i).bytes) == entry(i).check; };
    if (cache)
        for (int64_t i = from; i < to; i++) get(entry(i).at(), entry(i).bytes, all.data() + (entry(i).at() - start));
    else
        get(start, int64_t(all.size()) - SPARE, all.data());
    Made m;
    for (int64_t i = from; i < to; i++) {
        const int e = order[size_t(i)];
        const ExpertFile& f = entry(i);
        uint8_t* const p = all.data() + (f.at() - start);
        if (!good(i) && original < 0) { // once more
            if (cache) cache->forget(e);
            get(f.at(), f.bytes, p, true);
        }
        if (!good(i)) fail("an expert of the model is damaged");
        if (quit) throw Quit{};
        std::vector<uint8_t> b(p, p + f.bytes);
        b.reserve(b.size() + SPARE);
        int64_t more = 0;
        const std::unique_ptr<Tight> t(new Tight);
        if (h.storage) {
            if (!t->open(form, b.data(), b.size())) fail("an expert of the model is damaged");
            std::vector<uint8_t> x(t->plain());
            t->head(x.data());
            for (int k = 0; k < t->parts(); k++)
                if (!t->unpack(k, x.data(), true)) fail("an expert of the model is damaged");
            b = std::move(x);
        }
        if (const int s = steps[size_t(i - from)]; s) {
            b = lighten(form, b.data(), b.size(), STEP[s]);
            if (b.empty()) fail("an expert of the model is damaged");
        }
        if (h.storage || h.kind == 3) { // the disk is what this kind of models waits for
            const std::vector<uint8_t> x = Tight::pack(form, b.data(), b.size());
            if (x.empty() || !t->open(form, x.data(), x.size())) fail("an expert of the model is damaged");
            const int64_t half = int64_t(t->end(t->parts() / 2 - 1)) - SPARE, bytes = int64_t(x.size());
            more = std::min<int64_t>(255, (256 * half + bytes - 1) / bytes) << 56 | up(int64_t(b.size())) / UNIT << ExpertFile::FAR;
            b = x;
        }
        const size_t at = m.data.size();
        m.data.resize(at + size_t(up(int64_t(b.size()))));
        std::memcpy(m.data.data() + at, b.data(), b.size());
        m.entry.push_back({int64_t(at) | more | f.often(), uint32_t(b.size()), checksum(b.data(), b.size())});
    }
    return m;
}

void Slim::experts() {
    const int64_t n = int64_t(order.size());
    value = worth();
    for (int64_t e = note.done / EPOCH * EPOCH; e < n; e += EPOCH) {
        // The same steps also after an interruption.
        const auto end = [&](int64_t i) { return up(fresh[size_t(order[size_t(i)])].at() + fresh[size_t(order[size_t(i)])].bytes); };
        const int64_t start = e ? end(e - 1) : first, stop = std::min(n, e + EPOCH), from = std::max(e, note.done);
        if (from == stop) break; // only what comes behind the experts was missing
        const std::vector<uint8_t> steps = plan(e, start);
        if (from == e) note.at = start;
        std::vector<int64_t> part{from}; // experts that come together
        for (int64_t i = from + 1, bytes = 0; i < stop; i++)
            if ((bytes += old[size_t(order[size_t(i - 1)])].bytes) >= PIECE / 2) part.push_back(i), bytes = 0;
        part.push_back(stop);
        each(int64_t(part.size()) - 1,
             [&](int64_t i) {
                 return make(part[size_t(i)], part[size_t(i) + 1],
                             {steps.begin() + (part[size_t(i)] - e), steps.begin() + (part[size_t(i) + 1] - e)});
             },
             [&](int64_t, Made& m) {
                 put(file, m.data.data(), int64_t(m.data.size()), note.at);
                 int64_t bytes = 0;
                 for (const ExpertFile& f : m.entry) {
                     const size_t x = size_t(order[size_t(note.done)]);
                     fresh[x] = f;
                     fresh[x].place += note.at;
                     step[x] = steps[size_t(note.done - e)];
                     bytes += old[x].bytes;
                     note.done++;
                     if (cache) cache->forget(int(x));
                 }
                 note.at += int64_t(m.data.size());
                 done(bytes);
                 if ((written += int64_t(m.data.size())) >= SETTLE) settle();
             });
    }
    float sum = 0, usual = 0;
    const double weights = 3. * double(h.dim) * double(h.hidden);
    for (size_t i = 0; i < old.size(); i++) {
        usual += value[i];
        if (step[i]) sum += value[i] * effect(effects(h.kind), float(double(old[i].bytes) * 8 / weights), step[i], false);
    }
    harm = sum / (OWN * usual);
}

// The table of n-grams lies behind the experts.
void Slim::tail() {
    HybridFile y{};
    if (h.kind == 4) std::memcpy(&y, note.top + sizeof h, sizeof y);
    if (h.kind != 4 || y.gram < last) return;
    const int64_t from = y.gram + note.tail, n = h.bytes - from, to = note.at + note.tail;
    // Every page has a checksum, but the zeros after the last one have none.
    constexpr int64_t SHEET = 4096;
    const auto wrong = [&](const uint8_t* p) {
        uint32_t check;
        std::memcpy(&check, p + SHEET - 4, 4);
        return checksum(p, size_t(SHEET - 4)) != check && std::any_of(p, p + SHEET, [](uint8_t b) { return b; });
    };
    each((n + PIECE - 1) / PIECE,
         [&](int64_t i) {
             Made m;
             const int64_t at = from + i * PIECE, bytes = std::min(PIECE, n - i * PIECE);
             m.data.resize(size_t(bytes));
             get(at, bytes, m.data.data());
             for (int64_t k = 0; k + SHEET <= bytes; k += SHEET) {
                 uint8_t* const p = m.data.data() + k;
                 if (wrong(p) && original < 0) get(at + k, SHEET, p, true);
                 if (wrong(p)) fail("a part of the model is damaged");
             }
             return m;
         },
         [&](int64_t i, Made& m) {
             put(file, m.data.data(), int64_t(m.data.size()), to + i * PIECE);
             note.tail += int64_t(m.data.size());
             done(int64_t(m.data.size()));
             if ((written += int64_t(m.data.size())) >= SETTLE) settle();
         });
}

// So far is safe now, also if the power fails.
void Slim::settle() {
    settle_file(file);
    if (note.done > settled) {
        std::vector<ExpertFile> f;
        std::vector<uint8_t> s;
        for (int64_t i = settled; i < note.done; i++) {
            f.push_back(fresh[size_t(order[size_t(i)])]);
            s.push_back(step[size_t(order[size_t(i)])]);
        }
        put(file, f.data(), int64_t(f.size() * sizeof f[0]), table + settled * int64_t(sizeof(ExpertFile)));
        put(file, s.data(), int64_t(s.size()), stairs + settled);
        settle_file(file);
    }
    note.turn++;
    note.check = checksum(reinterpret_cast<const uint8_t*>(&note), offsetof(Note, check));
    put(file, &note, sizeof note, length(note.bytes) - (note.turn % 2 + 1) * UNIT);
    settle_file(file);
    settled = note.done;
    written = 0;
}

void Slim::finish() {
    settle(); // from here on it can be done again
    const ExpertFile& e = fresh[size_t(order.back())];
    const int64_t end = e.at() + e.bytes;
    std::vector<uint8_t> top(note.top, note.top + HEAD);
    Header n = h;
    n.bytes = note.tail ? note.at + note.tail : up(end + 1024);
    if (h.kind == 3) n.storage = 1;
    std::memset(n.digest, 0, sizeof n.digest);
    if (note.tail) std::memcpy(top.data() + sizeof h + offsetof(HybridFile, gram), &note.at, 8);
    CopyFile mark{{'Z', 'D', 'L', 'I', 'G', 'H', 'T', '1'}, h.bytes, {}, wish.bytes, {}, harm, 0};
    std::memcpy(mark.digest, h.digest, 32);
    std::copy_n(wish.kind, Kinds::MOST, mark.kind);
    std::memcpy(top.data() + COPY, &mark, sizeof mark);
    std::memcpy(top.data(), &n, sizeof n);
    put(file, fresh.data(), int64_t(fresh.size() * sizeof fresh[0]), h.expert);
    Seal seal(true);
    seal.add(top.data(), top.size());
    std::vector<uint8_t> b(4 << 20);
    for (int64_t at = HEAD, k; at < h.far; at += k) {
        if (quit) throw Quit{};
        whole_read(file, b.data(), k = std::min(int64_t(b.size()), h.far - at), at);
        seal.add(b.data(), size_t(k));
    }
    seal.end(n.digest);
    std::memcpy(top.data(), &n, sizeof n);
    put(file, top.data(), HEAD, 0);
    settle_file(file);
    if (ftruncate(file, n.bytes)) fail("cannot write to the disk");
    settle_file(file);
    if (cache) {
        Source::discard(path);
        cache.reset();
        unlink((path + ".part").c_str());
    }
    if (rename(place(path).c_str(), path.c_str())) fail("cannot write to the disk");
    std::lock_guard<std::mutex> g(lock);
    whole = true;
}
} // namespace zd
