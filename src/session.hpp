// Conversations: a session with its cache, and the caches that do not stay in memory.
#pragma once
#include "cipher.hpp"
#include "experts.hpp"
#include "history.hpp"
#include <cstdlib>
#include <limits>

// The cache is a sequence of records for 32 positions of one layer. In compact files they have a fixed size, and
// records of the same positions are neighbours. In exact files the size depends on the content (struct Exact), so every
// layer has its own region.
struct zd_session {
    zd_model* m;
    int limit, cap, n = 0;
    int cache = -1; // its number on the GPU, which then has the cache
    zd::Map kv;     // the cache. With a file: only the records that are being filled
    std::atomic<bool> busy{false};
    std::vector<uint32_t> start; // exact files: [layers][panels+1], places in the region in units of 16 bytes
    // Finished records in a temporary file, a region for every layer.
    int file = -1, stored = 0;   // stored: positions in ram, kv and file
    std::vector<uint64_t> stamp; // the numbers with which the records are encrypted
    // Models with experts: the first `held` records of such a session stay in memory, in room that the experts have
    // given up for them. A pass reads all of a conversation, but only a few experts.
    zd::Map ram;
    int held = 0;
    size_t lent = 0; // bytes
    std::unique_ptr<zd::History> past; // files of kinds 3 and 4: the cache is there
    std::vector<int64_t> soon;         // a hint for zd_append: tokens that will follow after it
    // During a pass: the records of even and odd layers. The first `sealed` are still encrypted.
    uint8_t* view[2] = {};
    int sealed = 0;
    // During a pass with branches: the records from `split` on are at `side`, and what they are turned by.
    static constexpr int NONE = std::numeric_limits<int>::max();
    int split = NONE;
    uint8_t* side = nullptr;
    const float* turn = nullptr;
    // After it, until one way is kept: the row before every row, -1 for none. For every layer the scales of the rows,
    // then their keys and values.
    std::vector<int32_t> parent;
    zd::Map tried;

    void forget() {
        parent.clear();
        tried = zd::Map();
    }

    zd_session(zd_model* model, int c);
    ~zd_session();

    zd_session(const zd_session&) = delete;
    zd_session& operator=(const zd_session&) = delete;

    uint32_t& at(int l, int panel) { return start[size_t(l) * size_t(cap / zd::R + 1) + size_t(panel)]; }

    // Place of a record in the region.
    size_t spot(int l, int panel) const {
        return m->compact ? size_t(panel) * m->width(l)
                          : size_t(start[size_t(l) * size_t(cap / zd::R + 1) + size_t(panel)]) * 16;
    }

    int64_t region(int l) const {
        return int64_t(l) * ((int64_t(cap / zd::R) * int64_t(m->most) + zd::PAGE - 1) / zd::PAGE * zd::PAGE);
    }

    uint8_t* record(int l, int panel) const {
        return panel >= split ? side + (spot(l, panel) - spot(l, split)) : own(l, panel);
    }

    uint8_t* own(int l, int panel) const {
        return panel < held ? among(ram, l, panel)
               : file >= 0  ? view[l & 1] + spot(l, panel)
               : m->compact ? among(kv, l, panel)
                            : kv.p + region(l) + spot(l, panel);
    }

    // Compact files: a record in memory that has all of them.
    uint8_t* among(const zd::Map& all, int l, int panel) const {
        return all.p + size_t(panel) * m->segment + m->place[size_t(l)];
    }

    size_t size(int l, const uint8_t* record) const {
        return m->compact ? m->width(l)
                          : size_t(reinterpret_cast<const uint32_t*>(record + zd::R * 4)[2 * m->h.kv]) * 16;
    }

    // With a file: the size of kv, and a record in it.
    size_t open_size() const { return m->compact ? m->segment : size_t(m->h.layers) * step(); }

    uint8_t* open_record(int l, const zd::Map& all) const {
        return all.p + (m->compact ? m->place[size_t(l)] : size_t(l) * step());
    }

    size_t bytes() const; // of all records
    // A part of a record during a pass. Uses room if it is encrypted.
    const uint8_t* read(int l, int panel, size_t from, size_t bytes, uint8_t* room) const;
    void fetch(int l, int panel, size_t from, size_t bytes, uint8_t* to) const; // the same between passes
    void rewind(int n);                                                         // forget the positions from n on
    // Asks for room for the first records and returns how many of them have it. hold: they move there. Only while no
    // other pass runs.
    int claim(int panels);
    void hold(int positions);
    size_t filed() const; // bytes of the records that are not in memory
private:
    size_t pages(int panels) const {
        return (size_t(panels) * m->segment + size_t(zd::PAGE) - 1) / size_t(zd::PAGE) * size_t(zd::PAGE);
    }

    size_t step() const { return (m->most + size_t(zd::PAGE) - 1) / size_t(zd::PAGE) * size_t(zd::PAGE); }
};

namespace zd {
constexpr const char* NO_FILE = "cannot use the temporary file of the conversation";

// The records of a session are in an unnamed temporary file, layer after layer, encrypted with a key that exists only
// in memory. During a pass one thread reads the next layer and writes the new records of the last one.
class Spill {
public:
    explicit Spill(zd_model& model) : m(model), helper([this] { work(); }) {}

    ~Spill() {
        {
            std::lock_guard<std::mutex> g(lock);
            stop = true;
        }
        wake.notify_all();
        helper.join();
    }

    Spill(const Spill&) = delete;
    Spill& operator=(const Spill&) = delete;

    // This pass appends positions to the session. read: it needs the older ones.
    void begin(zd_session* s, int first, int count, bool read = true) {
        const int full = (first + count) / R;
        need(first == s->stored, "unexpected position");
        if (s->stamp.size() < size_t(full)) s->stamp.resize(size_t(full));
        for (int p = std::max(first / R, s->held); p < full; p++) s->stamp[size_t(p)] = fresh();
        s->sealed = first / R;
        const bool other = first / R != full && (first + count) % R && full >= s->held;
        guests.push_back({s, first, first + count, 0, other ? Map(s->open_size()) : Map(), read});
    }

    // A number that has encrypted nothing yet.
    uint64_t fresh() { return ++number; }

    // The pass starts.
    void run() {
        size_t size = 0, used = 0;
        for (auto& g : guests) {
            g.at = size;
            size += size_t(g.s->region(1));
            used += size_t(std::max(0, (g.after + R - 1) / R - g.s->held)) * m.usual;
        }
        // Give back what one long conversation needed.
        size_t most = peak.load(std::memory_order_relaxed);
        if (window.n < 2 * size || used * 4 < most) {
            window = Map(2 * size);
            most = 0;
        }
        most = std::max(most, used);
        peak.store(most, std::memory_order_relaxed);
        // Until now the experts could use this memory.
        if (m.store) {
            const size_t room = 2 * (most / size_t(PAGE) + 2 * guests.size()) * size_t(PAGE);
            if (room < lent) m.store->give(lent - room, Store::VIEWS);
            if (room <= lent || m.store->lend(room - lent, Store::VIEWS)) lent = room;
        }
        half = size;
        {
            std::lock_guard<std::mutex> g(lock);
            loaded = freed = 0;
            failed = skip = false;
            busy = true;
        }
        wake.notify_all();
    }

    // Are the views those of layer l?
    bool ready(int l) const { return loaded.load(std::memory_order_acquire) > l; }

    bool broken() const { return failed.load(std::memory_order_relaxed); }

    void acquire(int l) {
        std::unique_lock<std::mutex> g(lock);
        done.wait(g, [&] { return ready(l) || failed; });
        need(ready(l), NO_FILE);
    }

    // No thread uses the records of layer l any more.
    void release(int l) {
        {
            std::lock_guard<std::mutex> g(lock);
            freed = l + 1;
        }
        wake.notify_all();
    }

    // Waits for the file. Without success the sessions stay as they were.
    void end(bool good) {
        {
            std::unique_lock<std::mutex> g(lock);
            if (!good) {
                skip = true;
                freed = int(m.h.layers);
                wake.notify_all();
            }
            done.wait(g, [&] { return !busy; });
            good &= !failed;
        }

        if (good)
            for (auto& g : guests) {
                if (g.tail.p) std::swap(g.s->kv, g.tail);
                g.s->stored = g.after;
            }
        guests.clear();
        need(!failed, NO_FILE);
    }

    // Memory of the window, about.
    size_t bytes() const { return 2 * peak.load(std::memory_order_relaxed); }

    Cipher cipher;

private:
    struct Guest {
        zd_session* s;
        int before, after; // positions
        size_t at;         // in the window
        Map tail; // the unfinished records after this pass, if they are others. So nothing is lost before the end
        bool read;
    };

    // The window has the records from the first one that is not in memory, starting with its page.
    void load(int l) {
        for (auto& g : guests) {
            zd_session& s = *g.s;
            const int open = g.before / R;
            const size_t begin = s.spot(l, s.held) / size_t(PAGE) * size_t(PAGE);
            uint8_t* p = window.p + size_t(l & 1) * half + g.at;
            s.view[l & 1] = p - begin;
            if (open < s.held) continue;
            const size_t sealed = s.spot(l, open);
            if (open > s.held && g.read)
                transfer(s.file, false, p, (sealed - begin + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE),
                         s.region(l) + int64_t(begin), NO_FILE);
            if (g.before % R) {
                const uint8_t* o = s.open_record(l, s.kv);
                std::memcpy(p + (sealed - begin), o, s.size(l, o));
            }
        }
    }

    void store(int l) {
        for (auto& g : guests) {
            zd_session& s = *g.s;
            uint8_t* p = s.view[l & 1];
            const int first = std::max(g.before / R, s.held), full = g.after / R;
            if (full < first) continue; // all of its new records are in memory
            const size_t from = s.spot(l, first), to = s.spot(l, full);
            if (g.after % R) std::memcpy(s.open_record(l, g.tail.p ? g.tail : s.kv), p + to, s.size(l, p + to));
            for (int i = first; i < full; i++)
                cipher.apply(s.stamp[size_t(i)], uint64_t(l) << 32, p + s.spot(l, i), p + s.spot(l, i),
                             s.spot(l, i + 1) - s.spot(l, i));
            if (full > first) transfer(s.file, true, p + from, to - from, s.region(l) + int64_t(from), NO_FILE);
        }
    }

    void work() {
        const int L = int(m.h.layers);
        std::unique_lock<std::mutex> g(lock);
        for (;;) {
            wake.wait(g, [&] { return stop || busy; });
            if (stop) return;
            Power::follow();
            for (int l = 0; l < L + 2; l++) {
                if (l > 1) {
                    wake.wait(g, [&] { return freed > l - 2; });
                    if (!skip && !failed) {
                        g.unlock();
                        bool ok = true;
                        try {
                            store(l - 2);
                        } catch (...) {
                            ok = false;
                        }
                        g.lock();
                        if (!ok) failed = true;
                    }
                }
                if (l < L) {
                    if (!skip && !failed) {
                        g.unlock();
                        bool ok = true;
                        try {
                            load(l);
                        } catch (...) {
                            ok = false;
                        }
                        g.lock();
                        if (!ok) failed = true;
                    }
                    if (!failed) loaded.store(l + 1, std::memory_order_release);
                    done.notify_all();
                }
                if (failed) freed = L;
            }
            busy = false;
            done.notify_all();
        }
    }

    zd_model& m;
    std::vector<Guest> guests;
    Map window;
    size_t half = 0, lent = 0; // lent: bytes that the experts have given up for the window
    std::atomic<size_t> peak{0};
    uint64_t number = 0;
    std::mutex lock;
    std::condition_variable wake, done;
    std::atomic<int> loaded{0};
    std::atomic<bool> failed{false};
    int freed = 0;
    bool stop = false, busy = false, skip = false;
    std::thread helper;
};
} // namespace zd
