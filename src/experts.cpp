// See experts.hpp.
#include "experts.hpp"
#include "system.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace zd {
static std::atomic<int64_t> feigned{0}, passed{0}; // see zd_press

uint32_t checksum(const uint8_t* p, size_t n) { return crc32c(p, n); }

// What a reader needs for packed experts.
struct Store::Desk {
    Tight pack;
    Map copy;          // if the file is not mapped
    bool left = false; // it has stopped before the end, see vain()
};

Store::Store(int fd, const uint8_t* mapped, const ExpertFile* f, int count, int perLayer, size_t size, size_t least,
             size_t views, size_t rows, std::function<bool(int, const uint8_t*, size_t)> test, std::shared_ptr<Source> origin,
             const Tight::Form* packed, std::unique_ptr<Habits> own)
    : source(std::move(origin)), file(fd), base(packed ? nullptr : mapped), view(packed ? mapped : nullptr), files(f),
      form(packed ? new Tight::Form(*packed) : nullptr), layer(perLayer), entry(size_t(count)), check(std::move(test)),
      use(size_t(count)), habits(std::move(own)) {
    if (!size) return;
    size_t sum = 0;
    for (int i = 0; i < count; i++) {
        const size_t n = pages(size_t(files[i].room()));
        entry[size_t(i)].size = uint32_t(n);
        width = std::max(width, n);
        sum += n;
        if (form) widest = std::max(widest, extent(i));
    }
    // Every reader has one packed expert.
    need(size / READERS > widest, "the memory limit is too small for the experts");
    all = (size - READERS * widest) / size_t(PAGE);
    part[VIEWS] = views / size_t(PAGE);
    part[ROWS] = rows / size_t(PAGE);
    floor = (least - READERS * widest + size_t(PAGE) - 1) / size_t(PAGE);
    most = int(all / width) - READERS;
    need(most >= 1, "the memory limit is too small for the experts");
    // Twice as many frames as experts of the usual size fit.
    frame.resize(std::min(size_t(count), 2 * all * size_t(count) / sum + 1));
    buffer = Map(base ? 1 : frame.size() * width * size_t(PAGE));
    for (size_t i = frame.size(); i--;) {
        if (!base) Map::renew(place(int(i)), width * size_t(PAGE));
        idle.push_back(int(i));
    }
    rate.resize(entry.size());
    std::vector<float> worth(entry.size());
    for (int i = 0; i < count; i++) {
        float& r = rate[size_t(i)];
        r = files[i].usual();
        if (habits) r = habits->share(i, r);
        worth[size_t(i)] = r / float(entry[size_t(i)].size);
        use.add(i, FIRST * r);
    }
    usual.resize(size_t(count));
    std::iota(usual.begin(), usual.end(), 0);
    std::stable_sort(usual.begin(), usual.end(), [&](int a, int b) { return worth[size_t(a)] > worth[size_t(b)]; });
    for (int i = 0; i < READERS; i++) {
        desk.emplace_back(new Desk);
        if (form && !view) desk.back()->copy = Map(widest);
    }
    for (auto& d : desk) reader.emplace_back([this, &d] { read(*d); });
}

Store::~Store() {
    if (habits) habits->save();
    {
        std::lock_guard<std::mutex> g(lock);
        stop = true;
    }
    work.notify_all();
    news.notify_all();
    for (auto& t : reader) t.join();
    if (mover.joinable()) mover.join();
    if (file >= 0) close(file);
}

void Store::plan(const int* expert, const int* rows, int count, const uint8_t* rough) {
    if (habits)
        for (int i = 0; i < count; i++) habits->add(expert[i], rows ? float(rows[i]) : 1.f);
    if (!buffer.n) {
        std::lock_guard<std::mutex> g(lock);
        for (int i = 0; i < count; i++) {
            Entry& e = entry[size_t(expert[i])];
            e.count++;
            if (const ExpertFile& f = files[expert[i]]; !e.good)
                madvise(const_cast<uint8_t*>(base) + f.at(), f.bytes, MADV_WILLNEED);
        }
        return;
    }
    if (!count) return;
    std::vector<int> absent;
    {
        std::lock_guard<std::mutex> g(lock);
        // What was foreseen for this layer is needed now or not at all.
        const int l = expert[0] / layer;
        std::erase_if(hopes, [&](int e) { return e / layer <= l && !(entry[size_t(e)].hope = false); });
        std::erase_if(later, [&](int e) { return e / layer <= l; });
        if (crowd && rows) {
            front = seer = l;
            soon.clear();
            next_worst.clear();
            for (int i = l * layer; i < (l + 1) * layer; i++) rate[size_t(i)] *= .25f;
            for (int i = 0; i < count; i++) rate[size_t(expert[i])] += .75f * float(rows[i]) / float(crowd);
        }
        for (int i = 0; i < count; i++) {
            Entry& e = entry[size_t(expert[i])];
            ask(expert[i]);
            use.add(expert[i], rows ? float(rows[i]) : 1.f);
            if (aide) steady.add(expert[i], rows ? float(rows[i]) : 1.f);
            e.wishes++;
            e.count++;
            e.turn = turns++;
            const bool full = !rough || !rough[i];
            e.full = full || (e.full && e.state == COMING);
            if (e.state == IN && e.rough && full)
                here--; // it keeps its frame, only the last bits are missing
            else if (e.state != OUT)
                continue;
            e.state = QUEUED;
            first.push_back(expert[i]);
            if (source) absent.push_back(expert[i]);
        }
    }
    if (source) source->plan(expert, rows, count, absent);
    work.notify_all();
}

void Store::foresee(const int* expert, int count, const uint8_t* rough) {
    if (!buffer.n) return;
    std::vector<int> absent;
    {
        std::lock_guard<std::mutex> g(lock);
        for (int e : hopes) entry[size_t(e)].hope = false;
        hopes.assign(expert, expert + count);
        later.clear();
        for (int i = 0; i < count; i++) {
            const int e = expert[i];
            Entry& x = entry[size_t(e)];
            x.hope = true;
            ask(e);
            if (rough && rough[i] & 2) continue;
            const bool full = !rough || !rough[i];
            if (x.state != OUT && !(x.state == IN && x.rough && full)) continue;
            x.full = full;
            if (source && !source->has(e))
                absent.push_back(e); // a reader would have to wait for the network
            else
                later.push_back(e);
        }
        if (later.empty() && absent.empty()) return;
    }
    if (source) source->hope(std::move(absent));
    work.notify_all();
}

void Store::want(int id) {
    std::lock_guard<std::mutex> g(lock);
    use.add(id, 1.f);
    if (entry[size_t(id)].state != OUT || (source && !source->has(id))) return;
    if (wanted.size() == 256) wanted.erase(wanted.begin(), wanted.begin() + 128);
    wanted.push_back(id);
    work.notify_one();
}

void Store::spare(float rows) {
    std::lock_guard<std::mutex> g(lock);
    if (crowd) bar += .25f * (rows / float(crowd) - bar);
}

const uint8_t* Store::take(int id, bool more) {
    Entry& e = entry[size_t(id)];
    if (!more) uses.fetch_add(1, std::memory_order_relaxed);
    if (!buffer.n) {
        const uint8_t* p = base + files[id].at();
        if (!e.good) { // more than one thread may find this out
            need(check(id, p, files[id].bytes), "the weight file is damaged: an expert is wrong");
            std::lock_guard<std::mutex> g(lock);
            e.good = true;
        }
        return p;
    }
    std::unique_lock<std::mutex> g(lock);
    e.pins++;
    if (e.state != IN) {
        waits.fetch_add(1, std::memory_order_relaxed);
        if (e.state != COMING) { // now it is the most urgent one
            if (e.state == QUEUED)
                std::erase(first, id);
            else
                e.full = true;
            e.state = QUEUED;
            first.push_front(id);
            work.notify_all();
        }
        done.wait(g, [&] { return failed || e.state == IN; });
        if (failed) {
            e.pins--;
            fail("cannot read the experts from the weight file");
        }
    }
    return where(id);
}

void Store::drop(int id, bool more) {
    if (!buffer.n) return;
    bool some;
    {
        std::lock_guard<std::mutex> g(lock);
        Entry& e = entry[size_t(id)];
        if (e.wishes && !more) e.wishes--;
        some = !--e.pins && (crowd || !(first.empty() && later.empty() && wanted.empty()));
    }
    if (some) work.notify_one();
}

void Store::clear(int tokens, bool more) {
    if (habits) habits->pass(tokens);
    if (!buffer.n) return;
    if (source) source->clear(tokens);
    std::lock_guard<std::mutex> g(lock);
    if (!lame.empty()) fail(lame.c_str());
    passes++;
    if (!trouble.empty()) {
        failed = false;
        trouble.clear();
    }
    for (int id : first) {
        Entry& e = entry[size_t(id)];
        e.state = e.frame < 0 ? OUT : IN; // it has waited for its last bits
        here += e.frame >= 0;
        if (base) gone.push_back(id); // perhaps it had to leave a moment ago, see leave()
    }
    first.clear();
    later.clear();
    hopes.clear();
    for (auto& e : entry) e.wishes = e.hope = e.full = 0;
    next_worst.clear();
    crowd = tokens < CROWD ? 0 : tokens;
    again = more;
    front = seer = -1;
    soon.clear();
    weigh();
    use.fade(tokens);
    steady.fade(tokens);
    breathe();
    busy = true;
    if (crowd) work.notify_all();
}

void Store::rest() {
    if (const float* none; aide) aide->finish(&none); // it may still work for a pass that has failed
    std::lock_guard<std::mutex> g(lock);
    busy = false;
    ended = now();
    if (!aide) return;
    moves = std::min(moves + 4 + crowd / 16, 32);
    news.notify_one();
}

void Store::release(int id) {
    uses.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> g(lock);
    if (Entry& e = entry[size_t(id)]; e.wishes) e.wishes--;
}

void Store::share(Aide& a) {
    need(buffer.n, "a GPU for experts needs a memory limit");
    std::lock_guard<std::mutex> g(lock);
    aide = &a;
    steady = Uses(entry.size(), 128);
    normal = rate;
    mover = std::thread([this] { lift(); });
}

// How much it helps to have it on the GPU: its uses by the texts so far, which begin like any other one.
float Store::value(int id) const { return steady.now(id) + 16 * normal[size_t(id)]; }

// Moves the expert that is used most from the buffer to the GPU. If there is no more room, the one that is used least there
// goes, but it should be much worse, as it has to be read again when a token needs it. Together they need as few reads as one
// buffer of both sizes.
void Store::lift() {
    std::unique_lock<std::mutex> g(lock);
    while (!stop) {
        int up = -1, down = -1;
        for (const Frame& f : frame) {
            if (f.expert < 0) continue;
            const Entry& e = entry[size_t(f.expert)];
            if (e.state == IN && !e.pins && !e.wishes && !e.rough && (up < 0 || value(f.expert) > value(up))) up = f.expert;
        }
        if (up >= 0) cramped = !aide->fits(up);
        if (up >= 0 && cramped && moves > 0) {
            for (int i = 0; i < int(entry.size()); i++) {
                const Entry& e = entry[size_t(i)];
                if (e.state == FAR && !e.wishes && !e.hope && (down < 0 || value(i) < value(down))) down = i;
            }
            if (down >= 0 && value(up) < 2 * value(down) + .1f) down = -1;
        }
        if (up < 0 || (cramped && down < 0)) {
            news.wait(g);
            continue;
        }
        if (down >= 0) {
            moves--;
            entry[size_t(down)].state = OUT;
            here--;
        }
        Entry& e = entry[size_t(up)];
        e.pins++;
        g.unlock();
        if (down >= 0) aide->drop(down);
        const bool room = aide->fits(up); // else another one has to go, too
        const char* const error = room ? aide->bring(up, where(up)) : nullptr;
        g.lock();
        // A pass that has asked for it wants it here.
        while (room && !error && !stop && (e.pins > 1 || e.wishes)) news.wait_for(g, std::chrono::milliseconds(1));
        e.pins--;
        if (error) {
            lame = std::string("the GPU does not work: ") + error;
            return;
        }
        if (!room || stop) continue;
        evict(up);
        e.state = FAR;
        here++;
        lifts.fetch_add(1, std::memory_order_relaxed);
        filled = 0; // there is room for others
        work.notify_one();
        done.notify_all(); // see lend()
    }
}

Store::Clock::time_point Store::now() {
    return Clock::now() + std::chrono::milliseconds(passed.load(std::memory_order_relaxed));
}

// How many pages the buffer should give back. The system takes pages away from its programs when it needs memory: as many as
// it has taken since the last time, and three times more so that it can stop. A few now and then are normal. While the
// buffer fills up, the system only makes room for it: then it is enough that it does not get larger, which is one page.
// Pages of the file are taken before those of programs: then only the word of the system counts.
size_t Store::pressure(Clock::time_point now) {
    const int64_t n = (base ? 0 : displaced()) + feigned.load(std::memory_order_relaxed), taken = seen < 0 ? 0 : n - seen;
    const double steps = std::clamp(std::chrono::duration<double>(now - since) / STEP, 1., 10.);
    const size_t whole = all + away, more = used - std::min(used, before);
    seen = n;
    since = now;
    before = used;
    if (exhausted()) return whole / 8;
    if (double(taken) <= steps * double(std::min<size_t>(16 << 20, whole * size_t(PAGE) / 64))) return 0;
    return more * size_t(PAGE) >= size_t(taken) / 4 ? 1 : std::min(whole / 8, size_t(4 * taken) / size_t(PAGE));
}

// A system without free memory packs pages of its programs, and takes many of this buffer, as most experts are rarely
// used. They hardly get smaller, and it takes longer to unpack them than to read them again. So the buffer gives some back
// when this happens. After a quiet time it grows again in small steps, up to the limit. Called with the lock, but not
// during a pass, which relies on fit().
void Store::breathe() {
    const auto now = Store::now();
    if (now < look) return;
    look = now + STEP;
    if (const size_t n = pressure(now)) {
        if (std::exchange(grown, false)) patience = std::min(2 * patience, std::chrono::seconds(64 * QUIET));
        const bool still = now - calm < std::chrono::seconds(3);
        calm = now;
        // What the system takes until it notices does not count.
        look = now + std::chrono::milliseconds(base ? 1000 : 250);
        seen = -1;
        if (held) { // first it may take pages that were held
            may = held > 32768 ? held / 2 : 0;
            work.notify_one();
            if (!still) return;
        }
        const size_t to = std::min(all, std::max(stays(TALKS), std::min(all, used) - std::min(std::min(all, used), n)));
        away += all - to;
        all = to;
        most = int(all / width) - READERS;
        filled = usual.size();
        for (size_t i = idle.size(); i-- && used > all;) empty(idle[i]);
        while (used > all) {
            const int id = worst();
            if (id < 0) break;
            evict(id);
            empty(idle.back());
        }
        work.notify_one(); // see leave()
        return;
    }
    if (!away && may >= all) return;
    // Memory that nobody uses can be taken soon.
    const size_t step = (all + away) / 64 + 1, free = away && now - calm > std::chrono::seconds(2) ? size_t(unused()) / size_t(2 * PAGE) : 0;
    if (free < step && now - calm <= patience) return;
    if (away) {
        const size_t n = std::min(away, std::max(step, free));
        all += n;
        away -= n;
        most = int(all / width) - READERS;
        filled = 0;
        work.notify_one();
    } else if ((may += step) >= all) {
        may = size_t(-1);
    }
    grown = true;
    look = now + std::chrono::seconds(1);
    if (!away && may == size_t(-1)) patience = std::chrono::seconds(QUIET);
}

// An expert is needed. If the file is mapped and the system could take its pages, some may be missing: then it has to be
// read again, as the pass would get them one by one. Called with the lock.
void Store::ask([[maybe_unused]] int id) {
#ifdef __APPLE__
    if (!base) return;
    Entry& e = entry[size_t(id)];
    const uint32_t now = uint32_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count());
    if (e.state == IN && !e.held && !e.pins && now - e.seen > RECENT) {
        uint8_t* const p = const_cast<uint8_t*>(where(id));
        const size_t n = extent(id);
        for (size_t at : {size_t(0), n / size_t(2 * PAGE) * size_t(PAGE), n - size_t(PAGE)}) { // it takes neighbours together
            char there = 1;
            if (mincore(p + at, 1, &there) || (there & 1)) continue; // one page of the system, which has smaller ones on Intel
            evict(id);
            break;
        }
        if (e.state == IN && firm(id) && mlock(p, n)) loose(id);
    }
    e.seen = now;
#endif
}

// While the engine works it holds the pages of the experts, those that are used first of all. Otherwise a program that reads
// large files makes the system take them, although they are needed every few seconds. But the system must agree, see
// breathe(). firm: may this one be held, too? Both are called with the lock, loose() if it is not held any more.
bool Store::firm(int id) {
    Entry& e = entry[size_t(id)];
    if (e.held) return false;
    if (held + e.size > may) return false;
    held += e.size;
    return e.held = true;
}

void Store::loose(int id) {
    entry[size_t(id)].held = false;
    held -= entry[size_t(id)].size;
}

// Lets go of those that are used least, until there are not too many of them. After a pause, of all.
void Store::loosen(std::unique_lock<std::mutex>& g) {
    const size_t to = !busy && now() - ended > PAUSE ? 0 : may;
    if (held <= to) return;
    std::vector<std::pair<float, int>> some;
    for (size_t i = 0; i < entry.size(); i++)
        if (entry[i].held && entry[i].state == IN) some.emplace_back(use[int(i)], int(i));
    std::sort(some.begin(), some.end());
    for (const auto& [_, id] : some) {
        if (held <= to || stop) break;
        if (!entry[size_t(id)].held || entry[size_t(id)].state != IN) continue;
        loose(id);
        g.unlock();
        munlock(base + files[id].at(), extent(id));
        g.lock();
    }
}

// The pages of those that were replaced leave the memory.
void Store::leave(std::unique_lock<std::mutex>& g) {
    while (!gone.empty()) {
        const int id = gone.back();
        gone.pop_back();
        Entry& e = entry[size_t(id)];
        if (e.state != OUT && e.state != FAR) continue; // it is back already
        const bool firm = e.held;
        if (firm) loose(id);
        g.unlock();
        uint8_t* const p = const_cast<uint8_t*>(base) + files[id].at();
        if (firm) munlock(p, extent(id));
        msync(p, extent(id), MS_INVALIDATE);
        g.lock();
    }
}

// The disk begins to read an expert, if its pages may be in the memory of the system. rough: only its last bits are missing.
// full: they are wanted.
void Store::order([[maybe_unused]] int id, [[maybe_unused]] bool rough, [[maybe_unused]] bool full) {
    const ExpertFile& f = files[id];
    const auto range = [&]([[maybe_unused]] int64_t from, [[maybe_unused]] int64_t to) {
        from = from / PAGE * PAGE;
        to = std::min(int64_t(extent(id)), (to + PAGE - 1) / PAGE * PAGE);
#ifdef __APPLE__
        radvisory piece{off_t(f.at() + from), int(to - from)};
        if (base || view) fcntl(file, F_RDADVISE, &piece);
#else
        if (form) posix_fadvise(file, f.at() + from, off_t(to - from), POSIX_FADV_WILLNEED);
#endif
    };
    if (rough) range(0, PAGE);
    range(rough ? f.most() : 0, full ? f.bytes : f.most());
}

// Reads an expert into its place. False: it should be held, but the system does not do it.
bool Store::bring(int id, bool hold) {
    const uint8_t* const p = where(id);
    const size_t n = extent(id);
    if (!base) {
        transfer(file, false, const_cast<uint8_t*>(p), n, files[id].at(), "cannot read the weight file");
        return true;
    }
    if (hold && !mlock(p, n)) return true;
    static const size_t step = size_t(sysconf(_SC_PAGESIZE));
    for (size_t i = 0; i < n; i += step) *const_cast<const volatile uint8_t*>(p + i);
    return !hold;
}

// Is it a waste of time to read the rest of this expert? It was foreseen, but no layer needs it, and others wait.
bool Store::vain(int id) const {
    std::lock_guard<std::mutex> g(lock);
    return !crowd && !first.empty() && idle_wish(entry[size_t(id)]);
}

// Reads what is missing of a packed expert, the last bits only if they are wanted, and unpacks each part as soon as it is
// there. False: it is damaged, or it is not worth it, and `left` is set.
bool Store::expand(int id, bool test, Desk& d) {
    d.left = false;
    static const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const ExpertFile& f = files[id];
    Entry& e = entry[size_t(id)];
    uint8_t* const out = place(e.frame);
    const uint8_t* const p = view ? view + f.at() : d.copy.p;
    size_t from = 0, to = 0, fixed = 0; // these pages are there, and up to here the system cannot take them
    const auto leave = [&] {
        if (!view) return;
        if (fixed > from) munlock(p + from, fixed - from);
        msync(const_cast<uint8_t*>(p) + from, to - from, MS_INVALIDATE);
    };
    const auto wait = [&](size_t a, size_t b, size_t up) { // until these bytes are there. There may be more, but not after `up`
        a = a / page * page;
        if (a > to) {
            leave();
            from = to = fixed = a;
        }
        if (b <= to) return;
        b = std::min(extent(id), (std::max(b, view ? b : std::min(to + STRIDE, up)) + page - 1) / page * page);
        if (!view)
            transfer(file, false, d.copy.p + to, b - to, f.at() + int64_t(to), "cannot read the weight file");
        else if (fixed == to && !mlock(p + to, b - to))
            fixed = b;
        else
            for (size_t i = to; i < b; i += page) *const_cast<const volatile uint8_t*>(p + i);
        moved.fetch_add(int64_t(b - to), std::memory_order_relaxed);
        to = b;
    };
    bool rough, fine;
    {
        std::lock_guard<std::mutex> g(lock);
        rough = e.rough;
        fine = e.fine;
    }
    const size_t lead = std::min<size_t>(f.bytes, Tight::begin(*form));
    wait(0, lead, rough ? lead : size_t(f.most()));
    bool good = d.pack.open(*form, p, f.bytes) && int64_t(d.pack.plain()) <= f.room();
    const int parts = d.pack.parts();
    if (good && !rough) {
        d.pack.head(out);
        for (int i = 0; good && i < parts / 2; i++) {
            if ((d.left = vain(id))) break;
            wait(d.pack.begin(i), d.pack.end(i), size_t(f.most()));
            good = d.pack.unpack(i, out, test);
        }
        if (d.left) {
            leave();
            return false;
        }
        good = good && (!test || check(id, out, d.pack.plain()));
        reads.fetch_add(1, std::memory_order_relaxed);
    }
    bool full;
    {
        std::lock_guard<std::mutex> g(lock);
        e.rough = good;
        full = e.full;
    }
    if (good && full) {
        for (int i = parts / 2; good && i < parts; i++) {
            wait(d.pack.begin(i), d.pack.end(i), f.bytes);
            good = d.pack.unpack(i, out, !fine || source);
        }
        std::lock_guard<std::mutex> g(lock);
        e.rough = false;
        e.fine = good;
    }
    leave();
    return good;
}

// How much memory does the process take? Asked when the buffer gets larger and before every pass.
void Store::weigh() {
    if (base && buffer.n) peak = std::max(peak, footprint() + int64_t(used * size_t(PAGE)));
}

// Gives back the memory of a free frame.
void Store::empty(int i) {
    Frame& f = frame[size_t(i)];
    if (!f.pages) return;
    Map::renew(place(i), width * size_t(PAGE));
    used -= f.pages;
    f.pages = 0;
}

void Store::sure(bool good) const {
    if (good) return;
    std::lock_guard<std::mutex> g(lock);
    fail(trouble.empty() ? "an expert in the weight file is damaged or cannot be read" : trouble.c_str());
}

// What an expert is worth to the pass: it is planned, foreseen, or neither.
static int rank(const auto& e) { return e.wishes ? 2 : e.hope ? 1 : 0; }

// Will a pass with many rows need it, and how many layers later? If three rows are expected, it does in 19 of 20 cases.
bool Store::likely(int id) const { return rate[size_t(id)] >= std::max(3 / float(crowd), bar); }
int Store::distance(int id) const {
    const int l = id / layer;
    return l > front ? l - front : l - front + int(entry.size()) / layer;
}

// How much it is worth to have an expert in memory: as much as it is used. But a pass with many rows goes through all layers
// and needs most experts once. If each one that has just been used stayed, others would have to go shortly before their turn,
// and every pass would read everything again. So those that the text uses most stay in all layers, the others come just before
// their turn and go after it. The last pass of a text keeps everything that it still needs.
float Store::worth(int id) const {
    if (!crowd) return use[id];
    const int far = distance(id);
    if (likely(id) && (again ? far <= AHEAD : id / layer > front)) return 1e30f / float(far);
    return again ? rate[size_t(id)] : use[id];
}

// The expert that is worth least of those that can go, or -1. Those that are foreseen or planned stay as long as possible,
// the ones whose turn comes last are the first to go. There are thousands, so a search remembers some for the next times in
// the same pass, those that are worth least first.
int Store::worst() {
    constexpr size_t SOME = 16;
    while (!next_worst.empty()) {
        const auto [then, id] = next_worst.front();
        next_worst.erase(next_worst.begin());
        const Entry& x = entry[size_t(id)];
        if (x.state == IN && !x.pins && !rank(x) && worth(id) == then) return id;
    }
    int worst = -1;
    for (const Frame& f : frame) {
        if (f.expert < 0) continue;
        const Entry& x = entry[size_t(f.expert)];
        if (x.pins || x.state != IN) continue;
        const int a = rank(x);
        if (!a) {
            const std::pair<float, int> one{worth(f.expert), f.expert};
            if (next_worst.size() == SOME) {
                if (one >= next_worst.back()) continue;
                next_worst.pop_back();
            }
            next_worst.insert(std::upper_bound(next_worst.begin(), next_worst.end(), one), one);
        } else if (next_worst.empty()) {
            if (worst >= 0) {
                const Entry& y = entry[size_t(worst)];
                const int b = rank(y);
                if (a != b ? a > b : a == 2 ? x.turn < y.turn : use[f.expert] >= use[worst]) continue;
            }
            worst = f.expert;
        }
    }
    if (next_worst.empty()) return worst;
    worst = next_worst.front().second;
    next_worst.erase(next_worst.begin());
    return worst;
}

void Store::evict(int id) {
    Entry& w = entry[size_t(id)];
    w.state = OUT;
    w.rough = w.full = false;
    here--;
    Frame& f = frame[size_t(w.frame)];
    f.expert = -1;
    if (base) {
        used -= std::exchange(f.pages, 0);
        gone.push_back(id);
    }
    idle.push_back(w.frame);
    w.frame = -1;
}

size_t Store::spare(Who who) const {
    std::lock_guard<std::mutex> g(lock);
    const size_t n = all + away;
    return buffer.n && n > stays(who) ? (n - stays(who)) * size_t(PAGE) : 0;
}

bool Store::lend(size_t bytes, Who who) {
    const size_t n = (bytes + size_t(PAGE) - 1) / size_t(PAGE);
    std::unique_lock<std::mutex> g(lock);
    const size_t whole = n + stays(who);
    if (!buffer.n || all + away < whole) return false;
    if (all < whole) { // every pass needs it, so the system has to do without it
        away -= whole - all;
        all = whole;
    }
    all -= n;
    lent[who] += n;
    most = int(all / width) - READERS;
    // First the pages of free frames.
    for (size_t i = idle.size(); i-- && used > all;) empty(idle[i]);
    while (used > all) {
        const int id = worst();
        if (id >= 0) {
            evict(id);
            empty(idle.back());
        } else {
            // What the last pass has foreseen is still on its way.
            need(!failed, "cannot read the experts from the weight file");
            done.wait(g);
        }
    }
    leave(g);
    return true;
}

void Store::give(size_t bytes, Who who) {
    {
        const size_t n = (bytes + size_t(PAGE) - 1) / size_t(PAGE);
        std::lock_guard<std::mutex> g(lock);
        all += n;
        lent[who] -= n;
        most = int(all / width) - READERS;
        filled = 0;
    }
    work.notify_one();
}

void Store::map(uint8_t* out) const {
    std::lock_guard<std::mutex> g(lock);
    for (const Entry& e : entry) *out++ = uint8_t((!buffer.n || e.state >= IN ? 128 : 0) | (e.count & 127));
}

// Finds a frame for an expert. Called with the lock.
bool Store::reserve(int id, Claim claim) {
    Entry& e = entry[size_t(id)];
    for (;;) {
        if (base) { // frames have no pages of their own
            if (!idle.empty() && used + e.size <= all) {
                used += e.size;
                if (used > top) {
                    top = used;
                    weigh();
                }
                e.frame = idle.back();
                frame[size_t(e.frame)] = {id, e.size};
                idle.pop_back();
                return true;
            }
        } else if (!idle.empty()) { // the one with the most pages, but not with too many, then the pages of the others if there is no room
            const auto fits = [&](int f) { return frame[size_t(f)].pages <= e.size ? int64_t(frame[size_t(f)].pages) : -1; };
            const auto best = std::max_element(idle.begin(), idle.end(), [&](int a, int b) { return fits(a) < fits(b); });
            const int f = *best;
            if (fits(f) < 0) empty(f);
            const size_t more = e.size - frame[size_t(f)].pages;
            for (int o : idle) {
                if (used + more <= all) break;
                if (o != f) empty(o);
            }
            if (used + more <= all) {
                used += more;
                frame[size_t(f)] = {id, e.size};
                e.frame = f;
                idle.erase(best);
                return true;
            }
        }
        const int other = claim == NOBODY ? -1 : worst();
        if (other < 0 || (rank(entry[size_t(other)]) >= (e.wishes || e.pins ? 2 : 1) && claim != ANYBODY)) return false;
        if (claim == LATER && worth(other) >= worth(id)) return false;
        evict(other);
    }
}

// In a pass with many rows: the next one of those that the following layers will probably take. Not at the expense of others
// that are needed before it. Called with the lock.
bool Store::ahead(int& id) {
    const int layers = int(entry.size()) / layer;
    for (;;) {
        while (!soon.empty()) {
            id = soon.back();
            if (entry[size_t(id)].state == OUT) {
                if (!reserve(id, LATER)) return false;
                soon.pop_back();
                return true;
            }
            soon.pop_back();
        }
        if (seer == front + AHEAD || (!again && seer + 1 == layers)) return false;
        const int from = ++seer % layers * layer;
        for (int i = from; i < from + layer; i++)
            if (entry[size_t(i)].state == OUT && likely(i) && (!source || source->has(i))) soon.push_back(i);
        std::sort(soon.begin(), soon.end(), [&](int a, int b) { return rate[size_t(a)] < rate[size_t(b)]; });
    }
}

// The next expert that can be read now. extra: nobody has asked for it. Called with the lock.
bool Store::next(int& id, bool& extra) {
    extra = false;
    if (failed) return false;
    if (!first.empty()) {
        auto at = first.begin();
        if (source && !entry[size_t(*at)].pins) { // those on the disk do not wait for the network
            while (at != first.end() && !source->has(*at)) ++at;
            if (at == first.end()) at = first.begin();
        }
        id = *at;
        if (entry[size_t(id)].frame < 0 && !reserve(id, entry[size_t(id)].pins ? ANYBODY : IDLE)) return false;
        first.erase(at);
        return true;
    }
    while (!later.empty()) {
        id = later.front();
        later.pop_front();
        Entry& e = entry[size_t(id)];
        if (e.state == IN && e.rough && e.full && !e.pins) {
            here--;
            return true;
        }
        if (e.state != OUT) continue;
        if (reserve(id, IDLE)) return true;
        later.clear();
    }
    if (crowd && ahead(id)) return true;
    while (!filling && !wanted.empty()) {
        id = wanted.back();
        wanted.pop_back();
        if (entry[size_t(id)].state != OUT) continue;
        if (reserve(id, IDLE)) return extra = filling = true;
        wanted.clear();
    }
    while (!filling && filled < usual.size()) {
        id = usual[filled++];
        if (entry[size_t(id)].state != OUT) continue;
        if (source && !source->has(id)) { // it will come: the reader looks again after a second
            filled--;
            break;
        }
        if (reserve(id, NOBODY)) return extra = filling = true;
        filled = usual.size();
    }
    return false;
}

void Store::read(Desk& own) {
    std::unique_lock<std::mutex> g(lock);
    for (;;) {
        int id = -1;
        bool extra = false;
        try {
            while (!stop) {
                if (!busy) breathe();
                loosen(g);
                const bool found = next(id, extra);
                if (found) entry[size_t(id)].state = COMING;
                if (found) Power::follow();
                if (found && (base || form)) {
                    Entry& e = entry[size_t(id)];
                    // One that no pass has asked for comes completely.
                    const bool rough = e.rough, full = e.full |= !e.wishes && !e.hope;
                    g.unlock();
                    order(id, rough, full);
                    g.lock();
                }
                leave(g);
                if (found) break;
                work.wait_for(g, std::chrono::seconds(1));
            }
        } catch (...) { // no memory
            failed = true;
            done.notify_all();
            continue;
        }
        if (stop) return;
        Entry& e = entry[size_t(id)];
        const uint8_t* const p = where(id);
        const ExpertFile& f = files[id];
        const bool known = e.good, hold = base && firm(id);
        bool holds = true, ok = false;
        std::string lost;
        for (uint64_t turn = passes;; turn = passes) {
            g.unlock();
            lost.clear();
            for (int tries = source ? 2 : 1; !ok && tries--;) {
                try {
                    if (source) source->take(id, stop);
                } catch (const std::exception& x) {
                    lost = x.what();
                    break;
                }
                try {
                    const bool test = !known || source;
                    if (form)
                        ok = expand(id, test, own);
                    else {
                        holds = bring(id, hold);
                        ok = !test || check(id, p, f.bytes);
                    }
                } catch (...) {}
                if (source) source->drop(id);
                if (!source || own.left) break;
                if (!ok) source->forget(id); // it has arrived damaged
            }
            g.lock();
            if (own.left) {
                if (idle_wish(e)) break;
                own.left = false; // somebody needs it now
                continue;
            }
            if (ok && e.rough && e.full && !stop) { // somebody has asked for the last bits in the meantime
                ok = false;
                e.good = true;
                continue;
            }
            // What has gone wrong for a pass that has ended is no fault of the next one, which may want the same expert.
            if (lost.empty() || turn == passes || stop) break;
        }
        if (!form) {
            reads.fetch_add(1, std::memory_order_relaxed);
            moved.fetch_add(f.bytes, std::memory_order_relaxed);
        }
        if (extra) filling = false;
        if (!holds) loose(id);
        if (ok) {
            e.good = true;
            e.state = IN;
            here++;
            if (aide && !cramped) news.notify_one();
        } else {
            const bool left = std::exchange(own.left, false);
            if (!left) {
                failed = true;
                trouble = lost;
            }
            if (left || !lost.empty()) { // its frame is free again
                e.state = OUT;
                e.rough = e.full = false;
                frame[size_t(e.frame)].expert = -1;
                idle.push_back(e.frame);
                e.frame = -1;
            }
        }
        done.notify_all();
    }
}
} // namespace zd

extern "C" uint32_t zd_checksum(const void* p, int64_t bytes) {
    return zd::checksum(static_cast<const uint8_t*>(p), size_t(bytes));
}

// For tests: as if the system had packed so many bytes of this process, and as if so much time had passed.
extern "C" void zd_press(int64_t bytes, int64_t ms) {
    zd::feigned += bytes;
    zd::passed += ms;
}
