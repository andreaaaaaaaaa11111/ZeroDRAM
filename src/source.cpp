// See source.hpp. The program curl does the downloads, so nothing here has to know about encryption.
#include "source.hpp"
#include "child.hpp"
#include "experts.hpp"
#include "habits.hpp"
#include "sha.hpp"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <numeric>
#include <sys/file.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>

namespace zd {
namespace {
constexpr int TRIES = 6, URGENT = 5;       // without any progress, and if a pass waits
constexpr int64_t RUN = 1024;              // units that one worker gets
constexpr float HALF = 2000, MOST = 3000;  // tokens: after so many a use counts half, and the weight of all earlier ones
constexpr char MAGIC[8] = {'Z', 'D', 'P', 'A', 'R', 'T', '0', '1'};

// The last unit of FILE.part. The map lies before it, and before that the file with zeros up to a whole unit.
struct Tail {
    char magic[8];
    int64_t bytes, limit;
    char sha[72], url[8192];
};

int64_t up(int64_t n) { return (n + Source::UNIT - 1) / Source::UNIT * Source::UNIT; }

double clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool begins(const std::string& s, const char* with) { return !s.compare(0, std::strlen(with), with); }

// Gives a part of the disk back.
bool punch(int file, int64_t at, int64_t n) {
#if defined(__APPLE__)
    fpunchhole_t a{};
    a.fp_offset = at;
    a.fp_length = n;
    return !fcntl(file, F_PUNCHHOLE, &a);
#elif defined(FALLOC_FL_PUNCH_HOLE)
    return !fallocate(file, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, at, n);
#else
    return false;
#endif
}

void put(int file, const char* p, int64_t n, int64_t at) {
    while (n) {
        const ssize_t k = pwrite(file, p, size_t(n), at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) throw std::runtime_error(errno == ENOSPC ? "the disk is full" : "cannot write to the disk");
        p += k;
        at += k;
        n -= k;
    }
}

// How many experts a file has, and where their table is.
std::pair<int64_t, int64_t> outline(int file, int64_t bytes) {
    Header h;
    const bool good = pread(file, &h, sizeof h, 0) == ssize_t(sizeof h) && !std::memcmp(h.magic, "ZDARBOR", 8) && h.bytes == bytes;
    const bool large = good && h.kind >= 2 && h.experts > 0;
    const int64_t n = large && h.layers > 0 && h.layers <= 128 && h.experts <= 1024 ? h.layers * (h.experts + (h.kind >= 3)) : 0;
    if (!good || (large && (!n || h.expert < HEAD || h.expert > bytes - n * int64_t(sizeof(ExpertFile)))))
        throw std::runtime_error("this is not a weight file");
    return {n, h.expert};
}

const char* const TIGHT = "the limit for the disk is too small for this model";

std::mutex shelf;
std::map<std::string, std::weak_ptr<Source>>& all() {
    static std::map<std::string, std::weak_ptr<Source>> m;
    return m;
}

std::shared_ptr<Source> find(const std::string& path) {
    const auto it = all().find(path);
    return it == all().end() ? nullptr : it->second.lock();
}
} // namespace

std::shared_ptr<Source> Source::make(const std::string& path, const std::string& url, int64_t bytes, const std::string& sha,
                                     int64_t limit) {
    std::lock_guard<std::mutex> g(shelf);
    if (auto s = find(path)) {
        std::lock_guard<std::mutex> k(s->lock);
        if (!s->dead) {
            s->keep(limit);
            return s;
        }
        flock(s->file, LOCK_UN);
    }
    std::shared_ptr<Source> s(new Source(path, &url, bytes, sha, limit, false));
    all()[path] = s;
    return s;
}

std::shared_ptr<Source> Source::shrink(const std::string& path, const std::string& url, int64_t bytes, const std::string& sha,
                                       int64_t limit) {
    // The map and the end are added first. The new name comes last, so that the file is always one or the other.
    const int64_t units = up(bytes) / UNIT, wide = up((units + 7) / 8);
    std::string more(size_t(up(bytes) - bytes + wide + UNIT), '\0');
    char* const map = more.data() + (up(bytes) - bytes);
    std::memset(map, 255, size_t(units / 8));
    if (units % 8) map[units / 8] = char((1 << (units % 8)) - 1);
    Tail t{};
    if (url.size() >= sizeof t.url || sha.size() != 64) throw std::runtime_error("this model cannot be downloaded");
    std::memcpy(t.magic, MAGIC, 8);
    t.bytes = bytes;
    t.limit = limit;
    std::memcpy(t.sha, sha.c_str(), 65);
    std::memcpy(t.url, url.c_str(), url.size());
    std::memcpy(map + wide, &t, sizeof t);
    const int file = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (file < 0) throw std::runtime_error("cannot write to " + path);
    try {
        struct stat s;
        if (fstat(file, &s) || s.st_size != bytes) throw std::runtime_error("this is not the whole file: " + path);
        const auto [n, table] = outline(file, bytes);
        std::vector<ExpertFile> f(static_cast<size_t>(n));
        if (!n || pread(file, f.data(), f.size() * sizeof f[0], table) != ssize_t(f.size() * sizeof f[0]))
            throw std::runtime_error("this model needs its whole file");
        int64_t least = bytes, largest = 0;
        for (const ExpertFile& e : f) {
            least -= up(e.bytes);
            largest = std::max(largest, up(e.bytes));
        }
        if (least + 2 * WORKERS * largest > limit) throw std::runtime_error(TIGHT);
        put(file, more.data(), int64_t(more.size()), bytes);
        if (fsync(file)) throw std::runtime_error("cannot write to the disk");
    } catch (const std::exception&) {
        if (ftruncate(file, bytes)) {} // it is as before, or the next start repairs it
        close(file);
        throw;
    }
    close(file);
    discard(path);
    if (rename(path.c_str(), (path + ".part").c_str())) throw std::runtime_error("cannot write to the disk");
    return make(path, url, bytes, sha, limit);
}

void Source::recover(const std::string& path, int64_t bytes) {
    const int64_t units = up(bytes) / UNIT, all = up(bytes) + up((units + 7) / 8) + UNIT;
    struct stat s;
    if (stat(path.c_str(), &s) || s.st_size <= bytes || s.st_size > all) return;
    Tail t{};
    const int file = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (file < 0) return;
    const bool good = s.st_size == all && pread(file, &t, sizeof t, all - UNIT) == ssize_t(sizeof t) && !std::memcmp(t.magic, MAGIC, 8) &&
                      t.bytes == bytes;
    if (good ? rename(path.c_str(), (path + ".part").c_str()) : ftruncate(file, bytes)) {} // it is tried again at the next start
    close(file);
}

std::shared_ptr<Source> Source::of(const std::string& path) {
    std::lock_guard<std::mutex> g(shelf);
    if (auto s = find(path)) return s;
    if (access((path + ".part").c_str(), F_OK)) return nullptr;
    std::shared_ptr<Source> s(new Source(path, nullptr, 0, "", 0, false));
    all()[path] = s;
    return s;
}

bool Source::look(const std::string& path, Now& out) {
    {
        std::unique_lock<std::mutex> g(shelf);
        if (auto s = find(path)) {
            g.unlock();
            out = s->now();
            return true;
        }
    }
    try {
        Source s(path, nullptr, 0, "", 0, true);
        out = s.now();
        return true;
    } catch (const std::exception&) { return false; }
}

void Source::discard(const std::string& path) {
    std::lock_guard<std::mutex> g(shelf);
    if (auto s = find(path)) {
        std::lock_guard<std::mutex> k(s->lock);
        s->loading = false;
        s->dead = true;
    }
    all().erase(path);
}

// url: null if the file must be there. only: to look at it.
Source::Source(const std::string& p, const std::string* from, int64_t size, const std::string& sum, int64_t most, bool only)
    : path(p) {
    const std::string name = path + ".part";
    struct Guard {
        Source* s;

        ~Guard() {
            if (!s) return;
            if (s->map) munmap(s->map, s->wide);
            if (s->file >= 0) close(s->file);
        }
    } guard{this};
    file = open(name.c_str(), only ? O_RDONLY | O_CLOEXEC : O_RDWR | O_CLOEXEC | (from ? O_CREAT : 0), 0644);
    if (file < 0) throw std::runtime_error(from ? "cannot write to the folder of " + name : "cannot open " + name);
    if (!only && flock(file, LOCK_EX | LOCK_NB)) throw std::runtime_error("another program is downloading this model");
    struct stat s;
    Tail t{};
    if (fstat(file, &s)) throw std::runtime_error("cannot read " + name);
    const auto spread = [&](int64_t b) { // sizes of the parts
        bytes = b;
        units = up(b) / UNIT;
        wide = size_t(up((units + 7) / 8));
        return up(b) + int64_t(wide) + UNIT;
    };
    const bool known = s.st_size > UNIT && s.st_size % UNIT == 0 &&
                       pread(file, &t, sizeof t, s.st_size - UNIT) == ssize_t(sizeof t) && !std::memcmp(t.magic, MAGIC, 8) &&
                       t.bytes > 0 && t.bytes < s.st_size && spread(t.bytes) == s.st_size && !t.sha[64] && !t.url[sizeof t.url - 1] &&
                       (!from || (t.bytes == size && sum == t.sha));
    if (!known) {
        if (!from) throw std::runtime_error("this is not the beginning of a download: " + name);
        const int64_t n = spread(size);
        if (from->size() >= sizeof t.url || sum.size() != 64) throw std::runtime_error("this model cannot be downloaded");
        if (ftruncate(file, 0) || ftruncate(file, n)) throw std::runtime_error("cannot write to the disk");
        t = {};
    }
    if (from) {
        std::memcpy(t.magic, MAGIC, 8);
        t.bytes = size;
        t.limit = most;
        std::memcpy(t.sha, sum.c_str(), 65);
        std::memset(t.url, 0, sizeof t.url);
        std::memcpy(t.url, from->c_str(), from->size());
        put(file, reinterpret_cast<const char*>(&t), sizeof t, up(bytes) + int64_t(wide));
    }
    url = t.url;
    sha = t.sha;
    limit = t.limit;
    void* m = mmap(nullptr, wide, only ? PROT_READ : PROT_READ | PROT_WRITE, only ? MAP_PRIVATE : MAP_SHARED, file, up(bytes));
    if (m == MAP_FAILED) throw std::runtime_error("cannot read " + name);
    map = static_cast<uint8_t*>(m);
    for (int64_t i = 0; i < (units + 7) / 8; i++) there += std::popcount(map[i]);
    if (Task u; limit && !only && gap(0, units, 1, u) && !punch(file, u.from * UNIT, UNIT))
        throw std::runtime_error("this disk only holds whole files");
    try {
        for (Step before = KNOWN; step != before && step < KNOWN; study()) before = step;
    } catch (const std::exception&) {
        if (!from) throw;
        // Its beginning is damaged: everything comes again.
        std::memset(map, 0, wide);
        punch(file, 0, up(bytes));
        there = need = lack = 0;
        step = TOP;
        item.clear();
        base.clear();
    }
    times.assign(1, {clock(), 0});
    guard.s = nullptr;
    if (only) return;
    if (step == KNOWN && !tight()) room(0, true); // the limit may be a new one
    for (int i = 0; i < WORKERS; i++) worker.emplace_back([this] { work(); });
}

Source::~Source() {
    {
        std::lock_guard<std::mutex> g(lock);
        quit = true;
    }
    todo.notify_all();
    done.notify_all();
    for (auto& t : worker) t.join();
    if (map) munmap(map, wide);
    if (file >= 0) close(file);
}

void Source::load(bool everything) {
    {
        std::lock_guard<std::mutex> g(lock);
        loading = everything && !whole;
        if (everything) error.clear();
        again(); // there may be more room, or something has failed
    }
    todo.notify_all();
}

Source::Now Source::now() {
    std::lock_guard<std::mutex> g(lock);
    Now n;
    n.bytes = bytes;
    n.done = whole ? bytes : checking ? seen : std::min(bytes, there * UNIT);
    n.limit = limit;
    n.start = step == KNOWN ? need * UNIT : 0;
    n.begun = step == KNOWN ? (need - lack) * UNIT : 0;
    n.loading = loading && !checking;
    n.checking = checking;
    n.whole = whole;
    n.error = error;
    const double t = clock();
    if (!checking && t > times.front().first + .2) n.speed = double(moved - times.front().second) / (t - times.front().first);
    if (t > times.back().first + .5) {
        times.emplace_back(t, moved);
        if (times.size() > 12) times.pop_front();
    }
    return n;
}

bool Source::has(int e) {
    std::lock_guard<std::mutex> g(lock);
    return whole || !item[size_t(e)].lack;
}

// Called with the lock.
void Source::want(int e) {
    Item& x = item[size_t(e)];
    if (!x.lack || x.asked) return;
    x.asked = true;
    rush++;
    rest = clock() + 1;
    wanted.push_back(e);
}

void Source::plan(const int* expert, const int* rows, int n, const std::vector<int>& absent) {
    bool some;
    {
        std::lock_guard<std::mutex> g(lock);
        if (whole) return;
        for (int i = 0; i < n; i++) item[size_t(expert[i])].use += unit * (rows ? float(rows[i]) : 1);
        for (int e : absent) want(e);
        some = rush;
    }
    if (some) todo.notify_all();
}

void Source::hope(std::vector<int> expert) {
    if (expert.empty()) return;
    {
        std::lock_guard<std::mutex> g(lock);
        if (whole) return;
        hoped.assign(expert.begin(), expert.end());
    }
    todo.notify_all();
}

void Source::take(int e, const std::atomic<bool>& stop) {
    std::unique_lock<std::mutex> g(lock);
    if (whole) return;
    Item& x = item[size_t(e)];
    x.pins++;
    const uint64_t before = failures;
    while (!whole && x.lack) {
        if (stop || quit || failures != before) {
            x.pins--;
            throw std::runtime_error(stop || quit ? "stopped" : "a part of the model cannot come from the network: " + error);
        }
        want(e);
        todo.notify_all();
        done.wait_for(g, std::chrono::milliseconds(200));
    }
}

void Source::drop(int e) {
    std::lock_guard<std::mutex> g(lock);
    if (Item& x = item[size_t(e)]; x.pins) x.pins--;
}

// Gives up what is there of an expert. Called with the lock.
void Source::lose(int e) {
    Item& x = item[size_t(e)];
    for (int64_t u = x.from; u < x.to; u++)
        if (bit(u)) {
            map[u >> 3] &= uint8_t(~(1 << (u & 7)));
            there--;
            x.lack++;
        }
    punch(file, x.from * UNIT, (x.to - x.from) * UNIT);
}

void Source::forget(int e) {
    std::lock_guard<std::mutex> g(lock);
    if (!whole) lose(e);
}

void Source::clear(int tokens) {
    std::lock_guard<std::mutex> g(lock);
    if (whole) return;
    passes++;
    unit *= std::exp2(float(tokens) / HALF);
    if (unit > 1e20f) {
        for (Item& x : item) x.use /= unit;
        unit = 1;
    }
    for (int e : wanted) item[size_t(e)].asked = false;
    for (Item& x : item) x.asked = false;
    wanted.clear();
    hoped.clear();
    rush = 0;
}

// The first units that are missing, at most so many.
bool Source::gap(int64_t from, int64_t to, int64_t most, Task& t) const {
    while (from < to && bit(from)) from++;
    if (from == to) return false;
    t.from = t.to = from;
    while (t.to < to && t.to < from + most && !bit(t.to)) t.to++;
    return true;
}

// Learns more about the file as soon as its first parts are there. Called with the lock.
void Source::study() {
    if (step == TOP) {
        if (!bit(0)) return;
        std::tie(count, table) = outline(file, bytes);
        step = TABLE;
    }
    Task t;
    if (step != TABLE || (count && gap(table / UNIT, up(table + count * int64_t(sizeof(ExpertFile))) / UNIT, units, t))) return;
    std::vector<ExpertFile> f(static_cast<size_t>(count));
    if (count && pread(file, f.data(), f.size() * sizeof f[0], table) != ssize_t(f.size() * sizeof f[0]))
        throw std::runtime_error("cannot read " + path + ".part");
    item.resize(size_t(count));
    std::vector<int> place(item.size());
    std::vector<float> worth(item.size());
    const Habits habits(path, bytes, item.size());
    const float usual = Habits::USUAL + std::min(habits.known(), MOST);
    for (size_t i = 0; i < item.size(); i++) {
        Item& x = item[i];
        x.from = f[i].at() / UNIT;
        x.to = up(f[i].at() + f[i].bytes) / UNIT;
        if (f[i].at() < HEAD || !f[i].bytes || x.to > units) throw std::runtime_error("this is not a weight file");
        for (int64_t u = x.from; u < x.to; u++) x.lack += !bit(u);
        x.prior = usual * habits.share(int(i), f[i].usual());
        worth[i] = x.prior / float(x.to - x.from);
        place[i] = int(i);
    }
    order = place;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return worth[size_t(a)] > worth[size_t(b)]; });
    std::sort(place.begin(), place.end(), [&](int a, int b) { return item[size_t(a)].from < item[size_t(b)].from; });
    int64_t at = 0;
    for (int e : place) {
        const Item& x = item[size_t(e)];
        if (x.from < at) throw std::runtime_error("this is not a weight file");
        if (x.from > at) base.emplace_back(at, x.from);
        at = x.to;
    }
    if (at < units) base.emplace_back(at, units);
    for (auto& [a, b] : base)
        for (int64_t u = a; u < b; u++) {
            need++;
            lack += !bit(u);
        }
    if (!base.empty()) cursor = base[0].first;
    step = KNOWN;
}

// From now on at most so many bytes stay on the disk. Called with the lock.
void Source::keep(int64_t most) {
    if (limit != most) {
        limit = most;
        put(file, reinterpret_cast<const char*>(&limit), sizeof limit, up(bytes) + int64_t(wide) + int64_t(offsetof(Tail, limit)));
    }
    if (step == KNOWN && !tight()) room(0, true);
}

// Is the limit too small?
bool Source::tight() const {
    int64_t largest = 0;
    for (const Item& x : item) largest = std::max(largest, x.to - x.from);
    return limit && (need + 2 * WORKERS * largest) * UNIT > limit;
}

// Is there room for so many units? others: experts that are used least may go. Called with the lock.
bool Source::room(int64_t n, bool others) {
    while (limit && (there + coming + n) * UNIT > limit) {
        int worst = -1;
        float least = 0;
        for (size_t i = 0; others && i < item.size(); i++) {
            const Item& x = item[i];
            const int64_t size = x.to - x.from;
            if (x.lack == size || x.busy || x.pins || x.asked) continue;
            const float worth = (x.use / unit + x.prior) / float(size);
            if (worst < 0 || worth < least) worst = int(i), least = worth;
        }
        if (worst < 0) return false;
        lose(worst);
    }
    return true;
}

// What a worker can do now. Called with the lock.
bool Source::pick(Task& t) {
    if (whole || checking || dead) return false;
    t = {};
    t.pass = passes;
    const auto begin = [&] {
        coming += t.to - t.from;
        if (t.item >= 0) item[size_t(t.item)].busy = true;
        return true;
    };
    for (std::deque<int>* q : {&wanted, &hoped}) {
        if (q == &hoped && calm >= WORKERS - 1) break; // one worker is always free for what a pass waits for
        for (auto it = q->begin(); it != q->end();) {
            Item& x = item[size_t(*it)];
            if (!x.lack) {
                it = q->erase(it);
            } else if (x.busy || !gap(x.from, x.to, units, t) || !room(t.to - t.from, true)) {
                ++it;
            } else {
                t.item = *it;
                t.idle = false;
                return begin();
            }
        }
    }
    if (!loading || clock() < rest) return false;
    if (step < KNOWN) {
        if (front) return false;
        const bool top = step == TOP;
        const int64_t from = top ? 0 : table / UNIT, to = top ? 1 : up(table + count * int64_t(sizeof(ExpertFile))) / UNIT;
        return gap(from, to, units, t) && (front = begin());
    }
    if (!item.empty() && !lack && calm >= WORKERS - 1) return false;
    if (tight()) {
        error = TIGHT;
        return loading = false;
    }
    for (; part < base.size(); cursor = ++part < base.size() ? base[part].first : 0)
        if (gap(cursor, base[part].second, RUN, t)) {
            cursor = t.to;
            return begin();
        }
    for (; next < order.size(); next++) {
        const Item& x = item[size_t(order[next])];
        if (x.busy || !gap(x.from, x.to, units, t)) continue;
        if (!room(t.to - t.from, false)) break;
        t.item = order[next++];
        return begin();
    }
    if (!coming && there < units) {
        // Something has been left out: it had no room, or its download has failed.
        if (part == base.size() && lack) {
            again();
            return pick(t);
        }
        loading = false; // as much as the limit allows
    }
    return false;
}

// These units of a task are there. Called with the lock.
void Source::arrived(const Task& t, int64_t from, int64_t to) {
    for (int64_t u = from; u < to; u++) {
        coming--;
        if (bit(u)) continue;
        map[u >> 3] |= uint8_t(1 << (u & 7));
        there++;
        if (step < KNOWN) continue;
        if (t.item < 0) {
            lack--;
            continue;
        }
        Item& x = item[size_t(t.item)];
        if (!--x.lack && x.asked) {
            x.asked = false;
            rush--;
            rest = clock() + 1;
        }
    }
    done.notify_all();
}

// Gets the units of a task. False: this has failed, or nobody wants them any more.
bool Source::fetch(const Task& t, std::string& why) {
    std::vector<char> block(256 << 10);
    int64_t at = t.from * UNIT;
    const int64_t end = std::min(t.to * UNIT, bytes);
    for (int tries = 0;;) {
        const int64_t before = at;
        Child curl({"curl", "-q", "--fail", "--location", "--max-redirs", "8", "--silent", "--show-error", "--include",
                    "--suppress-connect-headers", "--connect-timeout", "20", "--speed-limit", "1", "--speed-time", "60", "--proto",
                    begins(url, "https:") ? "=https" : "=http", "--user-agent", "zerodram/" ZD_VERSION, "--range",
                    std::to_string(at) + "-" + std::to_string(end - 1), "--output", "-", "--url", url});
        std::string head;
        bool body = false, urgent = false;
        int status = 0;
        while (at < end) {
            {
                std::lock_guard<std::mutex> g(lock);
                urgent = asked(t);
                // What a pass waits for comes first: this has to wait.
                if (quit || (t.idle && !urgent && (!loading || clock() < rest))) {
                    curl.stop();
                    why.clear();
                    return false;
                }
            }
            const ssize_t k = curl.read(block.data(), block.size(), .25);
            if (!k) break;
            if (k < 0) continue;
            const char* p = block.data();
            int64_t n = k;
            if (!body) {
                head.append(p, size_t(n));
                size_t stop;
                while ((stop = head.find("\r\n\r\n")) != head.npos) {
                    status = head.size() > 12 && begins(head, "HTTP/") ? std::atoi(head.c_str() + head.find(' ')) : 0;
                    if (status >= 200 && status < 300) break;
                    head.erase(0, stop + 4); // a redirection
                }
                if (stop == head.npos) {
                    if (head.size() > 1 << 18) throw std::runtime_error("the server does not send a file");
                    continue;
                }
                std::string lines = head.substr(0, stop);
                for (char& c : lines) c = char(std::tolower(static_cast<unsigned char>(c)));
                long long a = -1, z = -1, size = -1;
                if (const size_t r = lines.find("\r\ncontent-range:"); r != lines.npos)
                    std::sscanf(lines.c_str() + r + 16, " bytes %lld-%lld/%lld", &a, &z, &size);
                if (status != 206 || a != at) throw std::runtime_error("this server cannot send parts of a file");
                if (size != bytes) throw std::runtime_error("the file on the server is another one");
                body = true;
                std::memmove(block.data(), head.data() + stop + 4, size_t(n = int64_t(head.size() - stop - 4)));
            }
            n = std::min(n, end - at);
            put(file, p, n, at);
            const int64_t from = at / UNIT, to = at + n == end ? t.to : (at + n) / UNIT;
            at += n;
            std::lock_guard<std::mutex> g(lock);
            moved += n;
            if (to > from) arrived(t, from, to);
            if (const double x = clock(); x > times.back().first + .5) {
                times.emplace_back(x, moved);
                if (times.size() > 12) times.pop_front();
            }
        }
        if (at == end) {
            curl.stop();
            return true;
        }
        const int result = curl.wait();
        tries = at > before ? 0 : tries + 1;
        why = curl.words.substr(0, curl.words.find('\n'));
        if (begins(why, "curl: ")) why.erase(0, 6);
        if (why.empty()) why = "the connection has ended";
        const bool busy = why.find("error: 429") != why.npos || why.find("error: 5") != why.npos;
        if ((result == 22 && !busy) || tries >= (urgent ? URGENT : TRIES)) return false;
        for (int i = 0; i < 4 << tries && !quit; i++) std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
}

// Looks for everything that is missing from the start. Called with the lock.
void Source::again() {
    next = part = 0;
    cursor = base.empty() ? 0 : base[0].first;
}

// The checksum of the file is wrong: maybe the computer has stopped before all of it was on the disk. The damaged experts
// have to come again, and what every pass needs if there are none, or if this does not help. False: nothing helps.
bool Source::mend() {
    if (item.empty() || ++mended > 2) return false;
    std::vector<ExpertFile> f(item.size());
    if (pread(file, f.data(), f.size() * sizeof f[0], table) != ssize_t(f.size() * sizeof f[0])) return false;
    std::vector<int> bad;
    std::vector<uint8_t> b;
    for (size_t i = 0; i < f.size() && !quit; i++) {
        b.resize(f[i].bytes);
        if (f[i].at() != item[i].from * UNIT || pread(file, b.data(), b.size(), f[i].at()) != ssize_t(b.size()) ||
            checksum(b.data(), b.size()) != f[i].check)
            bad.push_back(int(i));
    }
    std::lock_guard<std::mutex> g(lock);
    for (int e : bad) lose(e);
    if (bad.empty() || mended > 1)
        for (auto& [a, z] : base)
            for (int64_t u = a; u < z; u++) {
                map[u >> 3] &= uint8_t(~(1 << (u & 7)));
                there--;
                lack++;
            }
    again();
    return loading = true;
}

// The file is complete. If its checksum is right it gets its name. Called with the lock.
void Source::seal(std::unique_lock<std::mutex>& g) {
    checking = true;
    seen = 0;
    g.unlock();
    Sha sum;
    std::vector<uint8_t> block(4 << 20);
    bool read = true;
    for (int64_t at = 0; at < bytes && !quit && read;) {
        const ssize_t k = pread(file, block.data(), size_t(std::min<int64_t>(int64_t(block.size()), bytes - at)), at);
        read = k > 0;
        if (!read) break;
        sum.add(block.data(), size_t(k));
        at += k;
        std::lock_guard<std::mutex> l(lock);
        seen = at;
    }
    uint8_t d[32];
    char hex[65];
    sum.end(d);
    for (int i = 0; i < 32; i++) std::snprintf(hex + 2 * i, 3, "%02x", d[i]);
    const bool more = read && !quit && sha != hex && mend();
    g.lock();
    checking = false;
    if (quit || more) return;
    loading = false;
    const std::string name = path + ".part";
    if (!read) {
        error = "cannot read " + name;
        dead = true;
    } else if (sha != hex) {
        unlink(name.c_str());
        error = "the file has arrived damaged and was deleted: its checksum is wrong";
        dead = true;
    } else if (whole = true; ftruncate(file, bytes) || fsync(file) || rename(name.c_str(), path.c_str())) {
        error = "cannot write to the disk";
        dead = true;
    }
}

void Source::work() {
    std::unique_lock<std::mutex> g(lock);
    while (!quit) {
        Task t;
        if (!pick(t)) {
            if (!checking && !whole && !dead && step == KNOWN && there == units && !coming)
                seal(g);
            else if (loading)
                todo.wait_for(g, std::chrono::milliseconds(200));
            else
                todo.wait(g);
            continue;
        }
        const bool other = !asked(t);
        calm += other;
        g.unlock();
        std::string why;
        bool ok = false;
        try {
            ok = fetch(t, why);
        } catch (const std::exception& e) { why = e.what(); }
        g.lock();
        calm -= other;
        for (int64_t u = t.from; !whole && u < t.to; u++) coming -= !bit(u);
        const bool urgent = asked(t);
        if (t.item >= 0)
            item[size_t(t.item)].busy = false;
        else if (step < KNOWN)
            front = false;
        if (ok && step < KNOWN) {
            try {
                study();
            } catch (const std::exception& e) {
                ok = false;
                why = e.what();
                dead = true;
            }
        }
        if (!ok) again(); // the rest of it comes later
        // If the pass that wanted it has ended, the next one tries again.
        if (!ok && !quit && !why.empty() && (t.idle || t.pass == passes || dead)) {
            error = why;
            loading = false;
            hoped.clear();
            if (!there) { // there is no such file
                unlink((path + ".part").c_str());
                dead = true;
            }
            if (urgent || dead) { // the pass has to know
                failures++;
                for (Item& x : item) x.asked = false;
                wanted.clear();
                rush = 0;
            }
        }
        done.notify_all();
        todo.notify_all();
    }
}
} // namespace zd
