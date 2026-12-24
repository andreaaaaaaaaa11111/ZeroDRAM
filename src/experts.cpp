// See experts.hpp.
#include "experts.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>

namespace zd {
uint32_t checksum(const uint8_t* p, size_t n) { return crc32c(p, n); }

Store::Store(int fd, const uint8_t* mapped, const ExpertFile* f, int count, int perLayer, size_t size, size_t least,
             size_t extra, std::function<bool(int, const uint8_t*)> test)
    : file(fd), base(mapped), files(f), layer(perLayer), entry(size_t(count)), check(std::move(test)), use(size_t(count)) {
    if (!size) return;
    size_t sum = 0;
    for (int i = 0; i < count; i++) {
        const size_t n = pages(files[i].bytes);
        entry[size_t(i)].size = uint32_t(n);
        width = std::max(width, n);
        sum += n;
    }
    all = size / size_t(PAGE);
    window = extra / size_t(PAGE);
    floor = (least + size_t(PAGE) - 1) / size_t(PAGE);
    most = int(all / width) - READERS;
    need(most >= 1, "the memory limit is too small for the experts");
    // Twice as many frames as experts of the usual size fit.
    frame.resize(std::min(size_t(count), 2 * all * size_t(count) / sum + 1));
    buffer = Map(frame.size() * width * size_t(PAGE));
    for (size_t i = frame.size(); i--;) idle.push_back(int(i));
    std::vector<float> worth(entry.size());
    for (int i = 0; i < count; i++)
        worth[size_t(i)] = std::exp2(float(files[i].often()) / 1024) / float(entry[size_t(i)].size);
    usual.resize(size_t(count));
    std::iota(usual.begin(), usual.end(), 0);
    std::stable_sort(usual.begin(), usual.end(), [&](int a, int b) { return worth[size_t(a)] > worth[size_t(b)]; });
    for (int i = 0; i < READERS; i++) reader.emplace_back([this] { read(); });
}

Store::~Store() {
    {
        std::lock_guard<std::mutex> g(lock);
        stop = true;
    }
    work.notify_all();
    for (auto& t : reader) t.join();
    if (file >= 0) close(file);
}

void Store::plan(const int* expert, const int* rows, int count) {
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
    {
        std::lock_guard<std::mutex> g(lock);
        // What was foreseen for this layer is needed now or not at all.
        const int l = expert[0] / layer;
        std::erase_if(hopes, [&](int e) { return e / layer <= l && !(entry[size_t(e)].hope = false); });
        std::erase_if(later, [&](int e) { return e / layer <= l; });
        for (int i = 0; i < count; i++) {
            Entry& e = entry[size_t(expert[i])];
            use.add(expert[i], rows ? float(rows[i]) : 1.f);
            e.wishes++;
            e.count++;
            e.turn = turns++;
            if (e.state != OUT) continue;
            e.state = QUEUED;
            first.push_back(expert[i]);
        }
    }
    work.notify_all();
}

void Store::foresee(const int* expert, int count) {
    if (!buffer.n) return;
    {
        std::lock_guard<std::mutex> g(lock);
        for (int e : hopes) entry[size_t(e)].hope = false;
        hopes.assign(expert, expert + count);
        later.clear();
        for (int e : hopes) {
            entry[size_t(e)].hope = true;
            if (entry[size_t(e)].state == OUT) later.push_back(e);
        }
        if (later.empty()) return;
    }
    work.notify_all();
}

const uint8_t* Store::take(int id) {
    Entry& e = entry[size_t(id)];
    uses.fetch_add(1, std::memory_order_relaxed);
    if (!buffer.n) {
        const uint8_t* p = base + files[id].at();
        if (!e.good) { // more than one thread may find this out
            need(check(id, p), "the weight file is damaged: an expert is wrong");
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
            if (e.state == QUEUED) std::erase(first, id);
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
    return place(e.frame);
}

void Store::drop(int id) {
    if (!buffer.n) return;
    bool some;
    {
        std::lock_guard<std::mutex> g(lock);
        Entry& e = entry[size_t(id)];
        if (e.wishes) e.wishes--;
        some = !--e.pins && !(first.empty() && later.empty());
    }
    if (some) work.notify_one();
}

void Store::clear(int tokens) {
    if (!buffer.n) return;
    std::lock_guard<std::mutex> g(lock);
    for (int id : first) entry[size_t(id)].state = OUT;
    first.clear();
    later.clear();
    hopes.clear();
    for (auto& e : entry) e.wishes = e.hope = 0;
    use.fade(tokens);
}

// Gives back pages of a frame that are more than size.
void Store::shrink(int i, size_t size) {
    Frame& f = frame[size_t(i)];
    if (f.pages <= size) return;
    Map::release(place(i) + size * size_t(PAGE), (f.pages - size) * size_t(PAGE));
    used -= f.pages - size;
    f.pages = uint32_t(size);
}

// What an expert is worth to the pass: it is planned, foreseen, or neither.
static int rank(const auto& e) { return e.wishes ? 2 : e.hope ? 1 : 0; }

// The expert that is used least of those that can go, or -1. Those that are foreseen or planned stay as long as possible,
// the ones whose turn comes last are the first to go.
int Store::worst() const {
    int worst = -1;
    for (const Frame& f : frame) {
        if (f.expert < 0) continue;
        const Entry& x = entry[size_t(f.expert)];
        if (x.pins || x.state != IN) continue;
        if (worst >= 0) {
            const Entry& y = entry[size_t(worst)];
            const int a = rank(x), b = rank(y);
            if (a != b ? a > b : a == 2 ? x.turn < y.turn : use[f.expert] >= use[worst]) continue;
        }
        worst = f.expert;
    }
    return worst;
}

void Store::evict(int id) {
    Entry& w = entry[size_t(id)];
    w.state = OUT;
    frame[size_t(w.frame)].expert = -1;
    idle.push_back(w.frame);
    w.frame = -1;
}

size_t Store::spare(bool deep) const {
    std::lock_guard<std::mutex> g(lock);
    const size_t stays = floor + (deep ? 0 : window);
    return buffer.n && all > stays ? (all - stays) * size_t(PAGE) : 0;
}

bool Store::lend(size_t bytes, bool deep) {
    const size_t n = (bytes + size_t(PAGE) - 1) / size_t(PAGE);
    std::unique_lock<std::mutex> g(lock);
    if (!buffer.n || all < n + floor + (deep ? 0 : window)) return false;
    all -= n;
    most = int(all / width) - READERS;
    // First the pages of free frames.
    for (size_t i = idle.size(); i-- && used > all;) shrink(idle[i], 0);
    while (used > all) {
        const int id = worst();
        if (id >= 0) {
            evict(id);
            shrink(idle.back(), 0);
        } else {
            // What the last pass has foreseen is still on its way.
            need(!failed, "cannot read the experts from the weight file");
            done.wait(g);
        }
    }
    return true;
}

void Store::give(size_t bytes) {
    {
        std::lock_guard<std::mutex> g(lock);
        all += (bytes + size_t(PAGE) - 1) / size_t(PAGE);
        most = int(all / width) - READERS;
        filled = 0;
    }
    work.notify_one();
}

void Store::map(uint8_t* out) const {
    std::lock_guard<std::mutex> g(lock);
    for (const Entry& e : entry) *out++ = uint8_t((!buffer.n || e.state == IN ? 128 : 0) | (e.count & 127));
}

// Finds a frame for an expert. Called with the lock.
bool Store::reserve(int id, Claim claim) {
    Entry& e = entry[size_t(id)];
    for (;;) {
        // The free frame whose pages are of most use, then those of the others if they are too many.
        if (!idle.empty()) {
            const auto best = std::max_element(idle.begin(), idle.end(), [&](int a, int b) {
                return std::min(frame[size_t(a)].pages, e.size) < std::min(frame[size_t(b)].pages, e.size);
            });
            const int f = *best;
            const size_t more = e.size - std::min(frame[size_t(f)].pages, e.size);
            if (frame[size_t(f)].pages > e.size) shrink(f, e.size);
            for (int o : idle) {
                if (used + more <= all) break;
                if (o != f) shrink(o, 0);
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
        evict(other);
    }
}

// The next expert that can be read now. extra: nobody has asked for it. Called with the lock.
bool Store::next(int& id, bool& extra) {
    extra = false;
    if (failed) return false;
    if (!first.empty()) {
        id = first.front();
        if (!reserve(id, entry[size_t(id)].pins ? ANYBODY : IDLE)) return false;
        first.pop_front();
        return true;
    }
    while (!later.empty()) {
        id = later.front();
        later.pop_front();
        if (entry[size_t(id)].state != OUT) continue;
        if (reserve(id, IDLE)) return true;
        later.clear();
    }
    while (!filling && filled < usual.size()) {
        id = usual[filled++];
        if (entry[size_t(id)].state != OUT) continue;
        if (reserve(id, NOBODY)) return extra = filling = true;
        filled = usual.size();
    }
    return false;
}

void Store::read() {
    std::unique_lock<std::mutex> g(lock);
    for (;;) {
        int id = -1;
        bool extra = false;
        try {
            work.wait(g, [&] { return stop || next(id, extra); });
        } catch (...) { // no memory
            failed = true;
            done.notify_all();
            continue;
        }
        if (stop) return;
        Entry& e = entry[size_t(id)];
        e.state = COMING;
        uint8_t* p = place(e.frame);
        const ExpertFile& f = files[id];
        const bool known = e.good;
        g.unlock();
        bool ok = true;
        try {
            transfer(file, false, p, (f.bytes + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE), f.at(),
                     "cannot read the weight file");
            ok = known || check(id, p);
        } catch (...) {
            ok = false;
        }
        reads.fetch_add(1, std::memory_order_relaxed);
        moved.fetch_add(f.bytes, std::memory_order_relaxed);
        g.lock();
        if (extra) filling = false;
        if (ok) {
            e.good = true;
            e.state = IN;
        } else
            failed = true;
        done.notify_all();
    }
}
} // namespace zd

extern "C" uint32_t zd_checksum(const void* p, int64_t bytes) {
    return zd::checksum(static_cast<const uint8_t*>(p), size_t(bytes));
}
