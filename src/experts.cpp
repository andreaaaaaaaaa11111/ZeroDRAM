// See experts.hpp.
#include "experts.hpp"
#include <arm_acle.h>
#include <cstring>

namespace zd {
#if defined(__clang__)
#define CRC __attribute__((target("crc")))
#else
#define CRC __attribute__((target("+crc")))
#endif

CRC uint32_t checksum(const uint8_t* p, size_t n) {
    uint32_t c = ~0u;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = __crc32cd(c, v);
    }
    for (; n; n--) c = __crc32cb(c, *p++);
    return ~c;
}

Store::Store(int fd, const uint8_t* mapped, const ExpertFile* f, int count, size_t size,
             std::function<bool(int, const uint8_t*)> test)
    : file(fd), base(mapped), files(f), entry(size_t(count)), check(std::move(test)), next(order.end()) {
    if (!size) return;
    size_t largest = 0;
    for (int i = 0; i < count; i++) {
        entry[size_t(i)].size = uint32_t(pages(files[i].bytes));
        largest = std::max(largest, size_t(entry[size_t(i)].size));
    }
    buffer = Map(size / size_t(PAGE) * size_t(PAGE));
    all = hi = uint32_t(buffer.n / size_t(PAGE));
    most = int(size_t(all) / largest) - READERS - 1;
    need(most >= 1, "the memory limit is too small for the experts");
    for (int i = 0; i < READERS; i++) reader.emplace_back([this] { read(); });
}

Store::~Store() {
    {
        std::lock_guard<std::mutex> g(lock);
        stop = true;
    }
    work.notify_all();
    room.notify_all();
    for (auto& t : reader) t.join();
    if (file >= 0) close(file);
}

void Store::plan(const int* expert, int count, bool urgent) {
    if (!buffer.n) {
        for (int i = 0; i < count; i++)
            if (const ExpertFile& f = files[expert[i]]; !entry[size_t(expert[i])].good)
                madvise(const_cast<uint8_t*>(base) + f.at, f.bytes, MADV_WILLNEED);
        return;
    }
    bool some = false;
    {
        std::lock_guard<std::mutex> g(lock);
        if (!urgent) later.clear();
        for (int i = 0; i < count; i++) {
            Entry& e = entry[size_t(expert[i])];
            if (urgent) e.wishes++;
            if (e.state != OUT) continue;
            if (urgent) {
                e.state = QUEUED;
                first.push_back(expert[i]);
            } else
                later.push_back(expert[i]);
            some = true;
        }
    }
    if (some) work.notify_all();
}

const uint8_t* Store::take(int id) {
    Entry& e = entry[size_t(id)];
    uses.fetch_add(1, std::memory_order_relaxed);
    if (!buffer.n) {
        const uint8_t* p = base + files[id].at;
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
        reads.fetch_add(1, std::memory_order_relaxed);
        if (e.state == OUT) {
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
    e.credit = uint8_t(std::min(e.credit + 1, 3));
    return place(e);
}

void Store::drop(int id) {
    if (!buffer.n) return;
    bool some;
    {
        std::lock_guard<std::mutex> g(lock);
        Entry& e = entry[size_t(id)];
        if (e.wishes) e.wishes--;
        some = !--e.pins;
    }
    if (some) room.notify_all();
}

void Store::clear() {
    if (!buffer.n) return;
    std::lock_guard<std::mutex> g(lock);
    for (int id : first) entry[size_t(id)].state = OUT;
    first.clear();
    later.clear();
    for (auto& e : entry) e.wishes = 0;
}

// Finds room for an expert. Called with the lock. force: also takes the place of experts that the pass will need.
bool Store::reserve(Entry& e, int id, bool force) {
    for (int laps = 0; laps < 5;) {
        if (next != order.end())
            hi = entry[size_t(*next)].at;
        else
            hi = all;
        if (hi - lo >= e.size) {
            e.at = lo;
            lo += e.size;
            order.insert(next, id);
            return true;
        }
        if (next == order.end()) {
            lo = 0;
            next = order.begin();
            laps++;
            continue;
        }
        Entry& x = entry[size_t(*next)];
        if (x.pins || x.state != IN) { // it cannot move
            lo = x.at + x.size;
            ++next;
        } else if (x.credit || (x.wishes && !(force && laps > 3))) {
            if (x.credit) x.credit--;
            if (lo != x.at) {
                std::memmove(buffer.p + size_t(lo) * size_t(PAGE), place(x), size_t(x.size) * size_t(PAGE));
                x.at = lo;
                moved.fetch_add(1, std::memory_order_relaxed);
            }
            lo += x.size;
            ++next;
        } else {
            x.state = OUT;
            next = order.erase(next);
        }
    }
    return false;
}

void Store::read() {
    std::unique_lock<std::mutex> g(lock);
    for (;;) {
        work.wait(g, [&] { return stop || (!failed && (!first.empty() || !later.empty())); });
        if (stop) return;
        const bool urgent = !first.empty();
        auto& from = urgent ? first : later;
        const int id = from.front();
        from.pop_front();
        Entry& e = entry[size_t(id)];
        if (!urgent && e.state != OUT) continue;
        e.state = COMING;
        bool got;
        while (!(got = reserve(e, id, urgent)) && urgent && !stop) room.wait(g);
        if (stop) return;
        if (!got) {
            e.state = OUT;
            continue;
        }
        uint8_t* p = place(e);
        const ExpertFile& f = files[id];
        const bool known = e.good;
        g.unlock();
        bool ok = true;
        try {
            transfer(file, false, p, (f.bytes + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE), f.at,
                     "cannot read the weight file");
            ok = known || check(id, p);
        } catch (...) {
            ok = false;
        }
        g.lock();
        if (ok) {
            e.good = true;
            e.credit = 1;
            e.state = IN;
        } else {
            failed = true;
            room.notify_all();
        }
        done.notify_all();
    }
}
} // namespace zd

extern "C" uint32_t zd_checksum(const void* p, int64_t bytes) {
    return zd::checksum(static_cast<const uint8_t*>(p), size_t(bytes));
}
