// The experts of a large model. A token needs only a few of them in every layer, so they stay in the file, and a buffer
// of fixed size holds those that are used often. The buffer has no holes: the place where the next expert goes moves
// through it in circles, the experts that it meets are either forgotten or moved to the start of the free space.
#pragma once
#include "feed.hpp"
#include "model.hpp"
#include <deque>
#include <list>

namespace zd {
// CRC-32C.
uint32_t checksum(const uint8_t* p, size_t n);

class Store {
public:
    // size: bytes of the buffer. 0: the file is mapped, and offset 0 is at `mapped`. check: is this expert undamaged?
    Store(int fd, const uint8_t* mapped, const ExpertFile* files, int count, size_t size,
          std::function<bool(int, const uint8_t*)> check);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // The pass will take these experts, in this order. urgent false: it may need them later.
    void plan(const int* expert, int count, bool urgent);
    // Are its weights in memory? A hint, it may change.
    bool ready(int e) const { return !buffer.n || entry[size_t(e)].state.load(std::memory_order_relaxed) == IN; }
    // Waits for an expert. Its weights stay where they are until every caller has dropped it.
    const uint8_t* take(int e);
    void drop(int e);
    // Forgets plans of a pass that did not come to its end.
    void clear();

    // So many experts can be in use at the same time.
    int fit() const { return most; }

    size_t bytes() const { return buffer.n; }

    // Experts that were taken, and those that had to be read for it.
    std::atomic<int64_t> uses{0}, reads{0}, moved{0};

    static constexpr int READERS = 3;
    // The smallest useful buffer.
    static size_t least(size_t largest, int inUse) { return size_t(inUse + READERS + 1) * pages(largest) * size_t(PAGE); }

private:
    enum State : uint8_t { OUT, QUEUED, COMING, IN };

    struct Entry {
        std::atomic<State> state{OUT};
        bool good = false; // its checksum was right
        uint8_t credit = 0;
        uint16_t pins = 0, wishes = 0;
        uint32_t at = 0, size = 0; // place in the buffer and size, in pages
    };

    static size_t pages(size_t bytes) { return (bytes + size_t(SPARE) + size_t(PAGE) - 1) / size_t(PAGE); }

    uint8_t* place(const Entry& e) const { return buffer.p + size_t(e.at) * size_t(PAGE); }

    bool reserve(Entry& e, int id, bool force);
    void read();

    int file;
    const uint8_t* base;
    const ExpertFile* files;
    std::vector<Entry> entry;
    std::function<bool(int, const uint8_t*)> check;
    Map buffer;
    int most = 1 << 20;
    std::list<int> order;          // the experts in the buffer by their place
    std::list<int>::iterator next; // the first one after the free space
    uint32_t lo = 0, hi = 0, all = 0; // the free space, size of the buffer
    std::deque<int> first, later;     // what must be read, and what may be useful
    std::mutex lock;
    std::condition_variable work, done, room;
    bool stop = false, failed = false;
    std::vector<std::thread> reader;
};
} // namespace zd
