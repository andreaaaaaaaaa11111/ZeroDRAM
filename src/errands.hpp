// Many small pieces of the file that will be needed soon. They lie far apart, and a disk answers many such questions at the
// same time nearly as fast as one. So a few threads of their own ask for them while the pass computes something else. Whoever
// needs the pieces helps with those that are left.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "power.hpp"

namespace zd {
class Errands {
public:
    // fetch(number, to): copies a piece of `size` bytes. It may throw.
    Errands(size_t bytes, std::function<void(int64_t, uint8_t*)> f) : size(bytes), fetch(std::move(f)) {}

    ~Errands() {
        {
            std::lock_guard<std::mutex> g(lock);
            stop = true;
            next = piece.size();
        }
        work.notify_all();
        for (auto& t : thread) t.join();
    }

    Errands(const Errands&) = delete;
    Errands& operator=(const Errands&) = delete;

    // These are wanted from now on, instead of the ones before.
    void want(const std::vector<int64_t>& p) {
        {
            std::unique_lock<std::mutex> g(lock);
            next = piece.size();
            done.wait(g, [&] { return !busy; });
            piece = p;
            room.resize(piece.size() * size);
            next = 0;
            failed = false;
            while (thread.size() < THREADS) thread.emplace_back([this] { run(); });
        }
        work.notify_all();
    }

    // Are the first ones these?
    bool wanted(const std::vector<int64_t>& p) const {
        return p.size() <= piece.size() && std::equal(p.begin(), p.end(), piece.begin());
    }

    // Fetches some of those that nobody has taken yet. False: there are none.
    bool help() {
        std::unique_lock<std::mutex> g(lock);
        return some(g);
    }

    // Waits for the last ones. False: one could not be read.
    bool wait() {
        std::unique_lock<std::mutex> g(lock);
        done.wait(g, [&] { return !busy && next == piece.size(); });
        return !failed;
    }

    const uint8_t* at(size_t i) const { return room.data() + i * size; }

private:
    static constexpr size_t THREADS = 12, STEP = 4;
    const size_t size;
    const std::function<void(int64_t, uint8_t*)> fetch;
    std::vector<int64_t> piece;
    std::vector<uint8_t> room;
    size_t next = 0, busy = 0; // busy: threads that fetch something
    bool failed = false, stop = false;
    std::mutex lock;
    std::condition_variable work, done;
    std::vector<std::thread> thread;

    bool some(std::unique_lock<std::mutex>& g) {
        if (next == piece.size()) return false;
        const size_t from = next, to = std::min(from + STEP, piece.size());
        next = to;
        busy++;
        g.unlock();
        bool good = true;
        try {
            for (size_t i = from; i < to; i++) fetch(piece[i], room.data() + i * size);
        } catch (...) { good = false; }
        g.lock();
        failed |= !good;
        if (!--busy) done.notify_all();
        return true;
    }

    void run() {
        std::unique_lock<std::mutex> g(lock);
        for (;;) {
            work.wait(g, [&] { return stop || next < piece.size(); });
            if (stop) return;
            Power::follow();
            some(g);
        }
    }
};
} // namespace zd
