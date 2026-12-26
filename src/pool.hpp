// Threads that share the blocks of one job. They spin for a short time after a job, then they sleep.
//
// The caller waits for blocks, not for threads: one that comes late, because another program has its core, costs
// nothing. The cores of a computer can differ in speed. Every thread compares its time for a block with that of the
// caller, and a slow one leaves the last blocks of a job to the others, which would have to wait for it.
#pragma once
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>
#include "port.hpp"
#include "power.hpp"
namespace zd {
class Pool {
public:
    explicit Pool(int n) : own(size_t(n)) {
        for (int i = 1; i < n; i++)
            workers.emplace_back([this, i] {
                int64_t seen = 0;
                for (;;) {
                    int64_t e;
                    int spin = 0;
                    while ((e = epoch.load(std::memory_order_acquire)) == seen) {
                        if (++spin < SPIN)
                            relax();
                        else
                            epoch.wait(seen, std::memory_order_acquire);
                    }
                    seen = e;
                    if (stop) return;
                    Power::follow();
                    judge(own[size_t(i)]);
                    drain(i);
                }
            });
    }

    ~Pool() {
        stop = true;
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        for (auto& w : workers) w.join();
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int size() const { return int(own.size()); }

    // f(block, thread) must not throw. Blocks are independent. All of them are done when this returns. One caller at a
    // time. small: they are done sooner than the next one is found, and those that follow each other read the same part of the
    // memory. So a thread takes half of its share of those that are left in one go.
    void run(int blocks, const std::function<void(int, int)>& f, bool small = false) {
        if (blocks < 2 || workers.empty()) {
            for (int b = 0; b < blocks; b++) f(b, 0);
            return;
        }
        const int64_t e = epoch.load(std::memory_order_relaxed) + 1;
        job = &f;
        several.store(small, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        ticket.store(uint64_t(e) << 56 | uint64_t(blocks) << 28, std::memory_order_release);
        epoch.store(e, std::memory_order_release);
        epoch.notify_all();
        drain(0);
        for (int v, spin = 0; (v = done.load(std::memory_order_acquire)) != blocks;) {
            if (++spin < SPIN) {
                relax();
                continue;
            }
            tired = true;
            if ((v = done.load()) != blocks) done.wait(v);
            tired = false;
        }
        pace.store(own[0].last, std::memory_order_relaxed);
    }

private:
    static constexpr int SPIN = 20000;
    static constexpr float SLOW = 1.35f, SHARE = .7f; // both measured

    // The time for a block in the last job of a thread, with the number of that job (its last 8 bits), in one word.
    static uint64_t pack(uint64_t number, float time) { return number << 32 | std::bit_cast<uint32_t>(time); }

    struct alignas(128) Own {
        uint64_t last = 0;
        float ratio = 1; // time for a block, against that of the caller
        bool slow = false;
        int leave = 0; // so many blocks at the end of a job are for the others
    };

    static int left(uint64_t t) { return int(t >> 28 & 0xfffffff) - int(t & 0xfffffff); }

    void judge(Own& o) {
        const uint64_t p = pace.load(std::memory_order_relaxed);
        const float mine = std::bit_cast<float>(uint32_t(o.last)), other = std::bit_cast<float>(uint32_t(p));
        if (p >> 32 == o.last >> 32 && mine > 0 && other > 0) {
            o.ratio += .2f * (std::min(mine / other, 8.f) - o.ratio);
            if (const bool now = o.ratio > SLOW; now != o.slow) {
                o.slow = now;
                slows.fetch_add(now ? 1 : -1, std::memory_order_relaxed);
            }
        }
        o.last = 0;
        o.leave = o.slow ? int(SHARE * o.ratio * float(size() - slows.load(std::memory_order_relaxed))) : 0;
    }

    // Who takes a block belongs to its job until the block is counted, even if it was looking for an older job.
    void drain(int id) {
        Own& o = own[size_t(id)];
        uint64_t first = 0, start = 0;
        int count = 0;
        const float share = several.load(std::memory_order_relaxed) ? .5f / (float(size()) * o.ratio) : 0;
        for (;;) {
            int want = 1;
            if (o.leave || share > 0) {
                const int rest = left(ticket.load(std::memory_order_relaxed)) - o.leave;
                if (rest <= 0) break;
                want = std::max(1, std::min(rest, int(share * float(rest))));
            }
            const uint64_t t = ticket.fetch_add(uint64_t(want), std::memory_order_acquire);
            const int have = std::min(want, left(t));
            if (have <= 0) break;
            if (!count) {
                first = t;
                start = ticks();
            }
            for (int i = 0; i < have; i++) (*job)(int(t & 0xfffffff) + i, id);
            count += have;
        }
        if (!count) return;
        o.last = pack(first >> 56, float(ticks() - start) / float(count));
        if (done.fetch_add(count) + count == int(first >> 28 & 0xfffffff) && tired) done.notify_one();
    }

    std::vector<Own> own;
    const std::function<void(int, int)>* job = nullptr;
    std::atomic<uint64_t> pace{0};                // Own::last of the caller
    alignas(128) std::atomic<uint64_t> ticket{0}; // number of the job, its blocks, the next block: 8, 28 and 28 bits
    alignas(128) std::atomic<int> done{0};        // blocks
    std::atomic<bool> tired{false};               // the caller sleeps
    std::atomic<bool> several{false};             // the blocks of the job are small
    alignas(128) std::atomic<int64_t> epoch{0};   // number of the job
    alignas(128) std::atomic<int> slows{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers; // after everything that they use
};
} // namespace zd
