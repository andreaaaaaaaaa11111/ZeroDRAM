// Threads that share the blocks of one job. They spin for a short time after a job, then they sleep.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
namespace zd {
inline void relax() { __asm__ volatile("yield"); }

class Pool {
public:
    explicit Pool(int n) {
        for (int i = 1; i < n; i++)
            workers.emplace_back([this, i] {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
                int64_t seen = 0;
                for (;;) {
                    int64_t e;
                    int spin = 0;
                    while ((e = epoch.load(std::memory_order_acquire)) == seen) {
                        if (++spin < 20000)
                            relax();
                        else
                            epoch.wait(seen, std::memory_order_acquire);
                    }
                    seen = e;
                    if (stop) return;
                    if (i >= int(e & 255)) continue; // not invited: the caller does not wait for this thread
                    drain(i);
                    if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) left.notify_one();
                }
            });
    }

    ~Pool() {
        stop = true;
        epoch.fetch_add(256, std::memory_order_release);
        epoch.notify_all();
        for (auto& w : workers) w.join();
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int size() const { return int(workers.size()) + 1; }

    // f(block, thread) must not throw. Blocks are independent. Every call is a full barrier for the invited threads.
    void run(int blocks, const std::function<void(int, int)>& f, int limit = 255) {
        const int n = std::min({blocks, limit, size()});
        if (n < 2) {
            for (int b = 0; b < blocks; b++) f(b, 0);
            return;
        }
        job = &f;
        total = blocks;
        next.store(0, std::memory_order_relaxed);
        left.store(n - 1, std::memory_order_relaxed);
        // The number of the run and the number of its threads in one word.
        epoch.store((((epoch.load(std::memory_order_relaxed) >> 8) + 1) << 8) | n, std::memory_order_release);
        epoch.notify_all();
        drain(0);
        for (int v, spin = 0; (v = left.load(std::memory_order_acquire)) != 0;) {
            if (++spin > 20000)
                left.wait(v, std::memory_order_acquire);
            else
                relax();
        }
    }

private:
    void drain(int id) {
        for (int b; (b = next.fetch_add(1, std::memory_order_relaxed)) < total;) (*job)(b, id);
    }

    std::vector<std::thread> workers;
    const std::function<void(int, int)>* job = nullptr;
    int total = 0;
    alignas(128) std::atomic<int> next{0};
    alignas(128) std::atomic<int> left{0};
    alignas(128) std::atomic<int64_t> epoch{0};
    std::atomic<bool> stop{false};
};
} // namespace zd
