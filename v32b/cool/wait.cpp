// How much a thread draws that waits for another one: yield, isb, wfe with the exclusive monitor; and how soon it sees the change.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <libproc.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <algorithm>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static rusage_info_v6 use() { rusage_info_v6 r{}; proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(&r)); return r; }
alignas(128) std::atomic<int64_t> flag{0}, back{0};
alignas(128) std::atomic<bool> stop{false};
static inline uint64_t ticks() { uint64_t t; __asm__ volatile("isb\n mrs %0, cntvct_el0" : "=r"(t)); return t; }
template <int K> static inline void pause(const std::atomic<int64_t>& a, int64_t v) {
    if (K == 0) __asm__ volatile("yield");
    else if (K == 1) __asm__ volatile("isb");
    else {
        int64_t x;
        __asm__ volatile("ldaxr %0, [%1]" : "=&r"(x) : "r"(&a) : "memory");
        if (x == v) __asm__ volatile("wfe"); else __asm__ volatile("clrex");
    }
}
template <int K> void test(const char* name, qos_class_t q) {
    flag = back = 0; stop = false;
    std::vector<uint64_t> seen;
    uint64_t turns = 0;
    std::thread w([&] {
        pthread_set_qos_class_self_np(q, 0);
        int64_t last = 0;
        for (;;) {
            int64_t e;
            while ((e = flag.load(std::memory_order_acquire)) == last) { pause<K>(flag, last); turns++; }
            const uint64_t t = ticks();
            last = e;
            if (stop) return;
            back.store(int64_t(t), std::memory_order_release);
        }
    });
    usleep(50000);
    auto a = use(); double t0 = now();
    const uint64_t n0 = turns;
    usleep(700000); // only waiting
    auto b = use(); double t1 = now();
    const uint64_t n1 = turns;
    for (int i = 0; i < 400; i++) { // how late
        usleep(200);
        back = 0;
        const uint64_t t = ticks();
        flag.fetch_add(1);
        int64_t x; while (!(x = back.load(std::memory_order_acquire))) __asm__ volatile("yield");
        seen.push_back(uint64_t(x) - t);
    }
    stop = true; flag.fetch_add(1); w.join();
    std::sort(seen.begin(), seen.end());
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    printf("%-6s %.2f W, %.1f M cycles/s, %.0f thousand turns/s | sees a change after %.0f ns (median), %.0f ns (90 %%)\n", name, double(b.ri_energy_nj - a.ri_energy_nj) / 1e9 / (t1 - t0), double(b.ri_cycles - a.ri_cycles) / 1e6 / (t1 - t0),
        double(n1 - n0) / 1e3 / (t1 - t0), 1e9 * double(seen[200]) / double(f), 1e9 * double(seen[360]) / double(f));
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    for (auto q : {QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_DEFAULT, QOS_CLASS_UTILITY}) {
        printf("class 0x%x\n", q);
        test<0>("yield", q); test<1>("isb", q); test<2>("wfe", q);
    }
}
