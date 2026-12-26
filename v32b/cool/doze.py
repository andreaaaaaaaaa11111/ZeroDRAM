"""Puts the new way to wait into a tree: doze.py TREE"""
import sys
from pathlib import Path
class F:
    def __init__(self, p): self.p, self.s = Path(p), Path(p).read_text()
    def ch(self, a, b, n=1):
        assert self.s.count(a) == n, (str(self.p), self.s.count(a), a)
        self.s = self.s.replace(a, b)
        return self
    def end(self): self.p.write_text(self.s)
T = sys.argv[1] + '/src/'
F(T + 'port.hpp').ch("""#pragma once
#include <cstdint>
""", """#pragma once
#include <atomic>
#include <cstdint>
""").ch("""inline void relax() { __asm__ volatile("yield"); }

// Cheap. The length of a tick depends on the computer.
inline uint64_t ticks() {
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}
""", """// Cheap. The length of a tick depends on the computer.
inline uint64_t ticks() {
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
}

// Waits until another core changes a, which was v, or for a moment. The core has nothing to do meanwhile: it draws half a
// watt instead of the four of a loop that looks again and again, and goes on as soon (both measured on an M4).
template <class T> inline void doze(const std::atomic<T>& a, T v) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8);
    T x;
    if constexpr (sizeof(T) == 8)
        __asm__ volatile("ldaxr %0, %1" : "=r"(x) : "Q"(a) : "memory");
    else
        __asm__ volatile("ldaxr %w0, %1" : "=r"(x) : "Q"(a) : "memory");
    if (x == v)
        __asm__ volatile("wfe" : : : "memory");
    else
        __asm__ volatile("clrex");
}

// How long a thread waits like that for others, before it lets the system put it to sleep, which costs more than a moment.
class Moment {
public:
    bool over() {
        const uint64_t t = ticks();
        if (!end) {
            uint64_t second;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(second));
            end = t + second / 1000000 * MICROSECONDS;
        }
        return t >= end;
    }

private:
    static inline const uint64_t MICROSECONDS = getenv("ZD_MOMENT") ? uint64_t(atoi(getenv("ZD_MOMENT"))) : 50;
    uint64_t end = 0;
};
""").ch("""inline void relax() { _mm_pause(); }
""", """template <class T> inline void doze(const std::atomic<T>&, T) { _mm_pause(); }

class Moment {
public:
    bool over() { return ++turns > 20000; }

private:
    int turns = 0;
};
""").ch("#include <cstring>\n", "#include <cstdlib>\n#include <cstring>\n").end()
F(T + 'pool.hpp').ch("""                    int64_t e;
                    int spin = 0;
                    while ((e = epoch.load(std::memory_order_acquire)) == seen) {
                        if (++spin < SPIN)
                            relax();
                        else
                            epoch.wait(seen, std::memory_order_acquire);
                    }
""", """                    int64_t e;
                    for (Moment moment; (e = epoch.load(std::memory_order_acquire)) == seen;) {
                        if (!moment.over())
                            doze(epoch, seen);
                        else
                            epoch.wait(seen, std::memory_order_acquire);
                    }
""").ch("""        for (int v, spin = 0; (v = done.load(std::memory_order_acquire)) != blocks;) {
            if (++spin < SPIN) {
                relax();
                continue;
            }
""", """        Moment moment;
        for (int v; (v = done.load(std::memory_order_acquire)) != blocks;) {
            if (!moment.over()) {
                doze(done, v);
                continue;
            }
""").ch("""    static constexpr int SPIN = 20000;
""", "").ch("// Threads that share the blocks of one job. They spin for a short time after a job, then they sleep.", "// Threads that share the blocks of one job. They wait for a short time after a job, then they sleep.").end()
F(T + 'decoder.hpp').ch("""            for (int spin = 0;; spin++) {
                const int v = due.load(std::memory_order_acquire);
                if (enough(v)) return v;
                if (spin < 4000)
                    relax();
                else
""", """            for (Moment moment;;) {
                const int v = due.load(std::memory_order_acquire);
                if (enough(v)) return v;
                if (!moment.over())
                    doze(due, v);
                else
""").end()
F(T + 'hybrid.hpp').ch("""                for (int spin = 0; !e.ready.load(std::memory_order_acquire);)
                    if (++spin < 5000)
                        relax();
                    else
""", """                for (Moment moment; !e.ready.load(std::memory_order_acquire);)
                    if (!moment.over())
                        doze(e.ready, 0);
                    else
""").end()
