"""couple.py TREE: after meter.py: what do the threads do while the experts are computed?"""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/t/prof')
from edit import edit
T = sys.argv[1]; assert '/prof/' in T
edit(T + '/src/pool.hpp', [('''inline Meter meter;''', '''inline Meter meter;
struct Inner { std::atomic<uint64_t> t[8]; std::atomic<uint64_t> n[8]; void add(int i, uint64_t v) { t[i] += v; n[i]++; } };
inline Inner inner; // 0 fetch 1 wait for weights 2 first step 3 encode 4 wait for the first step 5 second step''')])
edit(T + '/src/decoder.hpp', [
('''                    if (!y.taken.exchange(1, std::memory_order_acq_rel)) {
                        fetch(j);
''', '''                    const uint64_t t0 = ticks();
                    if (!y.taken.exchange(1, std::memory_order_acq_rel)) {
                        fetch(j); inner.add(0, ticks() - t0);
'''),
('''                        while (!(at = y.at.load(std::memory_order_acquire))) y.at.wait(nullptr, std::memory_order_acquire);
''', '''                        { while (!(at = y.at.load(std::memory_order_acquire))) y.at.wait(nullptr, std::memory_order_acquire); inner.add(1, ticks() - t0); }
'''),
('''                const bool good = at != &none;
                const int c = j.count;
''', '''                const bool good = at != &none;
                const int c = j.count; const uint64_t t1 = ticks();
'''),
('''                    if (y.left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
''', '''                    const uint64_t t2 = ticks(); inner.add(2, t2 - t1);
                    if (y.left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
'''),
('''                    y.left.store(-1, std::memory_order_release);
''', '''                    inner.add(3, ticks() - t2);
                    y.left.store(-1, std::memory_order_release);
'''),
('''y.left.wait(v, std::memory_order_acquire);
''', '''y.left.wait(v, std::memory_order_acquire);
                const uint64_t t3 = ticks(); inner.add(4, t3 - t1);
'''),
('''                if (y.ends.fetch_sub(1, std::memory_order_acq_rel) == 1 && good) m.store->drop(j.expert);
''', '''                inner.add(5, ticks() - t3);
                if (y.ends.fetch_sub(1, std::memory_order_acq_rel) == 1 && good) m.store->drop(j.expert);
'''),
])
edit(T + '/src/hybrid.hpp', [('''        std::fprintf(stderr, "%ld passes''', '''        const char* what[6] = {"fetch", "wait for weights", "first step", "encode", "wait for the first step", "second step"};
        for (int i = 0; i < 6; i++) std::fprintf(stderr, "    %-24s %6.2f ms of all threads per pass, %6.1f times, %6.1f us each\\n", what[i], double(inner.t[i]) / 1e6 / double(passes), double(inner.n[i]) / double(passes), double(inner.t[i]) / 1e3 / double(inner.n[i]));
        std::fprintf(stderr, "%ld passes''')])
