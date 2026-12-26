"""fetches.py TREE: after couple.py: how long do the threads wait for one expert?"""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/t/prof')
from edit import edit
T = sys.argv[1]; assert '/prof/' in T
edit(T + '/src/pool.hpp', [('''inline Inner inner;''', '''struct Bars { std::atomic<uint64_t> n[12], t[12]; void add(uint64_t v) { const uint64_t us = v / 1000; int i = 0; while (i < 11 && us >= (10u << i)) i++; n[i]++; t[i] += v; } };
inline Bars bars;
inline Inner inner;''')])
edit(T + '/src/decoder.hpp', [('''inner.add(0, ticks() - t0);''', '''inner.add(0, ticks() - t0); bars.add(ticks() - t0);''')])
edit(T + '/src/hybrid.hpp', [('''        std::fprintf(stderr, "%ld passes''', '''        for (int i = 0; i < 12; i++) if (bars.n[i]) std::fprintf(stderr, "    fetch below %6d us: %7.2f per pass, %6.3f ms per pass\\n", 10 << i, double(bars.n[i]) / double(passes), double(bars.t[i]) / 1e6 / double(passes));
        std::fprintf(stderr, "%ld passes''')])
