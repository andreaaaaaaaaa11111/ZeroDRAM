"""instrument.py TREE: puts timers into a copy of the engine (Qwen 4, passes of one token). Never for the real tree."""
import sys
p = sys.argv[1] + '/src/hybrid.hpp'
assert '/prof/' in p
s = open(p).read()


def edit(pairs):
    global s
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)


edit([('''namespace zd {
namespace {
// What is left''', '''#include <cstdio>
namespace zd {
namespace {
struct Laps {
    uint64_t t[40] = {}, last = 0;
    long passes = 0;
    const char* name[40] = {"start",   "lexical", "foresee",   "g0 norm",   "g0 down",  "g0 mid",  "g0 up",
                            "g0 mix",  "m3",      "remember",  "recurrence", "attend",  "enc4",    "m4",
                            "join0",   "g1 norm", "g1 down",   "g1 mid",    "g1 up",    "g1 mix",  "notice",
                            "router",  "learn",   "choose",    "mixture",   "sure+join", "tail mix", "tail norm",
                            "tail down", "tail mid", "tail up"};
    int base = 3;
    bool on = false;
    void lap(int i) {
        if (!on) return;
        const uint64_t n = ticks();
        t[i] += n - last;
        last = n;
    }
    ~Laps() {
        if (!passes) return;
        double all = 0;
        for (int i = 0; i < 40; i++) all += double(t[i]);
        std::fprintf(stderr, "%ld passes, %.2f ms each\\n", passes, all / 24e3 / double(passes));
        for (int i = 0; i < 40; i++)
            if (t[i])
                std::fprintf(stderr, "%-11s %6.2f ms %5.1f %%\\n", name[i] ? name[i] : "?", double(t[i]) / 24e3 / double(passes),
                             100. * double(t[i]) / all);
    }
};
static Laps laps;

// What is left''')])
edit([
    ('''            return first(r);
        });
        multiply(down, a, wa);
''', '''            return first(r);
        });
        laps.lap(laps.base);
        multiply(down, a, wa);
        laps.lap(laps.base + 1);
'''),
    ('''        multiply(up, a, wa);
    }''', '''        laps.lap(laps.base + 2);
        multiply(up, a, wa);
        laps.lap(laps.base + 3);
    }'''),
    ('''        gate(f.gate[1], f.m[5], f.m[6], true);
        notice(l);
''', '''        laps.base = 15;
        gate(f.gate[1], f.m[5], f.m[6], true);
        laps.lap(19);
        notice(l);
        laps.lap(20);
'''),
    ('''        multiply(f.m[7], b, wb);
        if (foretold) m.foresight.learn(l, second(n - 1));
''', '''        multiply(f.m[7], b, wb);
        laps.lap(21);
        if (foretold) m.foresight.learn(l, second(n - 1));
        laps.lap(22);
'''),
    ('''        x = y;
        mixture(l, E + 1, pick, share, reinterpret_cast<uint8_t*>(share + n * T));
        m.store->sure(!broken);
        join();
''', '''        x = y;
        laps.lap(23);
        mixture(l, E + 1, pick, share, reinterpret_cast<uint8_t*>(share + n * T));
        laps.lap(24);
        m.store->sure(!broken);
        join();
        laps.lap(25);
'''),
    ('''        if (f.m[0].t.panels) lexical(f);
        foresee(l);
        gate(f.gate[0], f.m[1], f.m[2], false);
        multiply(f.m[3], a, wa);
        if (f.looks)
            remember(l);
        else
            recurrence(l);
        if (last) results();
        if (!n) return;
        if (f.looks) attend(l);
''', '''        if (f.m[0].t.panels) lexical(f);
        laps.lap(1);
        foresee(l);
        laps.lap(2);
        laps.base = 3;
        gate(f.gate[0], f.m[1], f.m[2], false);
        laps.lap(7);
        multiply(f.m[3], a, wa);
        laps.lap(8);
        if (f.looks)
            remember(l);
        else
            recurrence(l);
        laps.lap(f.looks ? 9 : 10);
        if (last) results();
        if (!n) return;
        if (f.looks) attend(l);
        laps.lap(11);
'''),
    ('''        multiply(f.m[4], y, size_t(D));
        join();
''', '''        laps.lap(12);
        multiply(f.m[4], y, size_t(D));
        laps.lap(13);
        join();
        laps.lap(14);
'''),
    ('''        const int L = int(m.h.layers);
        if (m.feed) m.feed->start(0);
''', '''        const int L = int(m.h.layers);
        laps.on = n == 1;
        laps.last = ticks();
        laps.passes += n == 1;
        if (m.feed) m.feed->start(0);
'''),
    ('''        for (int l = 0; l < L; l++) {
            need(!(cancel''', '''        laps.lap(0);
        for (int l = 0; l < L; l++) {
            need(!(cancel'''),
    ('''        look(m.tail.g, m.tail.m[0], m.tail.m[1], false);
''', '''        laps.base = 27;
        look(m.tail.g, m.tail.m[0], m.tail.m[1], false);
'''),
    ('''mix(r, m.at<float>(m.h.norm), nullptr, line[size_t(r)].hidden); });
''', '''mix(r, m.at<float>(m.h.norm), nullptr, line[size_t(r)].hidden); });
        laps.lap(26);
'''),
])
open(p, 'w').write(s)
