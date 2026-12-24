import sys
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/big/page')
from sub import sub
T = S + '/big/try2/src/'
sub(T + 'pool.hpp', ('namespace zd {\nclass Pool {', '''#include <chrono>
#include <cstdio>
namespace zd {
struct Prof {
    std::atomic<int64_t> v[16] = {};
    const char* name[16] = {"foresee", "input", "in", "enter", "attend", "encode", "out", "input2", "router", "mixture", "f fetch", "f chunk", "f turn", "f add", "f idle", ""};
    static int64_t now() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
    void add(int i, int64_t from) { v[i] += now() - from; }
    void show() {
        for (int i = 0; i < 16; i++) { if (v[i]) fprintf(stderr, "%s %.0f ms | ", name[i], double(v[i]) / 1e6); v[i] = 0; }
        fprintf(stderr, "\\n");
    }
};
inline Prof prof;
class Pool {'''))
sub(T + 'decoder.hpp',
('            if (l) foresee(l);\n            input(l, false);\n', '            int64_t t0 = Prof::now();\n            if (l) foresee(l);\n            prof.add(0, t0), t0 = Prof::now();\n            input(l, false);\n            prof.add(1, t0), t0 = Prof::now();\n'),
('            if (!l) foresee(l); // its rows have come from the token table just now\n', '            prof.add(2, t0), t0 = Prof::now();\n            if (!l) foresee(l); // its rows have come from the token table just now\n'),
('            attend(l, spill);\n', '            prof.add(3, t0), t0 = Prof::now();\n            attend(l, spill);\n            prof.add(4, t0), t0 = Prof::now();\n'),
('            product(f.m[1], 1, [&](int p, Arena& a, int r, int c) {\n                times(f.m[1], p, a, r, c, f.so, f.so, x + size_t(r) * size_t(D) + p * R, D, true);\n            });\n            copied = plain;\n            input(l, true);\n            copied = false;\n',
 '            prof.add(5, t0), t0 = Prof::now();\n            product(f.m[1], 1, [&](int p, Arena& a, int r, int c) {\n                times(f.m[1], p, a, r, c, f.so, f.so, x + size_t(r) * size_t(D) + p * R, D, true);\n            });\n            prof.add(6, t0), t0 = Prof::now();\n            copied = plain;\n            input(l, true);\n            copied = false;\n            prof.add(7, t0), t0 = Prof::now();\n'),
('        mixture(l, E, pick, share, more);\n    }\n\n    // Adds', '        prof.add(8, t0), t0 = Prof::now();\n        mixture(l, E, pick, share, more);\n        prof.add(9, t0);\n    }\n\n    // Adds'),
('        const int E = int(m.h.experts), K = int(m.h.top);\n        float* score = reinterpret_cast<float*>(extra);\n        int* pick = reinterpret_cast<int*>(score + size_t(n) * size_t(E));', '        int64_t t0 = Prof::now();\n        const int E = int(m.h.experts), K = int(m.h.top);\n        float* score = reinterpret_cast<float*>(extra);\n        int* pick = reinterpret_cast<int*>(score + size_t(n) * size_t(E));'),
('            const uint8_t* p = broken ? nullptr : ask(j.expert, t.at);\n', '            int64_t t0 = Prof::now();\n            const uint8_t* p = broken ? nullptr : ask(j.expert, t.at);\n            prof.add(10, t0), t0 = Prof::now();\n'),
('            // Not their turn: they are put aside as soon as there is room.\n', '            prof.add(11, t0), t0 = Prof::now();\n            // Not their turn: they are put aside as soon as there is room.\n'),
('            __atomic_store_n(&stage[size_t(i)], p ? READY : FAILED, __ATOMIC_SEQ_CST);\n            drain();\n', '            prof.add(12, t0), t0 = Prof::now();\n            __atomic_store_n(&stage[size_t(i)], p ? READY : FAILED, __ATOMIC_SEQ_CST);\n            drain();\n            prof.add(13, t0), t0 = Prof::now();\n'),
('            if (t.from == a.sent) patient([&](int v) { return v > i; });\n', '            if (t.from == a.sent) patient([&](int v) { return v > i; });\n            prof.add(14, t0);\n'),
('        for (int r = 0; r < n; r++)\n            if (float* o = line[size_t(r)].hidden) {', '        if (n > 1000) prof.show();\n        for (int r = 0; r < n; r++)\n            if (float* o = line[size_t(r)].hidden) {'),
)
