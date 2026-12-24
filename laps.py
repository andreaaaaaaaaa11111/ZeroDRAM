"""Puts stop watches between the steps of a V4 layer: laps.py REPO. Then build, and run bench: the times come at the end."""
import sys
path = sys.argv[1] + '/src/deep.hpp'
s = open(path).read()


def after(old, name, where=1):
    global s
    assert s.count(old) >= 1, old
    s = s.replace(old, old + f'\n        LAP("{name}")', where)


s = s.replace('struct Deep : Decoder {', '''struct Laps {
    std::map<std::string, double> t;
    double last = 0;
    long rows = 0;
    static double tick() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    ~Laps() {
        double all = 0;
        for (auto& [k, v] : t) all += v;
        for (auto& [k, v] : t) std::fprintf(stderr, "%-10s %8.3f ms per row %5.1f%%\\n", k.c_str(), v * 1e3 / double(rows), 100 * v / all);
        std::fprintf(stderr, "%-10s %8.3f ms, %ld rows\\n", "all", all * 1e3 / double(rows), rows);
    }
};
inline Laps laps;
#define LAP(x) { const double t_ = Laps::tick(); laps.t[x] += t_ - laps.last; laps.last = t_; }

struct Deep : Decoder {''', 1)
s = s.replace('#include "decoder.hpp"\n', '#include "decoder.hpp"\n#include <chrono>\n#include <cstdio>\n#include <map>\n#include <string>\n', 1)
s = s.replace('        DeepLayer& f = m.deep[size_t(l)];\n        begin(f, 0);', '''        DeepLayer& f = m.deep[size_t(l)];
        laps.last = Laps::tick();
        laps.rows += l == 0 ? n : 0;
        begin(f, 0);
        LAP("a1 mix")''', 1)
after('''int(wa), false);
        });''', 'a2 a')
after('        foresee(l);', 'a3 foresee')
after('        older(l);', 'a4 vectors')
after('''            return s.row;
        });
        bool all = false;''', 'a5 norm')
s = s.replace('        if (f.ratio == 4) choose_older(l);', '        LAP("a6 b")\n        if (f.ratio == 4) choose_older(l);\n        LAP("a7 choose")', 1)
after('        attend(l);', 'a8 attend')
s = s.replace('        encode(wide, wide,', '        LAP("a9 o")\n        encode(wide, wide,', 1)
s = s.replace('''p * R, D, false);
        });
        join();''', '''p * R, D, false);
        });
        LAP("aa x")
        join();
        LAP("ab join")''', 1)
s = s.replace('        copied = false;\n        float* score', '        copied = false;\n        LAP("e1 mix")\n        float* score', 1)
s = s.replace('        x = y;\n        mixture(', '        x = y;\n        LAP("e2 router")\n        mixture(', 1)
s = s.replace('cannot be read");\n        join();\n    }', 'cannot be read");\n        LAP("e3 experts")\n        join();\n        LAP("e4 join")\n    }', 1)
open(path, 'w').write(s)
print(s.count('LAP('), 'laps')
