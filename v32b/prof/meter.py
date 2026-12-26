"""meter.py TREE: after instrument.py: how busy are the threads in every phase?"""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/t/prof')
from edit import edit
T = sys.argv[1]; assert '/prof/' in T
edit(T + '/src/pool.hpp', [
('''namespace zd {
class Pool {''', '''namespace zd {
struct Meter { // regions: wall time, sum of the busy times of all threads, until the first and the last thread came
    int phase = 0;
    std::atomic<uint64_t> wall[48], busy[48], count[48], late[48];
};
inline Meter meter;
class Pool {'''),
('''        drain(0);
        for (int v, spin = 0;''', '''        const uint64_t begun = ticks(); const int phase = meter.phase;
        drain(0);
        const uint64_t own4 = ticks();
        struct End { uint64_t b, o; int p; ~End() { meter.wall[p] += ticks() - b; meter.late[p] += ticks() - o; meter.count[p]++; } } end4{begun, own4, phase};
        for (int v, spin = 0;'''),
('''        o.last = pack(first >> 56, float(ticks() - start) / float(count));
''', '''        const uint64_t spent = ticks() - start; meter.busy[meter.phase] += spent;
        o.last = pack(first >> 56, float(spent) / float(count));
'''),
])
edit(T + '/src/hybrid.hpp', [
('''        t[i] += n - last;
        last = n;
''', '''        t[i] += n - last;
        last = n;
        meter.phase = i + 1;
'''),
('''            if (t[i])
                std::fprintf(stderr, "%-11s %6.2f ms %5.1f %%\\n", name[i] ? name[i] : "?", double(t[i]) / 24e3 / double(passes),
                             100. * double(t[i]) / all);
''', '''            if (t[i]) {
                const double n = 1e6 * double(passes);
                std::fprintf(stderr, "%-11s %6.2f ms %5.1f %% | %4.1f regions, %5.2f ms in them, threads busy %4.1f of 8, caller waits %4.2f ms\\n",
                             name[i] ? name[i] : "?", double(t[i]) / n, 100. * double(t[i]) / all, double(meter.count[i]) / double(passes),
                             double(meter.wall[i]) / n, meter.wall[i] ? double(meter.busy[i]) / double(meter.wall[i]) : 0., double(meter.late[i]) / n);
            }
'''),
('''passes, all / 24e3 / double(passes));''', '''passes, all / 1e6 / double(passes));'''),
])
s = open(T + '/src/hybrid.hpp').read()
# the phase of a gate is set by its base
s = s.replace('        laps.base = 3;\n        gate', '        laps.base = 3; meter.phase = 3;\n        gate').replace('        laps.base = 15;\n', '        laps.base = 15; meter.phase = 15;\n').replace('        laps.base = 27;\n', '        laps.base = 27; meter.phase = 27;\n')
s = s.replace('        laps.lap(f.looks ? 9 : 10);\n', '        laps.lap(f.looks ? 9 : 10); meter.phase = 11;\n').replace('        multiply(f.m[3], a, wa);\n        laps.lap(8);\n', '        multiply(f.m[3], a, wa);\n        laps.lap(8); meter.phase = f.looks ? 9 : 10;\n')
s = s.replace('laps.lap(14);\n', 'laps.lap(14); meter.phase = 1;\n', 1)
open(T + '/src/hybrid.hpp', 'w').write(s)
