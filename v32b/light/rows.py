import re, numpy as np, io, contextlib, sys
sys.path.insert(0, '.')
from alloc import BITS, SIZE, HARM
z = np.load('curves4.npz')
bits, r = z['bits'], z['r']
size, harm = r[:, 1:, 1] / r[:, :1, 1], r[:, 1:, 2]
edges = [0, .75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5, 9]
f = lambda v, p: '{' + ', '.join((p % x).lstrip('0') + 'f' for x in v) + '}'
g = lambda b, s, h: '    {%s, %s,\n     %s},\n' % (('%.2f' % b).lstrip('0') + 'f', f(s, '%.3f'), f(h, '%.3f' if max(h) < 10 else '%.2f'))
a = ''.join(g(b, s, h) for b, s, h in zip(BITS, SIZE, HARM))
d = ''
for lo, hi in zip(edges, edges[1:]):
    m = (bits >= lo) & (bits < hi)
    d += g(bits[m].mean(), size[m].mean(0), harm[m].mean(0))
new = '''// Bits of a weight of an expert, and what every step after the first makes of its size and does to its weights: the mean square
// of the changes, in squares of half the distance between two numbers.
struct Effect {
    float bits, size[STEPS - 1], harm[STEPS - 1];
};

// Measured with 400 experts of Qwen4 35B.
constexpr Effect USUAL[] = {
''' + a + '''};

// With 330 of DeepSeek V4 Flash. The sizes are those of packed experts, compared with packed ones.
constexpr Effect DEEP[] = {
''' + d + '''};

// Between the lines of a table.
float effect(std::span<const Effect> t, float bits, int step, bool size) {
    size_t i = 0;
    while (i + 2 < t.size() && bits > t[i + 1].bits) i++;
    const auto v = [&](const Effect& e) { return (size ? e.size : e.harm)[step - 1]; };
    return std::lerp(v(t[i]), v(t[i + 1]), std::clamp((bits - t[i].bits) / (t[i + 1].bits - t[i].bits), 0.f, 1.f));
}
'''
p = '/private/tmp/claude-501/s/054643510231/scratchpad/big/card/src/slim.cpp'
s = open(p).read()
i = s.index('\nint64_t up(int64_t n)')
j = s.rindex('struct Effect', 0, i)
k = s.rindex('\n\n', 0, j) + 2
print(s[k:j])
s = s[:k] + new + s[i:]
open(p, 'w').write(s)
