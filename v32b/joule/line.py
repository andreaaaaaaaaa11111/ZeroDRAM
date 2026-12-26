"""line.py LOG SKIP: where the time of a token goes, from the time log (kinds: 2 layer begins, 7 plan, 3 needed and absent, 4 layer ends, 5/6 read begins/ends, 8 pages given back)."""
import sys, struct, numpy as np
raw = open(sys.argv[1], 'rb').read(); skip = int(sys.argv[2]); i = 0; ev = []
while i + 24 <= len(raw):
    k, a, b, n = struct.unpack_from('<4i', raw, i); t = struct.unpack_from('<d', raw, i + 16)[0]
    if i + 24 + 4 * n > len(raw): break
    ev.append((t, k, a, b)); i += 24 + 4 * n
ev.sort(key=lambda x: x[0])
tok = -1; out = []; 
for t, k, a, b in ev:
    if k == 2 and a == 0: tok = tok + 1 if b == 1 else -1
    out.append((t, k, a, b, tok))
ev = [e for e in out if e[4] >= skip]; T = ev[-1][4] - skip + 1; t0, t1 = ev[0][0], ev[-1][0]
one = 1000 / T
att = exp = 0; need = 0; w = []; start = plan = 0; busy = {}; last = t0; both = np.zeros(3); overlapped = 0; phase = 0; idle_in = np.zeros(3); back = 0; bstart = {}
byneed = {}
for t, k, a, b, _ in ev:
    n = min(2, len(busy)); both[n] += t - last; idle_in[phase] += (t - last) * (n == 0); last = t
    if k == 2: start = t; phase = 1; need = 0
    if k == 7: plan = t; att += t - start; phase = 2
    if k == 3: need += 1
    if k == 4: exp += t - plan; byneed.setdefault(need, []).append(t - plan); phase = 0
    if k == 5: busy[a] = t
    if k == 6: 
        if a in busy: w.append((t - busy.pop(a), b))
    if k == 8 and b == 0: bstart[a] = t
    if k == 8 and b == 1 and a in bstart: back += t - bstart.pop(a)
print('%d tokens, %.1f ms each: until the experts are known %.1f, experts %.1f, rest %.1f' % (T, (t1 - t0) * one, att * one, exp * one, (t1 - t0 - att - exp) * one))
print('time with 0, 1, 2 reads at once: %.1f %.1f %.1f ms; nobody reads while the attention runs %.1f, while the experts run %.1f' % (*(both * one), idle_in[1] * one, idle_in[2] * one))
d = np.array([x for x, _ in w]) * 1000; b = np.array([y for _, y in w]); print('reads %.1f per token, %.2f ms each (median %.2f); needed %.1f, foreseen and right %.1f, wrong %.1f, others %.1f; pages given back %.2f ms per token' % (len(d) / T, d.mean(), np.median(d), ((b & 15) == 0).sum() / T, (((b & 15) == 1) & (b > 15)).sum() / T, (b == 1).sum() / T, ((b & 15) == 2).sum() / T, back * one))
for q in sorted(byneed): v = np.array(byneed[q]) * 1000; print('  experts phase with %d absent: %.2f ms, %.1f times per token' % (q, v.mean(), len(v) / T))
