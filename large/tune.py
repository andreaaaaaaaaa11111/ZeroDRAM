"""Tunes the scales and biases of a compressed model towards the answers of the original.

    tune.py FOLDER MODEL --out FILE.pt    FOLDER: what `compress.py run --tune FOLDER` has saved

The whole numbers of the weights stay as they are, so the size of the file does not change."""
import argparse
import math
import time

import torch

from compress import Files, Net, cached, chunks, codes, compare, dev, gated, log


class Straight(torch.autograd.Function):
    """Rounding that lets gradients through."""

    @staticmethod
    def forward(_, x, y):
        return y

    @staticmethod
    def backward(_, g):
        return g, None


def coded(x):
    q, unit = codes(x.detach())
    return Straight.apply(x / unit, q), unit


def packs(idx, E, size):
    """Experts with similar numbers of rows together: their numbers [g], rows and slots [g, n], and which of them are
    there."""
    top, flat = idx.shape[1], idx.flatten()
    order, count = flat.argsort(stable=True), torch.bincount(flat, minlength=E)[:E]
    start = count.cumsum(0) - count
    most, e = count.sort(descending=True)
    sizes = [n for n in most.tolist() if n]
    for a in range(0, len(sizes), size):
        b = min(len(sizes), a + size)
        x, at = e[a:b], torch.arange(sizes[a], device=dev)
        there = at < most[a:b, None]
        place = order[start[x, None] + at * there]
        yield x, place // top, place % top, there


class Free:
    """Numbers that can change: x*(1+t), or x + t*size."""

    def __init__(self, x, size=None):
        self.x = x.to(dev).float()
        self.t = torch.zeros_like(self.x, requires_grad=True)
        self.size = size

    def __call__(self, e=slice(None)):
        x, t = self.x[e], self.t[e]
        return x * (1 + t) if self.size is None else x + t * self.size[e]


class Weights:
    """A rounded matrix or a stack of them [E, k, n]. The products are those of the engine: whole numbers of up to 8 bits
    are exact in `dtype` too. A stack has bytes, and a list of the few numbers that are larger."""

    def __init__(self, parts, dtype):
        parts = parts if isinstance(parts, list) else [parts]
        many = sum(len(p['q']) for p in parts) > 1
        join = lambda k: torch.cat([p[k] for p in parts]) if len(parts[0][k]) > 1 or not many else parts[0][k]
        self.a, self.zero = join('a').to(dev), join('zero').to(dev)  # a: [1 or E, k]
        self.b, self.c = Free(join('b')), Free(torch.ones_like(join('b')))
        self.b.size = torch.ones_like(self.b.x)
        self.scale = join('c').to(dev) * .25
        self.sum, self.count = torch.zeros_like(self.b.x), torch.zeros(len(self.b.x), device=dev)
        self.dtype = dtype if many else torch.float32
        if not many:
            self.q = parts[0].pop('q').to(dev)
            return
        small, places, rest, first = [], [], [], 0
        for p in parts:
            q = p.pop('q').to(dev)
            small.append(q.clamp(-128, 127).to(torch.int8))
            at = (q != small[-1]).nonzero()
            rest.append((q[at.unbind(1)] - small[-1][at.unbind(1)]).to(dtype))
            at[:, 0] += first
            places.append(at)
            first += len(q)
        self.q, self.rest, self.places = torch.cat(small), torch.cat(rest), torch.cat(places).unbind(1)

    def w(self, e):
        """The whole numbers of a matrix, or of some [g]."""
        w = self.q[e].to(self.dtype)
        if torch.is_tensor(e):
            at = torch.full((len(self.q),), -1, device=dev)
            at[e] = torch.arange(len(e), device=dev)
            i, k, n = self.places
            w.index_put_((at[i].clamp(min=0), k, n), self.rest * (at[i] >= 0), accumulate=True)
        return w

    # e: number of a matrix, or numbers of some [g] whose inputs are [g, n, k]. there [g, n]: the rows that count.
    def codes(self, x, e=0):
        at = lambda v: v[e][:, None] if torch.is_tensor(e) else v[e]
        x, unit = coded((x - at(self.zero)) * (at(self.a) if len(self.a) > 1 else self.a[0]))
        return x.to(self.dtype), unit

    def product(self, x, unit, e=0, there=None):
        """x, unit: codes of the inputs."""
        y = (x @ self.w(e)).float() * unit * (self.scale[e] if there is None else self.scale[e][:, None])
        if there is None:
            if self.sum is not None:
                self.sum[e] += (y + self.b.x[e]).square().sum(0)
                self.count[e] += len(y)
            return y * self.c(e) + self.b(e)
        if self.sum is not None:
            self.sum.index_add_(0, e, ((y + self.b.x[e][:, None]).square() * there[..., None]).sum(1))
            self.count.index_add_(0, e, there.sum(1).float())
        return y * self.c(e)[:, None] + self.b(e)[:, None]

    def __call__(self, x, e=0, there=None):
        return self.product(*self.codes(x, e), e, there)

    def measured(self):
        """The biases move in units of the usual size of the outputs."""
        y = self.sum / self.count.clamp(min=1)[:, None]
        rest = self.sum.sum(0) / self.count.sum()
        self.b.size = torch.where(self.count[:, None] > 100, y, rest).sqrt()
        self.sum = None


class Norms:
    """What Net.split needs to know."""


class Student:
    def __init__(self, net, folder, state, dtype, pack):
        self.net, self.dtype, self.layers, self.pack = net, dtype, [], pack
        s = net.H // net.G
        for i in range(state['layers']):
            l = torch.load(f'{folder}/{i}.pt', weights_only=False)
            y = {k: Free(l[k].expand(net.G, -1)) for k in ('qn', 'kn')} | {k: Free(l[k]) for k in ('n1', 'n2')}
            y['bits'], y['shape'] = l['bits'].to(dev), [x.to(dev) for x in l['shape']]
            y |= {k: Weights(l[k], dtype) for k in 'AOMDR' if k in l}
            y['ao'] = Free(torch.ones_like(l['O']['a'][0]))
            self.layers.append(y)
            del l
        head, last = state['ends'][1]
        self.head, self.last = head.to(dev).to(dtype), Free(last)
        self.first, self.input = state['first'].to(dev), Free(torch.ones(net.D))
        self.turn = lambda x: x.repeat_interleave(s, 0)[:, None]

    def free(self):
        """All numbers that can change, by name."""
        out = {'input': self.input, 'last': self.last}
        for i, l in enumerate(self.layers):
            for k, v in l.items():
                if isinstance(v, Free):
                    out[f'{i}.{k}'] = v
                elif isinstance(v, Weights):
                    out |= {f'{i}.{k}.b': v.b, f'{i}.{k}.c': v.c}
        return out

    def layer(self, l, y):
        net = self.net
        n = Norms()
        n.qn, n.kn = self.turn(l['qn']()), l['kn']()[:, None]
        q, k, v = net.split(l['A'](y / net.rms(y) * l['n1']()), n)
        k, v = (Straight.apply(x, cached(x.detach(), u, l['bits'][:, j]))
                for j, (x, u) in enumerate(zip((k, v), l['shape'])))
        x = net.attend(*(x.to(self.dtype) for x in (q, k, v))).float()
        y = y + l['O'](x * l['ao']())
        z, M, D = y / net.rms(y) * l['n2'](), l['M'], l['D']
        if 'R' not in l:
            return y + D(gated(M(z)))
        x, unit = M.codes(z)  # the router has the same inputs
        idx, share = net.student(l['R'].product(x.float(), unit))
        rows, out = [], []
        for e, row, slot, there in packs(idx, net.E, self.pack):
            rows.append(row.flatten())
            z = D(gated(M.product(x[row], unit[row], e, there)), e, there)
            out.append((z * (share[row, slot] * there)[..., None]).flatten(0, 1))
        return y.index_add(0, torch.cat(rows), torch.cat(out))

    def start(self, ids):
        return self.first[ids.flatten()].float() * self.input()


def distance(student, head, last, x, y):
    """KL divergence of the student with last states y from the teacher with last states x, and its gradient for y."""
    net, total = student.net, 0.
    x = (x.float() / net.rms(x.float()) * last).to(student.dtype)
    with torch.enable_grad():
        y = y.detach().requires_grad_()
        z = y / net.rms(y) * student.last()
    zg = torch.zeros_like(z)
    for s in chunks(len(x), 2048):
        p = (x[s] @ head.T).float().log_softmax(-1)
        q = (z[s].detach().to(student.dtype) @ student.head.T).float().log_softmax(-1)
        total += (p.exp() * (p - q)).sum().item()
        zg[s] = (q.exp_().sub_(p.exp_()).to(student.dtype) @ student.head).float() / len(x)
        del p, q
    z.backward(zg)
    return total / len(x), y.grad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('state')
    p.add_argument('model')
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--rows', type=int, default=16, help='texts of a step')
    p.add_argument('--rate', type=float, default=1e-3)
    p.add_argument('--type', default='bfloat16')
    p.add_argument('--every', type=int, default=100, help='steps between tests')
    p.add_argument('--train', type=int, default=0, help='texts that are used, all by default')
    p.add_argument('--pack', type=int, default=16, help='experts at the same time')
    p.add_argument('--share', type=float, help='experts with a smaller share are left out. Default: as before')
    p.add_argument('--out', default='')
    p.add_argument('--keep', default='', help='file for the last states of the test texts, see check.py')
    o = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    log(' '.join(f'{k}={v}' for k, v in vars(o).items()))
    state = torch.load(f'{o.state}/rest.pt', weights_only=False, mmap=True)
    ids, count = state['ids'].to(dev), state['Nt'] // state['ids'].shape[1]
    rows, T = ids.shape
    net = Net(Files(o.model).config, T)
    net.share = state.get('share', 0.) if o.share is None else o.share
    head, last = (x.to(dev) for x in state['ends'][0])
    want, names = state['want'], state['names']
    student = Student(net, o.state, state, getattr(torch, o.type), o.pack)
    head, free = head.to(student.dtype), student.free()
    log(f'{sum(v.t.numel() for v in free.values()) / 1e6:.2f} M free numbers, '
        f'{torch.cuda.memory_allocated() / 1e9:.1f} GB')

    def test(keep=''):
        out = []
        for a in range(count, rows, o.rows):
            y = student.start(ids[a:a + o.rows])
            for l in student.layers:
                y = student.layer(l, y)
            out.append(y)
        out = torch.cat(out)
        compare((head.float(), last), (student.head.float(), student.last()), net, want[count * T:].to(dev).float(),
                out, ids[count:].flatten(), names)
        if keep:
            torch.save(dict(states=out.cpu(), want=want[count * T:].float(), resid=state['resid'],
                            test=ids[count:].cpu().numpy(), names=names), keep)

    test()
    for l in student.layers:
        for k in 'AOMDR':
            if k in l:
                l[k].measured()
    best = torch.optim.Adam([v.t for v in free.values()], lr=o.rate, betas=(.9, .98))
    used = o.train or count
    order, at, start, mean = torch.randperm(used), 0, time.time(), None
    for step in range(o.steps):
        if at + o.rows > used:
            order, at = torch.randperm(used), 0
        r = order[at:at + o.rows]
        at += o.rows
        for g in best.param_groups:
            g['lr'] = o.rate * min(1, (step + 1) / 10) * (.5 + .5 * math.cos(math.pi * step / o.steps))
        part = ids[r.to(dev)]
        ys = [student.start(part)]
        for l in student.layers:
            ys.append(student.layer(l, ys[-1]))
        x = torch.cat([want[int(i) * T:int(i) * T + T] for i in r]).to(dev)
        kl, g = distance(student, head, last, x, ys.pop())
        for l in reversed(student.layers):
            with torch.enable_grad():
                y = ys.pop().requires_grad_()
                student.layer(l, y).backward(g)
            g = y.grad
        with torch.enable_grad():
            student.start(part).backward(g)
        best.step()
        best.zero_grad()
        mean = kl if mean is None else .9 * mean + .1 * kl
        if step % 10 == 9:
            log(f'step {step + 1}: KL {mean:.4f}, {time.time() - start:.0f} s, '
                f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
        if step % o.every == o.every - 1 and step + 1 < o.steps:
            test()
    test(o.keep)
    if o.out:  # factors, and what is added to the biases
        torch.save({k: (1 + v.t if v.size is None else v.t * v.size).detach().cpu() for k, v in free.items()} |
                   {'share': torch.tensor(net.share)}, o.out)


if __name__ == '__main__':
    main()
