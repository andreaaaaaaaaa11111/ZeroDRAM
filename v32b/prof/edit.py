"""edit(path, [(old, new), ..]): every old text must occur exactly once."""
def edit(p, pairs):
    s = open(p).read()
    for a, b in pairs:
        assert s.count(a) == 1, (p, s.count(a), a[:200])
        s = s.replace(a, b)
    open(p, 'w').write(s)
