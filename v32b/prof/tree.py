"""tree.py FILE THREADLINE DEPTH MIN: the call tree of one thread of a `sample` report, short names, inclusive counts."""
import re, sys
lines = open(sys.argv[1]).read().split('\n'); at = int(sys.argv[2]) - 1; deep = int(sys.argv[3]); least = int(sys.argv[4])
for l in lines[at + 1:]:
    if re.match(r'^    \d+ Thread', l) or not l.startswith('    '): break
    m = re.match(r'^(    [ +!:|]*?)(\d+) (.*)$', l)
    if not m: continue
    d = len(m[1]) // 2 - 2; n = int(m[2]); name = m[3]
    if n < least or d > deep: continue
    name = re.sub(r'\(in \w[\w.]*\)', '', name); name = re.sub(r'\[0x[^\]]*\]', '', name); name = re.sub(r'std::__1::|std::__function::__func<|zd::|\(anonymous namespace\)::|\[abi:nqe220106\]', '', name)
    print('%s%d %s' % ('  ' * (d // 1), n, name[:110]))
