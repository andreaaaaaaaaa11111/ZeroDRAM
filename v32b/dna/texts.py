"""Texts of different kinds that are on every Mac, cut to the same number of tokens: texts.py MODEL COUNT -> texts.npz"""
import sys, numpy as np, zerodram as zd
from pathlib import Path
import glob
V = '/usr/share/vim/vim91/tutor/'; V = V if Path(V).exists() else sorted(glob.glob('/usr/share/vim/vim9*/tutor/'))[-1]
P = '/System/Library/Perl/5.34/pods/'; H = '/private/tmp/claude-501/s/054643510231/scratchpad/big/hy/'
Y = '/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/lib/python3.9/'
T = dict(it1=[V + 'tutor1.it'], it2=[H + 'README.it.md'], it3=[V + 'tutor2.it'], en1=[V + 'tutor1'], en2=[H + 'docs/large.md'], en3=[P + 'perlfaq4.pod'], en4=[P + 'perlhist.pod'], es=[V + 'tutor1.es'],
         fr=[V + 'tutor1.fr'], de=[V + 'tutor1.de'], pt=[V + 'tutor1.pt'], ru1=[V + 'tutor1.ru'], ru2=[V + 'tutor2.ru'], ja1=[V + 'tutor1.ja'], ja2=[P + 'perljp.pod'], ko1=[V + 'tutor1.ko'], ko2=[P + 'perlko.pod'],
         zh1=[V + 'tutor1.zh_cn'], zh2=[P + 'perlcn.pod'], zh3=[V + 'tutor1.zh_tw'], py1=[Y + 'heapq.py'], py2=[Y + 'textwrap.py'], py3=[Y + 'statistics.py'], cpp=[H + 'src/session.hpp'], tr=[V + 'tutor1.tr'], pl=[V + 'tutor1.pl'], nl=[V + 'tutor1.nl'], el=[V + 'tutor1.el'])
out = {}
with zd.Model(sys.argv[1], 4, 0, 4e9) as m:
    for k, fs in T.items():
        b = b''.join(Path(f).read_bytes() for f in fs)
        for e in ('utf-8', 'euc-jp', 'euc-kr', 'gb18030', 'latin-1'):
            try: s = b.decode(e); break
            except UnicodeDecodeError: pass
        ids = m.encode(s); n = int(sys.argv[2]); a = min(max(0, len(ids) - n), 200); out[k] = np.array(ids[a:a + n], 'i4'); print(k, e, len(ids), len(out[k]), repr(s[600:640]))
np.savez('texts.npz', **out)
