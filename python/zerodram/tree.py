"""Weight trees: blocks of 4 inputs x 32 columns, each with the bits per weight that it needs. The formats are described
in src/kernels.hpp, the packer is src/pack.cpp. This file makes the prefix codes of the coded storage."""
import numpy as np
from .core import library
CODE,SHAPES=11,4
PANEL=np.dtype([('at','<i8'),('count','<u2',(2,8))])
# The 15 classes of a block: plain bits, number of the code. Compact files use 7 and more for blocks with two digits.
CLASSES=dict(compact=[(2,0),(2,1),(2,2),(2,3),(3,0),(3,1),(3,2),(4,0),(4,1),(4,2),(5,0),(5,1),(7,3),(8,3),(10,3)],exact=[(b,s) for b in range(2,7) for s in range(3)])
def lengths(count,top=CODE):
    """Best prefix code with at most `top` bits (package-merge)."""
    n=len(count);f=np.asarray(count,'d')+1e-3*(sum(count)+1)/n;item=sorted((x,(i,)) for i,x in enumerate(f));q=item
    for _ in range(top-1):q=sorted(item+[(q[i][0]+q[i+1][0],q[i][1]+q[i+1][1]) for i in range(0,len(q)-1,2)])
    l=np.zeros(n,'u1')
    for _,s in q[:2*n-2]:
        for i in s:l[i]+=1
    return l
def guess(p):
    p=np.asarray(p);v=np.arange(256);return lengths(1e6*p[v&3]*p[v>>2&3]*p[v>>4&3]*p[v>>6])
class Coder:
    """Codes and classes of one file. Without training they suit bell-shaped weights."""
    first=None
    def __init__(self,kind):
        self.classes=np.array([0]+[b|s<<4 for b,s in CLASSES[kind]],'u1')
        if Coder.first is None:Coder.first=np.stack([guess(p) for p in ([.5,.33,.13,.04],[.65,.28,.06,.01],[.85,.13,.018,.002],[.95,.04,.008,.002])])
        self.lengths=Coder.first.copy()
    def train(self,trees,each=map,rounds=4):
        """trees: arguments of pack without the coder. Every block takes its cheapest class, then every code fits its blocks."""
        for _ in range(rounds):
            count=sum(each(lambda t:pack(*t,coder=self,count=True),trees));f=np.zeros((SHAPES,256))
            for v in range(1,16):f[self.classes[v]>>4]+=count[v]
            self.lengths=np.stack([lengths(x) if x.sum() else l for x,l in zip(f,self.lengths)])
        return self
def pack(w,compact,top=0,side=None,base=0,coder=None,count=False,size=False):
    """w [inputs, columns]: integers. side [panels, bytes]: what to put before every panel. Returns the bytes for file offset
    `base` and the directory, or the symbol counts, or the size."""
    w=np.ascontiguousarray(w,'<i2');k,n=w.shape;f=library().zd_pack;p=lambda a:None if a is None else a.ctypes.data
    arg=(p(w),k,n,(coder is not None)|2*compact,top,p(coder.lengths) if coder else None,p(coder.classes) if coder else None,p(side),0 if side is None else side.shape[1])
    c=np.zeros((16,256),'i8') if count else None;b=f(*arg,0,None,None,p(c))
    if b<0:raise ValueError('weights out of range')
    if count or size:return c if count else b
    o=np.empty(b,'u1');d=np.zeros(n//32,'<i8' if coder else PANEL)
    if f(*arg,base,p(o),p(d),None)!=b:raise ValueError('packing failed')
    return o,d
