"""A file with the shape of Qwen3-30B-A3B and random weights. Its experts are used several times, so it is small."""
import sys, os, time
sys.path.insert(0, os.environ['N']+'/tests')
import numpy as np
from synthetic import PATH
from zerodram import large
from zerodram.large import expert, write_large
out, distinct = sys.argv[1], int(sys.argv[2])
rng=np.random.default_rng(1)
P=np.array([0,.17,.42,.27,.09,.035,.012,.003]); P[0]=1-P[1:].sum()  # 0 bits, 2, 3, ..
FEW=np.array([0,.42,.17,.05,.013,.004,.002,.001]); FEW[0]=1-FEW[1:].sum()  # about one bit
DENSE=np.array([0,.03,.12,.27,.33,.17,.06,.02]); DENSE[0]=1-DENSE[1:].sum()
WIDE=[0,2,3,4,5,6,7,8]
GATE=[.05,.134,.272,.379,.132,.026,.004,0]; DOWN=[.043,.072,.178,.385,.273,.044,.004,0]  # those that are used in file B
def grid(k,n,P=DENSE):
    P=np.asarray(P)/np.sum(P)
    b=rng.choice(WIDE,(k//4,n//32),p=P).astype('i1'); b[rng.random(b.shape)<.0005]=11
    t3=(rng.random(b.shape)<.31)&(b<8)&(b>2)
    x=rng.integers(0,1<<15,(k,n//32,32),dtype='i2')  # y in the order of the trellis
    wide=np.repeat(b,4,0)[:,:,None].astype('i2')
    half=(np.int16(1)<<np.maximum(wide-1,0)).astype('i2')
    x=(x&(2*half-1))-half
    odd=x&1
    x=x&~2|(np.roll(odd,1,2)^np.roll(odd,-2,2)^np.roll(odd,-3,2))<<1
    m=wide[:,:,0]==2
    x[m]=((x[m]&3)+2)%4-2
    y=np.empty_like(x); y[:,:,PATH]=x
    w=np.where(wide>0,(2+np.repeat(t3,4,0)[:,:,None])*(2*y+1),0).astype('i2').reshape(k,n)
    return w,(b|t3<<4).astype('u1')
def matrix(k,n,size,P=DENSE):
    w,kind=grid(k,n,P); s=np.sqrt((w[:, :64].astype('f')**2).sum(0).mean())
    return w,kind,size*np.exp(.2*rng.normal(size=n))/s,.05*rng.normal(size=n)
D,H,HD,G,M,E,V,L=2048,32,128,4,768,128,151936,48
v=lambda *s:np.exp(.1*rng.normal(size=s))
z=lambda n:.05*rng.normal(size=n)
t=time.time()
a=[matrix(D,(H+2*G)*HD,1),matrix(H*HD,D,.3),matrix(D,E,3)]
layer=lambda: dict(m=a,n1=v(D),z1=z(D),n2=v(D),z2=z(D),ao=v(H*HD),zo=z(H*HD),nq=v(G,HD),nk=v(G,HD),cache=np.array([6]*4+[5]*8+[5]*4,'u1')[None,None].repeat(4,1).repeat(G,0))
w,kind=grid(D,V//8//32*32+32); w=np.tile(w,(1,9))[:,:V]; kind=np.tile(kind,(1,9))[:,:V//32]
table=lambda: (w,kind,np.exp(.2*rng.normal(size=V))/200,rng.permutation(V))
m=dict(kv=G,heads=H,head=HD,hidden=M,theta=1e7,eps=1e-6,top=8,count=E,norm=v(D),input=v(D),table=table(),first=table(),layers=[layer() for _ in range(L)])
print('layers %.1f s'%(time.time()-t),flush=True)
from concurrent.futures import ThreadPoolExecutor
def one(i):
    global rng
    return expert(matrix(D,2*M,1,GATE),matrix(M,D,.3,DOWN),z(M))
with ThreadPoolExecutor(4) as pool: blobs=list(pool.map(one,range(distinct)))
print('experts %.1f s, %.2f MB each'%(time.time()-t,np.mean([len(b) for b in blobs])/1e6),flush=True)
class Once(large.File):
    seen={}
    def put(self,a,align=64):
        if align!=large.PAGE: return super().put(a,align)
        key=a.ctypes.data
        if key not in self.seen: self.seen[key]=super().put(a,align)
        return self.seen[key]
large.File=Once
large.verify=lambda *a:None
pick=rng.integers(0,distinct,L*E)
n=write_large(out,m,(blobs[i] for i in pick),32768,note=dict(kind='mock'))
print('%.2f GB on disk, %.1f s; the experts alone would be %.2f GB'%(n/1e9,time.time()-t,sum(len(blobs[i]) for i in pick)/1e9))
