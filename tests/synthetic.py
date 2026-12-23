"""Small random models of both kinds, and an independent evaluation of them in NumPy."""
from pathlib import Path
import numpy as np
from zerodram import convert as cv
def tokenizer(rng,vocab=1024,missing=5):
    """A random byte-level BPE vocabulary with the numbering of SmolLM2. Returns the section for the file, the token texts and the merges."""
    from zerodram.text import characters,section
    names=['<|endoftext|>','<|im_start|>','<|im_end|>','<extra>'];b=[c for c,v in sorted(characters().items(),key=lambda x:x[1])];gone=set(rng.permutation(np.arange(128,256))[:missing].tolist());b=[c for i,c in enumerate(b) if i not in gone];t=names+b;merges=[];seen=set(t);low=[characters()[c] for c in b];common=[len(names)+i for i,v in enumerate(low) if 32<=v<127]
    while len(t)<vocab:
        x,y=(int(rng.choice(common)) if rng.random()<.6 or len(t)<300 else int(rng.integers(len(names)+len(b),len(t))) for _ in 'xy');s=t[x]+t[y]
        if s not in seen and len(s)<40:merges.append((t[x],t[y]));t.append(s);seen.add(s)
    return section(t,merges,set(range(len(names))),1,2,"{{'<|im_start|>system\nBe brief.<|im_end|>' if x}} message['role']"),t,merges
PATH=np.array([4*(i%8)+i//8 for i in range(32)]) # columns of a panel in the order of the trellis
def trellis(rng,k,n,zeros=.1,wide=.02):
    """Trellis integers in blocks of 4 inputs x 32 columns with widths 0 to 12. Some blocks have only -2 to 1."""
    w=rng.integers(2,9,(k//4,n//32));w[rng.random(w.shape)<zeros]=0;hit=(rng.random((k//4,1))<.1)&(rng.random(w.shape)<wide*10);w[hit]=rng.integers(9,13,hit.sum())
    b=np.repeat(np.repeat(w,4,0),32,1);q=np.floor((rng.random((k,n))+rng.random((k,n))-1)*2.**(b-1)).astype('i4');q[b==0]=0
    x=q.reshape(k,n//32,32)[:,:,PATH];o=x&1;x=x&~2|(np.roll(o,1,2)^np.roll(o,-2,2)^np.roll(o,-3,2))<<1;tiny=rng.random((k//4,n//32))<.1;x=np.where(np.repeat(tiny,4,0)[:,:,None],((x&3)+2)%4-2,x);q=np.empty((k,n//32,32),'i4');q[:,:,PATH]=x;return q.reshape(k,n)
def ties(h):
    """States without their second half: tokens of the third quarter of the vocabulary score exactly like those of the first, but
    their rows have other norms, so their bounds come in another order."""
    h=h.copy();h[:,h.shape[1]//2:]=0;return h
def half(x):u=np.float32(np.abs(x).max());return (np.asarray(x,'d')/float(u)).astype('f2').astype('f')*u # as the file keeps it
def compact(path,seed=0,dim=192,hidden=256,layers=3,vocab=1024,positions=512,kv=1,calm=False,small=True,text=None):
    """calm: no wide blocks and small layer outputs, so one flipped rounding stays small."""
    rng=np.random.default_rng(seed);H=dim//64;W=(H+2*kv)*64;f=lambda *s:rng.normal(size=s).astype('f')
    def matrix(k,n,size):q=trellis(rng,k,n,wide=0 if calm else .02);return q,half(size*(.3 if calm else 1)*np.exp(.3*f(n))/np.sqrt((q.astype('d')**2).sum(0)+1)),half(.1*f(n))
    L=[dict(m=[matrix(dim,W,2),matrix(dim,dim,1),matrix(dim,2*hidden,2),matrix(hidden,dim,1)],**{i:(np.exp(.2*f(dim)) if i in ('n1','n2','ao') else .1*f(hidden if i=='zd' else dim)).astype('f2').astype('f') for i in ('n1','z1','n2','z2','ao','zo','zd')},
        cache=rng.integers(2,9,(kv,2,16))) for _ in range(layers)]
    q=trellis(rng,dim,vocab);u=np.exp(.3*f(vocab))/np.sqrt((q.astype('d')**2).sum(0)+1);t=vocab//4;q[:dim//2,2*t:3*t]=q[:dim//2,:t];q[:,3*t:]=q[:,t:2*t];u[2*t:3*t]=u[:t];u[3*t:]=u[t:2*t]*1.002;u=half(u) # see ties()
    m=dict(table=(q,u,rng.permutation(vocab)),norm=np.exp(.2*f(dim)),input=np.exp(.2*f(dim))*3,layers=L)
    cv.write_compact(path,m,positions,small=small,text=text);return m
def exact(path,seed=0,dim=192,hidden=256,layers=3,vocab=1024,positions=512,kv=1,small=False,text=None):
    """A lossless file with random INT8 matrices, written through the same code as real exports."""
    rng=np.random.default_rng(seed);H=dim//64;f=lambda *s:rng.normal(size=s).astype('f')
    def w(k,n):
        a=np.clip(np.round(rng.normal(size=(k,n))*np.repeat(np.repeat(2.**rng.integers(-2,6,(k//4,n//32)),4,0),32,1)),-128,127).astype('i1');return a,np.float32(1/np.sqrt((a.astype('d')**2).sum(0).mean()))
    t=vocab//4;e=np.clip(np.round(120+20*rng.normal(size=(vocab,dim))),0,255).astype('u1');e[2*t:3*t,:dim//2]=e[:t,:dim//2];e[3*t:]=e[t:2*t];e[np.arange(3*t,4*t),rng.integers(0,dim,t)]^=1 # see ties()
    src=dict(layers=[dict(q_proj=w(dim,dim),k_proj=w(dim,kv*64),v_proj=w(dim,kv*64),o_proj=w(dim,dim),gate_proj=w(dim,hidden),up_proj=w(dim,hidden),down_proj=w(hidden,dim),n1=np.exp(.2*f(dim)),n2=np.exp(.2*f(dim))) for _ in range(layers)],
        norm=np.exp(.2*f(dim)),table=e,scale=np.float32(.01),zero=(100,156)[seed%2])
    old=cv.source;cv.source=lambda _:src
    try:Path(str(path)+'.src').write_bytes(b'synthetic');cv.convert(str(path)+'.src',path,positions,small=small,text=text)
    finally:cv.source=old
    return src
class Reference:
    """Compact model in FP64 with the integer steps of the engine: UINT8 activations per row, bytes in the cache, 14-bit queries and attention."""
    def __init__(self,m,positions=512,theta=1e5):
        self.m=m;self.D=len(m['norm']);t=cv.rotary(positions,theta).astype('d');self.c,self.s=t;self.kv=len(m['layers'][0]['cache']);self.H=self.D//64
    def product(self,x,w):
        lo,hi=min(0,x.min()),max(0,x.max());s=np.float32(np.float32(hi)-np.float32(lo))/np.float32(255);s=s if s else np.float32(1);z=np.clip(np.rint(-np.float32(lo)/s),0,255);c=np.clip(np.rint(x.astype('f')/s)+z,0,255)
        q,scale,bias=w;return bias+((c-z)@q.astype('d'))*float(s)*scale
    def rope(self,x,t):
        o=x.copy()
        for h in range(2):a,b=x[32*h:32*h+16],x[32*h+16:32*h+32];c,s=self.c[t,16*h:16*h+16],self.s[t,16*h:16*h+16];o[32*h:32*h+16]=a*c-b*s;o[32*h+16:32*h+32]=b*c+a*s
        return o
    def store(self,x,b):
        b=np.repeat(b,4);lim=(2.**(b-1)-1)*2.**(8-b);s=float(np.float16(np.abs(x/lim).max()));return np.clip(np.rint(x/s*2.**(b-8)),-128,127)*2.**(8-b)*s
    def run(self,ids):
        m=self.m;q,scale,order=m['table'];place=np.empty(len(order),int);place[order]=np.arange(len(order));L=len(m['layers']);D=self.D;K=[[] for _ in range(L)];V=[[] for _ in range(L)];out=[];norm=lambda x:x/np.sqrt((x*x).mean()+1e-5)
        for t,i in enumerate(ids):
            x=q[:,place[i]]*m['input'].astype('d')*scale[place[i]]
            for l,w in enumerate(m['layers']):
                a=self.product(norm(x)*w['n1']-w['z1'],w['m'][0]);y=np.empty(D);n=self.H*64
                K[l].append([self.store(self.rope(a[n+64*g:n+64*g+64],t),w['cache'][g,0]) for g in range(self.kv)]);V[l].append([self.store(a[n+64*(self.kv+g):n+64*(self.kv+g)+64],w['cache'][g,1]) for g in range(self.kv)])
                for h in range(self.H):
                    g=h*self.kv//self.H;u=self.rope(a[64*h:64*h+64],t);s=np.abs(u).max()/8127;u=np.rint(u/s)*s;z=np.array([k[g] for k in K[l]])@u*.125;p=np.exp(z-z.max());p/=p.sum()
                    v=np.array([k[g] for k in V[l]]);y[64*h:64*h+64]=p@v
                x=x+self.product(y*w['ao']-w['zo'],w['m'][1]);a=self.product(norm(x)*w['n2']-w['z2'],w['m'][2]).reshape(-1,2,16);g,u=a[:,0].ravel(),a[:,1].ravel()
                x=x+self.product(g/(1+np.exp(-g))*u-w['zd'],w['m'][3])
            out.append(norm(x)*m['norm'])
        return np.array(out)
    def scores(self,h):q,scale,order=self.m['table'];o=np.empty(len(order));o[order]=(h@q)*scale;return o
class ExactReference(Reference):
    """The same for exact files: INT8 weights with one scale per matrix, keys and values that are not rounded."""
    def __init__(self,m,positions=512,theta=1e5):self.m=m;self.D=len(m['norm']);self.c,self.s=cv.rotary(positions,theta).astype('d');self.kv=m['layers'][0]['k_proj'][0].shape[1]//64;self.H=self.D//64
    def rope(self,x,t):a,b=x[:32],x[32:];c,s=self.c[t],self.s[t];return np.concatenate([a*c-b*s,b*c+a*s])
    def run(self,ids):
        m=self.m;K=[[] for _ in m['layers']];V=[[] for _ in m['layers']];out=[];norm=lambda x:x/np.sqrt((x*x).mean()+1e-5)
        for t,i in enumerate(ids):
            x=(m['table'][i].astype('d')-m['zero'])*float(m['scale'])
            for l,w in enumerate(m['layers']):
                by=lambda x,k:self.product(x,(w[k][0],float(w[k][1]),0.));a=norm(x)*w['n1'];q,k,v=(by(a,j+'_proj').reshape(-1,64) for j in 'qkv');y=np.empty((self.H,64))
                K[l].append([self.rope(u,t) for u in k]);V[l].append(v)
                for h in range(self.H):g=h*self.kv//self.H;z=np.array([k[g] for k in K[l]])@self.rope(q[h],t)*.125;p=np.exp(z-z.max());p/=p.sum();y[h]=p@np.array([v[g] for v in V[l]])
                x=x+by(y.ravel(),'o_proj');a=norm(x)*w['n2'];g,u=by(a,'gate_proj'),by(a,'up_proj');x=x+by(g/(1+np.exp(-g))*u,'down_proj')
            out.append(norm(x)*m['norm'])
        self.cache=[np.array(K).transpose(0,2,1,3),np.array(V).transpose(0,2,1,3)];return np.array(out) # [layers, heads, positions, 64]
    def scores(self,h):return ((self.m['table'].astype('d')-self.m['zero'])@h)*float(self.m['scale'])
