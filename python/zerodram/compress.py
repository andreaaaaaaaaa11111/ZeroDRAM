"""Compress a small Llama-type model for this engine. One idea is used everywhere: a number is stored with a step in
proportion to the harm that its error does to the output of the network, measured as Fisher information on sample texts.
 1. statistics: one forward and backward pass over the samples.
 2. order: hidden units, value dimensions, residual dimensions and tokens are renumbered so that small numbers meet.
 3. table: the token table, finer for likely tokens.
 4. layers: one product after the other is fitted to the inputs it will really receive, then rounded with error feedback.
 5. widths: bits for every group of 4 dimensions of the key/value cache."""
import heapq,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .convert import need,write_compact
from .core import library
from .teacher import Net,gated,rms
from .tree import Coder,pack
PARTS=('a','o','m','d')
FAST=np.r_[0:16,32:48,16:32,48:64] # rotation pairs (d, d+32): fast ones first, each half keeps its cosine part first
def threads(f,items,n):
    with ThreadPoolExecutor(n) as e:return list(e.map(f,items))
def ptr(a):return a.ctypes.data
def statistics(m,ids,jobs=3,batch=8,seed=0):
    """Second moments and means of all inputs, squared gradients of all outputs, and joint moments for the cache."""
    N,T=ids.shape;net=Net(m,T);L=len(m['layers']);E=m['table'];V,D=E.shape;shape={}
    for a in range(0,min(N,16),batch):
        x=E[ids[a:a+batch].ravel()]
        for l in range(L):
            x,c=net.layer(l,x,True)
            for i in 'kv':shape[l,i]=shape.get((l,i),0)+(c[i][:,:,1:]**2).mean((0,2))
    for (l,i),v in shape.items():
        if i=='k':v=np.tile((v[:,:32]+v[:,32:])/2,(1,2))                        # both parts of a rotation share a unit
        shape[l,i]=np.sqrt(v/v.mean(1,keepdims=True))
    def one(a):
        rng=np.random.default_rng((seed,a));S={};xs=[E[ids[a:a+batch].ravel()]];add=lambda k,v:S.__setitem__(k,S[k]+v if k in S else v)
        for l in range(L):xs.append(net.layer(l,xs[-1]))
        f=xs[-1];r=rms(f);h=f/r*m['norm'];g=np.empty_like(h);p1=np.zeros(V);add('head',h.T@h);add('n',len(h))
        for i in range(0,len(h),256):                                            # labels drawn from the model itself
            p=h[i:i+256]@E.T;p-=p.max(1,keepdims=True);np.exp(p,out=p);p/=p.sum(1,keepdims=True);p1+=(p*(1-p)).sum(0);c=np.cumsum(p,1)
            y=np.minimum((c<rng.random((len(c),1))*c[:,-1:]).sum(1),V-1);g[i:i+256]=p@E-E[y]
        add('p',p1);g=net.norm_back(g,f,r,m['norm'])
        for l in range(L-1,-1,-1):
            _,c=net.layer(l,xs[l],True);xs.pop()
            def out(i,t):
                if i=='cache':
                    for j,u in zip('kv',t):s=np.abs(c[j]/shape[l,j][None,:,None]).max(-1,keepdims=True);add(('c',l,j),((u*s)**2).sum((0,2)))
                    return
                e=t*t;q=e.mean(0);w=(e/(q+.02*q.mean()+1e-30)).mean(1);w=.5+.5*w/w.mean();y=c[i] # half of the weight follows the share of a token in the loss
                add(('g',l,i),e.sum(0));add(('x',l,i),w@(y*y));add(('u',l,i),w@y)
            g=net.back(l,g,c,out)
        add('emb',g.T@g);return S
    R={}
    for s in threads(one,range(0,N,batch),jobs):
        for k,v in s.items():R[k]=R.get(k,0)+v
    n=R.pop('n');R={k:v/n for k,v in R.items()};R['shape']=shape;return R
def fisher(S,l,i,floor=.1):
    """Squared gradient per output. The floor covers effects that the gradient misses, such as large errors in the softmax."""
    g=S['g',l,i].astype('d');return g+floor*g.mean()
def importance(S,l,i,o,floor=.1):
    """Covariance of the gradients of the outputs, in storage order o, with the same floor."""
    G=S['G'][f'{l}-{i}'].astype('d')[np.ix_(o,o)];n=len(G);return G+np.eye(n)*(floor*np.trace(G)/n)
def order(m,S):
    """Renumbering that costs nothing at run time. nest: large sort by one use of a dimension, small sort by the other."""
    L=len(m['layers']);D=len(m['norm']);H,G=m['heads'],m['kv'];lr=lambda a:np.log2(a+1e-12);r=lambda a,ax:np.sqrt((a*a).mean(ax));io=np.zeros(D);oo=np.zeros(D);hidden=[];value=[]
    def nest(o,i,big):q=np.argsort(o,kind='stable');return np.concatenate([c[np.argsort(i[c],kind='stable')] for c in q.reshape(-1,big)])
    for l,w in enumerate(m['layers']):
        A={}
        for i in PARTS:u=S['u',l,i];h=np.maximum(S['x',l,i]-u*u,0);A[i]=w[i]*np.sqrt(fisher(S,l,i))*np.sqrt(h+.01*h.mean())[:,None]
        f=w['m'].shape[1]//2;io+=lr(r(A['a'],1))+2*lr(r(A['m'],1));oo+=lr(r(A['o'],0))+2.7*lr(r(A['d'],0));hidden.append(nest(lr(r(A['m'][:,:f],0))+lr(r(A['m'][:,f:],0)),r(A['d'],1),16))
        v=r(A['a'][:,(H+G)*64:],0).reshape(G,64);o=lr(r(A['o'],1)).reshape(G,H//G,64).mean(1);value.append(np.stack([nest(v[g],o[g],32) for g in range(G)]))
    return dict(resid=nest(oo,io,32),hidden=hidden,value=value)
def widths(m,S,P,bits,low=2):
    """Bits of the cache: every extra bit goes where it lowers the expected divergence most. The error of a row is
    proportional to its largest entry, so the statistic is E[(largest entry * gradient)^2]. Returns [kv][keys, values][16] per layer."""
    L,G=len(m['layers']),m['kv'];w=np.full((L,G,2,16),low);q=[];used=w.sum();loss=0
    for l in range(L):
        for j,i in enumerate('kv'):
            k=S['c',l,i]*S['shape'][l,i]**2/6                                    # divergence of one dimension: k * 4^-bits
            if j==0:k=np.tile((k[:,:32]+k[:,32:])/2,(1,2))
            for g in range(G):
                for b,x in enumerate(k[g][FAST if j==0 else P['value'][l][g]].reshape(16,4).sum(1)):loss+=x*4.**-low;q.append((-x*4.**-low,l,g,j,b))
    heapq.heapify(q)
    while used<bits*w.size and q:
        x,l,g,j,b=heapq.heappop(q);w[l,g,j,b]+=1;used+=1;loss+=x*.75
        if w[l,g,j,b]<8:heapq.heappush(q,(x/4,l,g,j,b))
    return w,loss
def upper(A,damp=.01):
    """Upper Cholesky factor of the damped inverse, in row-major order for the solver."""
    k=len(A);A=A.astype('d');return np.ascontiguousarray(np.linalg.cholesky(np.linalg.inv(A+np.eye(k)*(damp*np.trace(A)/k+1e-30))).T,'f')
def coupling(G):
    """Feedback between panels of 32 outputs: G = B D B^T with unit upper block triangular B and block diagonal D. Returns B and the
    diagonal of D, the importance of an output after later panels have corrected what they can of its error."""
    n=len(G);U=np.linalg.cholesky(G[::-1,::-1].astype('d'))[::-1,::-1];d=np.empty(n);B=np.empty((n,n),'f')
    for p in range(0,n,32):u=U[p:p+32,p:p+32];d[p:p+32]=(u*u).sum(1);B[:,p:p+32]=np.linalg.solve(u.T,U[:,p:p+32].T).T
    return B,d
def rounded(W,A,g,delta,jobs=6):
    """W ~ q*a*c with trellis integers q. A: covariance of the inputs. g: importance of the outputs, or their full covariance. Also
    returns the size and the real values before rounding, with the feedback of earlier rows, in units a*c."""
    k,n=W.shape;U=upper(A);B=None
    if g.ndim==2:B,g=coupling(g)
    c=(.5/np.sqrt(g)).astype('f');a=np.maximum(delta*np.diag(U),np.abs(W/c).max(1)/3800).astype('f');W=np.array(W,'f',order='C');q=np.empty((k,n),'i2')
    library().zd_round(ptr(W),k,n,ptr(U),None if B is None else ptr(B),ptr(a),ptr(c),jobs,ptr(q));return q,a,c,pack(q,True,coder=Coder('compact'),size=True),W/a[:,None]/c
def token_table(m,S,P,delta,floor):
    E=m['table'];r=P['resid'];A=(S['head']+S['emb'])[np.ix_(r,r)];g=np.maximum(S['p'],0)+floor;W=E.T[r];a=np.diag(upper(A));o=np.argsort((W*W*(a*a)[:,None]**-1).sum(0)*g,kind='stable')
    q,a,c,size,_=rounded(W[:,o],A,g[o],delta);T=np.empty_like(E);T[np.ix_(o,r)]=(q*a[:,None]*c).T;return dict(q=q,a=a,c=c,order=o,float=T,bytes=size)
def codes(x):
    """UINT8 activations with one range per row, as the engine makes them."""
    lo=np.minimum(x.min(1,keepdims=True),0);hi=np.maximum(x.max(1,keepdims=True),0);s=(hi-lo)/255+1e-30;z=np.round(-lo/s);return (np.clip(np.round(x/s)+z,0,255)-z)*s
def cached(x,shape,w,o):
    """Keys or values [batch, kv, time, 64] as the cache returns them. w: [kv, 16] widths, o: [kv, 64] storage order."""
    y=np.empty_like(x)
    for g in range(x.shape[1]):
        b=np.empty(64);b[o[g]]=np.repeat(w[g],4);step=(shape[g]*2.**(8-b)).astype('f');s=np.abs(x[:,g]/(step*(2.**(b-1)-1)).astype('f')).max(-1,keepdims=True)+1e-30;y[:,g]=np.round(x[:,g]/(step*s))*step*s
    return y
def layers(m,S,P,ids,table,delta,lam=.01,jobs=4,rows=16,log=print):
    """Teacher and student run side by side over all samples. Every product is fitted by least squares to the inputs that the
    student really has, towards the outputs of the teacher (for o and d: whatever brings the residual stream back to the
    teacher), then rounded. The noise of activations and cache is left out: it cannot be corrected and only disturbs the fit."""
    N,T=ids.shape;D=len(m['norm']);net=Net(m,T);A=m['table'][ids];B=table[ids];C=np.empty_like(A);parts=[slice(i,i+rows) for i in range(0,N,rows)];out=[];total=0;pool=ThreadPoolExecutor(jobs);late=None
    def solve(l,i,f):
        """f(part) -> inputs of the student, targets, weight of every token."""
        nonlocal total
        W0=m['layers'][l][i];k,n=W0.shape;a=np.zeros((k,k));b=np.zeros((k,n));sx=np.zeros(k);sy=np.zeros(n);w=0
        def one(c):
            X,Y,s=f(c)
            if s is None:return X.T@X,X.T@Y,X.sum(0,dtype='d'),Y.sum(0,dtype='d'),len(X)
            Z=X*s[:,None];return X.T@Z,Z.T@Y,Z.sum(0,dtype='d'),s@Y,float(s.sum())
        for u in pool.map(one,parts):a+=u[0];b+=u[1];sx+=u[2];sy+=u[3];w+=u[4]
        mx=sx/w;my=sy/w;a=a/w-np.outer(mx,mx);b=b/w-np.outer(mx,my);t=lam*np.trace(a)/k;W=np.linalg.solve(a+np.eye(k)*t,b+t*W0).astype('f')
        ip,op=place(m,P,l,i);q,u,c,size,real=rounded(W[np.ix_(ip,op)],a[np.ix_(ip,ip)],importance(S,l,i,op) if 'G' in S else fisher(S,l,i)[op],delta(l,i) if callable(delta) else delta);total+=size
        R=np.empty_like(W);R[np.ix_(ip,op)]=q*(c*u[:,None]);mx=mx.astype('f');my=my.astype('f');out[-1][i]=dict(q=q,a=u,c=c,mean=mx[ip],bias=my[op],real=real);bias=my-mx@R
        return lambda X:X@R+bias
    flat=lambda x:x.reshape(-1,D);norm=lambda x,n:x/rms(x)*n
    for l,t in enumerate(m['layers']):
        out.append({})
        def first(c):
            x,y=flat(A[c]),flat(B[c])
            if late:y+=late(y)                                                   # the last product of the layer before
            Y=norm(x,t['n1'])@t['a'];x+=net.attend(*net.split(Y))[0]@t['o'];return norm(y,t['n1']),Y,None
        fa=solve(l,'a',first)
        def second(c):x,y=flat(A[c]),flat(B[c]);flat(C[c])[:]=h=net.attend(*net.split(fa(norm(y,t['n1']))))[0];return h,x-y,1/(x*x).mean(1)
        fo=solve(l,'o',second)
        def third(c):x,y=flat(A[c]),flat(B[c]);y+=fo(flat(C[c]));Y=norm(x,t['n2'])@t['m'];x+=gated(Y)[0]@t['d'];return norm(y,t['n2']),Y,None
        fm=solve(l,'m',third);hidden=lambda y,fm=fm,n=t['n2']:gated(fm(norm(y,n)))[0]
        def fourth(c):x,y=flat(A[c]),flat(B[c]);return hidden(y),x-y,1/(x*x).mean(1)
        fd=solve(l,'d',fourth);late=lambda y,h=hidden,f=fd:f(h(y))
        if l%5==4 or l+1==len(m['layers']):log(f"layer {l+1}: {total/1e6:.1f} MB")
    return out,total
def batched(net,a,store=None,batch=16):
    o=[];step=batch*net.T
    for i in range(0,len(a),step):s=net.split(a[i:i+step]);o.append(net.attend(*(store(s) if store else s))[0])
    return np.concatenate(o)
def place(m,P,l,i):
    """Storage order of the inputs and outputs of product i."""
    H,G=m['heads'],m['kv'];r,h,v=P['resid'],P['hidden'][l],P['value'][l];val=lambda j,g:64*j+v[g]
    if i=='a':return r,np.concatenate([64*j+FAST for j in range(H+G)]+[val(H+G+g,g) for g in range(G)])
    if i=='o':return np.concatenate([val(j,j*G//H) for j in range(H)]),r
    if i=='d':return h,r
    n=len(h);return r,np.stack([h.reshape(-1,16),n+h.reshape(-1,16)],1).ravel()    # 16 gate and the 16 matching up columns
def export(path,m,S,P,L,table,w,positions=8192,small=True):
    """Input scales and means go into the normalisation weights, the units of the cache into the columns around it."""
    H,G=m['heads'],m['kv'];r=P['resid'];rec=[]
    for l,x in enumerate(L):
        a,o,g,d=(x[i] for i in PARTS);uk=S['shape'][l,'k'][:,FAST]/127;uv=np.stack([S['shape'][l,'v'][j][P['value'][l][j]] for j in range(G)])/127;unit=np.concatenate([uk[j*G//H] for j in range(H)]+[1/uk[j] for j in range(G)]+[1/uv[j] for j in range(G)])
        up=np.ones(2*len(d['a']));up.reshape(-1,2,16)[:,1]=d['a'].reshape(-1,16);t=m['layers'][l]
        rec.append(dict(m=[(a['q'],a['c']*unit,a['bias']*unit),(o['q'],o['c'],o['bias']),(g['q'],g['c']*up,g['bias']*up),(d['q'],d['c'],d['bias'])],n1=t['n1'][r]*a['a'],z1=a['mean']*a['a'],n2=t['n2'][r]*g['a'],z2=g['mean']*g['a'],
            ao=o['a']*np.concatenate([uv[j*G//H] for j in range(H)]),zo=o['mean']*o['a'],zd=d['mean']*d['a'],cache=w[l]))
    return write_compact(path,dict(table=(table['q'],table['c'],table['order']),input=table['a'],norm=m['norm'][r]*table['a'],layers=rec),positions,m['theta'],small)
def simulate(m,S,P,L,table,w,ids,exact=()):
    """Hidden states of the compressed model in floating point. exact: parts to leave unrounded, among codes, cache."""
    N,T=ids.shape;net=Net(m,T);G=m['kv'];x=table[ids.ravel()]
    def product(l,i,X):
        r=L[l][i];ip,op=place(m,P,l,i);y=np.empty((len(X),len(op)),'f');b=(X[:,ip]-r['mean'])*r['a'];y[:,op]=(b if 'codes' in exact else codes(b))@(r['q']*r['c']).astype('f')+r['bias'];return y
    for l,t in enumerate(m['layers']):
        store=(lambda s:s) if 'cache' in exact else lambda s:(s[0],cached(s[1],S['shape'][l,'k'],w[l,:,0],[FAST]*G),cached(s[2],S['shape'][l,'v'],w[l,:,1],P['value'][l]))
        x=x+product(l,'o',batched(net,product(l,'a',x/rms(x)*t['n1']),store));x=x+product(l,'d',gated(product(l,'m',x/rms(x)*t['n2']))[0])
    return x/rms(x)*m['norm']
