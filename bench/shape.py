"""A file with the shape of a larger model, to measure memory, reads and speed without its weights. The integers are blocks of an
existing compact file in random order, so they take the same number of bits per weight. What such a file writes has no meaning.
Usage: shape.py MODEL.zdram OUT.zdram [dim hidden layers kv vocab]   default: the shape of SmolLM2 1.7B"""
import sys,time
import numpy as np
import zerodram as zd
from zerodram.convert import write_compact
def main(source,dest,dim=2048,hidden=8192,layers=24,kv=32,vocab=49152,different=3):
    rng=np.random.default_rng(0);heads=dim//64;f=lambda *s:rng.normal(size=s).astype('f');half=lambda x:(np.asarray(x,'d')/float(np.abs(x).max())).astype('f2').astype('f')*np.float32(np.abs(x).max())
    with zd.Model(source,1) as m:
        need={-1:(m.dim,m.vocab),0:(m.dim,(m.heads+2*m.kv_heads)*64),1:(m.dim,m.dim),2:(m.dim,2*m.hidden),3:(m.hidden,m.dim)}
        def blocks(l,i,k,n): # blocks of 4 inputs x 32 columns keep the rules of the trellis and their size
            a,b=need[-1 if l<0 else i];x=np.empty((b//32,a//4,32,4),'i2')
            if m.dll.zd_unfold(m.h,l,i,x.ctypes.data):raise SystemExit('cannot read '+source)
            return x[rng.integers(0,b//32,n//32)][:,rng.integers(0,a//4,k//4)].transpose(1,3,0,2).reshape(k,n)
        def matrix(l,i,k,n,size):q=blocks(l,i,k,n);s=(q.astype('i4')**2).sum(0,dtype='i8');return q,half(size*np.exp(.2*f(n))/np.sqrt(s+1.)),half(.05*f(n))
        def layer(l):
            x=[matrix(l,0,dim,(heads+2*kv)*64,1.5),matrix(l,1,dim,dim,.5),matrix(l,2,dim,2*hidden,1.5),matrix(l,3,hidden,dim,.5)]
            return dict(m=x,cache=np.full((kv,2,16),5),**{i:half(np.exp(.2*f(dim)) if i in ('n1','n2','ao') else .05*f(hidden if i=='zd' else dim)) for i in ('n1','z1','n2','z2','ao','zo','zd')})
        some=[layer(i*m.layers//different) for i in range(different)];q=blocks(-1,0,dim,vocab);u=half(1/np.sqrt((q.astype('i4')**2).sum(0,dtype='i8')+1.))
    t=time.time();size=write_compact(dest,dict(table=(q,u,rng.permutation(vocab)),norm=np.exp(.2*f(dim)),input=np.exp(.2*f(dim)),layers=[some[i%different] for i in range(layers)]),
        note=dict(kind='shape',source='random order of blocks of another model: for measurements only, its output has no meaning'))
    n=layers*(dim*(heads+2*kv)*64+dim*dim+3*dim*hidden)+dim*vocab;print(f'{n/1e9:.3f} billion weights, {size/1e6:.1f} MB, {size*8/n:.2f} bits per weight, {time.time()-t:.0f} s')
if __name__=='__main__':main(*sys.argv[1:3],*map(int,sys.argv[3:]))
