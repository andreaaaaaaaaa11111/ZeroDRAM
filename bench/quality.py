"""Loss, divergence and agreement of weight files against the floating point model, through the real engine.
Usage: quality.py TEACHER(.gguf|.onnx) TOKENS.npz MODEL.zdram ...   TOKENS: named arrays [texts, tokens], -1 after the end."""
import json,struct,sys
import numpy as np
import zerodram as zd
from zerodram.convert import HEADER
from zerodram.teacher import Net,load,logprob
def table(m):
    """Scores per unit of the hidden state, [vocab, dim], in the order of token numbers."""
    o=np.empty((m.vocab//32,m.dim//4,32,4),'i2');m.dll.zd_unfold(m.h,-1,0,o.ctypes.data);q=o.transpose(0,2,1,3).reshape(m.vocab,m.dim).astype('f');f=struct.unpack(HEADER,open(m.path,'rb').read(struct.calcsize(HEADER)))
    if m.kind=='exact':return (q+128-f[32])*np.float32(f[30])
    at=lambda o,t:np.fromfile(m.path,t,m.vocab,offset=o);e=np.empty_like(q);e[at(f[20],'<u2' if m.vocab<=65536 else '<u4')]=q*(at(f[14],'<f2').astype('f')*np.float32(f[16]))[:,None];return e
def states(m,ids,step=256):
    with m.session(len(ids)) as s:return np.concatenate([zd.run([(s,ids[i:i+step])])[0] for i in range(0,len(ids),step)])
def main(teacher,tokens,paths):
    t=load(teacher);sets=np.load(tokens);models=[zd.Model(p,4) for p in paths];W=[table(m) for m in models]
    for name in sets.files:
        r=np.zeros((len(models)+1,3));n=0;docs=[]
        for d in sets[name]:
            d=d[d>=0];x,y=d[:-1],d[1:];a=Net(t,len(x)).hidden(x[None]);hs=[states(m,x) for m in models];k=np.zeros((len(models)+1,3))
            for i in range(0,len(x),256):
                b=logprob(a[i:i+256],t['table']);p=np.exp(b);j=np.arange(len(b));k[0]+=[-b[j,y[i:i+256]].sum(),0,len(b)]
                for z,(h,w) in enumerate(zip(hs,W)):q=logprob(h[i:i+256],w);k[z+1]+=[-q[j,y[i:i+256]].sum(),(p*(b-q)).sum(),(q.argmax(1)==b.argmax(1)).sum()]
            r+=k;n+=len(x);docs.append(k[1:,1]/len(x))
        for z,m in enumerate(models):e=np.array(docs)[:,z];print(json.dumps(dict(set=name,model=m.path.name,mb=round(m.bytes/1e6,1),tokens=n,nll=round(r[z+1,0]/n,4),dnll=round((r[z+1,0]-r[0,0])/n,4),kl=round(r[z+1,1]/n,4),se=round(float(e.std(ddof=1)/len(e)**.5),4),top1=round(r[z+1,2]/n,4))),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3:])
