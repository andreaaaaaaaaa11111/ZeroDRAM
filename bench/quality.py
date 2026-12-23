"""Loss, divergence and agreement of weight files against the floating point model, through the real engine.
Usage: quality.py TEACHER(.gguf|.onnx) TOKENS.npz MODEL.zdram ...   TOKENS: named arrays [texts, tokens], -1 after the end."""
import json,struct,sys
import numpy as np
import zerodram as zd
from zerodram.convert import HEADER,need
from zerodram.teacher import Net,load,logprob
def table(m):
    """Scores per unit of the hidden state, [vocab, dim], in the order of token numbers."""
    o=np.empty((m.vocab//32,m.dim//4,32,4),'i2');token,scale=np.empty(m.vocab,'<u4'),np.empty(m.vocab,'f');need(not m.dll.zd_unfold(m.h,-1,0,o.ctypes.data) and not m.dll.zd_names(m.h,token.ctypes.data,scale.ctypes.data),'cannot read the table')
    q=o.transpose(0,2,1,3).reshape(m.vocab,m.dim).astype('f')
    if m.kind=='exact':q+=128-struct.unpack(HEADER,open(m.path,'rb').read(struct.calcsize(HEADER)))[28] # the zero point
    e=np.empty_like(q);e[token]=q*scale[:,None];return e
def states(m,ids,step=256):
    with m.session(len(ids)) as s:return np.concatenate([zd.run([(s,ids[i:i+step])])[0] for i in range(0,len(ids),step)])
def main(teacher,tokens,paths):
    t=load(teacher);sets=np.load(tokens);models=[zd.Model(p,4) for p in paths];W=[table(m) for m in models]
    for name in sets.files:
        docs=[] # [document, model]: sums of loss, loss of the teacher, divergence, agreement; tokens
        for d in sets[name]:
            d=d[d>=0];x,y=d[:-1],d[1:];a=Net(t,len(x)).hidden(x[None]);hs=[states(m,x) for m in models];k=np.zeros((len(models),5));k[:,4]=len(x)
            for i in range(0,len(x),256):
                b=logprob(a[i:i+256],t['table']);p=np.exp(b);j=np.arange(len(b));k[:,1]-=b[j,y[i:i+256]].sum()
                for z,(h,w) in enumerate(zip(hs,W)):q=logprob(h[i:i+256],w);k[z,(0,2,3)]+=-q[j,y[i:i+256]].sum(),(p*(b-q)).sum(),(q.argmax(1)==b.argmax(1)).sum()
            docs.append(k)
        r=np.array(docs);n=r[:,0,4];per=r/n[:,None,None];se=lambda v:round(float(v.std(ddof=1)/len(v)**.5),4)
        for z,m in enumerate(models):
            s=r[:,z].sum(0)/n.sum();o=dict(set=name,model=m.path.name,mb=round(m.bytes/1e6,1),tokens=int(n.sum()),nll=round(s[0],4),dnll=round(s[0]-s[1],4),dnll_se=se(per[:,z,0]-per[:,z,1]),kl=round(s[2],4),kl_se=se(per[:,z,2]),top1=round(s[3],4))
            if z:o['kl_minus_first']=round(s[2]-r[:,0,2].sum()/n.sum(),4);o['its_se']=se(per[:,z,2]-per[:,0,2]);o['nll_minus_first']=round(s[0]-r[:,0,0].sum()/n.sum(),4);o['that_se']=se(per[:,z,0]-per[:,0,0])
            print(json.dumps(o),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3:])
