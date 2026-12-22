"""Floating point model for the compressor: loading, forward pass and gradients in NumPy. Weights are [inputs, outputs]."""
import struct
import numpy as np
def header(f):
    """Metadata of a GGUF file and its tensors: name, shape, type, offset."""
    kinds={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    if f.read(4)!=b'GGUF':raise ValueError('not a GGUF file')
    _,tensors,keys=struct.unpack('<IQQ',f.read(20))
    def text():n,=struct.unpack('<Q',f.read(8));return f.read(n).decode('utf8','replace')
    def value(t):
        if t==8:return text()
        if t==9:e,n=struct.unpack('<IQ',f.read(12));return [value(e) for _ in range(n)]
        return struct.unpack('<'+kinds[t],f.read(struct.calcsize(kinds[t])))[0]
    meta={}
    for _ in range(keys):k=text();t,=struct.unpack('<I',f.read(4));meta[k]=value(t)
    info=[]
    for _ in range(tensors):n=text();d,=struct.unpack('<I',f.read(4));shape=struct.unpack(f'<{d}Q',f.read(8*d));info.append((n,shape,*struct.unpack('<IQ',f.read(12))))
    return meta,info
def metadata(path):
    with open(path,'rb') as f:return header(f)[0]
def load_gguf(path):
    """Llama-type GGUF files with F32, F16 or Q8_0 tensors and tied embeddings."""
    with open(path,'rb') as f:return tensors(f)
def tensors(f):
    meta,info=header(f);a=meta.get('general.alignment',32);base=(f.tell()+a-1)//a*a;w={}
    for n,shape,t,at in info:
        f.seek(base+at);c=int(np.prod(shape))
        if t==0:x=np.frombuffer(f.read(4*c),'<f4')
        elif t==1:x=np.frombuffer(f.read(2*c),'<f2').astype('f')
        elif t==8:r=np.frombuffer(f.read(c//32*34),np.dtype([('s','<f2'),('q','i1',32)]));x=(r['q'].astype('f')*r['s'].astype('f')[:,None]).ravel()
        else:raise ValueError(f'{n}: only F32, F16 and Q8_0 tensors are supported')
        w[n]=x.reshape(shape[::-1])
    if 'output.weight' in w:raise ValueError('only models with tied embeddings are supported')
    H,G=meta['llama.attention.head_count'],meta['llama.attention.head_count_kv']
    def rotary(x,h):n=x.shape[0];return x.reshape(h,n//h//2,2,-1).swapaxes(1,2).reshape(n,-1) # pairs (d, d+32)
    L=[]
    for l in range(meta['llama.block_count']):
        g=lambda k:w[f'blk.{l}.{k}.weight']
        L.append(dict(a=np.concatenate([rotary(g('attn_q'),H).T,rotary(g('attn_k'),G).T,g('attn_v').T],1),o=g('attn_output').T.copy(),m=np.concatenate([g('ffn_gate').T,g('ffn_up').T],1),d=g('ffn_down').T.copy(),n1=g('attn_norm'),n2=g('ffn_norm')))
    return dict(layers=L,norm=w['output_norm.weight'],table=w['token_embd.weight'].copy(),heads=H,kv=G,theta=float(meta.get('llama.rope.freq_base',1e4)))
def load_onnx(path):
    from .convert import source,NAMES
    m=source(path);f=lambda l,k:l[k][0].astype('f')*l[k][1];q,k,v,o,g,u,d=NAMES
    L=[dict(a=np.concatenate([f(l,q),f(l,k),f(l,v)],1),o=f(l,o),m=np.concatenate([f(l,g),f(l,u)],1),d=f(l,d),n1=l['n1'],n2=l['n2']) for l in m['layers']];D=m['table'].shape[1]
    return dict(layers=L,norm=m['norm'],table=(m['table'].astype('f')-m['zero'])*m['scale'],heads=D//64,kv=m['layers'][0][k][0].shape[1]//64,theta=1e5)
def load(path):return (load_onnx if str(path).endswith('.onnx') else load_gguf)(path)
def rms(x):return np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)
def gated(a):
    """silu(gate)*up, its derivatives with respect to gate and up."""
    n=a.shape[-1]//2;g,u=a[...,:n],a[...,n:];s=1/(1+np.exp(-np.clip(g,-60,60)));t=g*s;return t*u,s*(1+g*(1-s))*u,t
class Net:
    """x: residual [batch*time, dim]. A layer has four products, a (Q, K, V), o, m (gate, up) and d."""
    def __init__(self,m,time):
        self.m,self.H,self.G,self.T=m,m['heads'],m['kv'],time;self.D=len(m['norm']);f=1/m['theta']**(np.arange(0,64,2)/64);a=np.arange(time)[:,None]*f
        self.c,self.s=np.cos(a).astype('f'),np.sin(a).astype('f');self.mask=np.triu(np.full((time,time),-1e30,'f'),1);self.cut=[self.H*64,(self.H+self.G)*64]
    def heads(self,x,h):return x.reshape(-1,self.T,h,64).swapaxes(1,2)
    def flat(self,x):return x.swapaxes(1,2).reshape(x.shape[0]*self.T,-1)
    def turn(self,x,back=False):u,v,c,s=x[...,:32],x[...,32:],self.c,-self.s if back else self.s;return np.concatenate([u*c-v*s,v*c+u*s],-1)
    def split(self,a):
        q,k,v=np.split(a,self.cut,1);return self.turn(self.heads(q,self.H)),self.turn(self.heads(k,self.G)),self.heads(v,self.G)
    def attend(self,q,k,v):
        R=self.H//self.G;a=np.matmul(q,np.repeat(k,R,1).swapaxes(-1,-2))*.125;a+=self.mask;a-=a.max(-1,keepdims=True);np.exp(a,out=a);a/=a.sum(-1,keepdims=True);return self.flat(np.matmul(a,np.repeat(v,R,1))),a
    def attend_back(self,g,q,k,v,a):
        """Gradients of the rotated queries and keys and of the values."""
        R=self.H//self.G;B=len(q);g=self.heads(g,self.H);sum_=lambda x:x.reshape(B,self.G,R,self.T,64).sum(2)
        gv=sum_(np.matmul(a.swapaxes(-1,-2),g));s=np.matmul(g,np.repeat(v,R,1).swapaxes(-1,-2));s=a*(s-(s*a).sum(-1,keepdims=True))*.125
        return np.matmul(s,np.repeat(k,R,1)),sum_(np.matmul(s.swapaxes(-1,-2),q)),gv
    def layer(self,l,x,keep=False):
        w=self.m['layers'][l];r1=rms(x);b=x/r1*w['n1'];q,k,v=self.split(b@w['a']);o,a=self.attend(q,k,v);y=x+o@w['o'];r2=rms(y);n=y/r2*w['n2'];h,dg,du=gated(n@w['m']);z=y+h@w['d']
        return (z,dict(x=x,r1=r1,a=b,q=q,k=k,v=v,p=a,o=o,y=y,r2=r2,m=n,dg=dg,du=du,d=h)) if keep else z
    @staticmethod
    def norm_back(g,x,r,n):t=g*n/r;return t-x/(r*r)*(t*x).mean(-1,keepdims=True)
    def back(self,l,g,c,out):
        """g: gradient of the layer output. out(product, gradient) and out('cache', (keys, values)) receive the inner gradients."""
        w=self.m['layers'][l];out('d',g);t=g@w['d'].T;t=np.concatenate([t*c['dg'],t*c['du']],1);out('m',t);g=g+self.norm_back(t@w['m'].T,c['y'],c['r2'],w['n2']);out('o',g)
        gq,gk,gv=self.attend_back(g@w['o'].T,c['q'],c['k'],c['v'],c['p']);out('cache',(gk,gv));t=np.concatenate([self.flat(self.turn(gq,True)),self.flat(self.turn(gk,True)),self.flat(gv)],1);out('a',t)
        return g+self.norm_back(t@w['a'].T,c['x'],c['r1'],w['n1'])
    def hidden(self,ids):
        x=self.m['table'][ids.ravel()]
        for l in range(len(self.m['layers'])):x=self.layer(l,x)
        return x/rms(x)*self.m['norm']
def logprob(h,table):
    z=h@table.T;z-=z.max(1,keepdims=True);return z-np.log(np.exp(z).sum(1,keepdims=True))
