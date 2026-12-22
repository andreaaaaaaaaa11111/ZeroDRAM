"""Convert an INT8 ONNX export of a small Llama-type model (tested: SmolLM2 135M and 360M) into one .zdram file.
The integers are not changed: every matrix is read back through the C decoder and compared with the source.
Usage: zerodram convert MODEL.onnx OUT.zdram"""
import ctypes as C,hashlib,json,os,struct,sys
from pathlib import Path
import numpy as np
from .tree import pack
PAGE=16384;NAMES=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
def need(ok,message):
    if not ok:raise ValueError(message)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(1<<22):h.update(b)
    return h.hexdigest()
def rotary(positions,theta):
    """Correctly rounded sine and cosine. For theta 1e5 a table of last-bit corrections reproduces ONNX Runtime."""
    f=(1/(np.float32(theta)**(np.arange(0,64,2,dtype='f')/np.float32(64)))).astype('f');a=(np.arange(positions,dtype='f')[:,None]*f[None]).astype('f').astype('d')
    t=np.stack([np.cos(a).astype('f'),np.sin(a).astype('f')])
    if theta==1e5:
        d=np.load(Path(__file__).with_name('rotary.npz'))['ulp'];n=min(positions,d.shape[1]);t.view('i4')[:,:n]+=d[:,:n]
    return t
def divisor(x):
    """Root mean square of every token vector with the addition order of the reference (two registers of four lanes)."""
    p=x*x;a=np.zeros((len(x),8),'f')
    for j in range(0,x.shape[1],8):a+=p[:,j:j+8]
    a=a[:,:4]+a[:,4:];s=(a[:,0]+a[:,1])+(a[:,2]+a[:,3])
    return np.sqrt(s/np.float32(x.shape[1])+np.float32(1e-5))
def source(path):
    """Weights, scales and norms of the export."""
    import onnx
    from onnx import numpy_helper as N
    g=onnx.load(str(path)).graph;ini={t.name:t for t in g.initializer};ops={n.name:n for n in g.node};arr=lambda k:N.to_array(ini[k])
    layers=sum(k.endswith('/self_attn/q_proj/MatMul_quant') for k in ops);need(layers,'not a supported INT8 export: no quantised q_proj products')
    def weight(l,k):
        n=ops[f"/model/layers.{l}/{'self_attn' if k[0] in 'qkvo' else 'mlp'}/{k}/MatMul_quant"];w,z=arr(n.input[1]),arr(n.input[3])
        s=arr(n.input[1].removesuffix('_quantized')+'_scale');need(w.dtype==np.int8 and z.size==1 and not z.any() and s.size==1 and s.dtype==np.float32,'weights must be symmetric INT8 with one scale per matrix')
        return w,s.reshape(())[()]
    e='model.embed_tokens.weight_';table,scale,zero=arr(e+'quantized'),arr(e+'scale'),arr(e+'zero_point');need(table.dtype==np.uint8 and scale.size==1,'the token table must be UINT8 with one scale')
    norm=lambda k:arr(k+'.weight').astype('f')
    return dict(layers=[dict({k:weight(l,k) for k in NAMES},n1=norm(f'model.layers.{l}.input_layernorm'),n2=norm(f'model.layers.{l}.post_attention_layernorm')) for l in range(layers)],
        norm=norm('model.norm'),table=table,scale=scale.reshape(())[()],zero=int(zero.reshape(())))
def interleave(a,b):
    k,n=a.shape;return np.stack([a.reshape(k,n//16,16),b.reshape(k,n//16,16)],2).reshape(k,2*n)
def upward(q):
    """FP32 values that are not below q."""
    q=q*(1+2**-50);n=q.astype('f');return np.where(n.astype('d')<q,np.nextafter(n,np.float32(np.inf)),n).astype('f')
class File:
    """Writes one .zdram file, format 2. The layout is described in src/model.hpp."""
    def __init__(self,path):self.f=open(path,'wb');self.at=PAGE
    def __enter__(self):return self
    def __exit__(self,*_):self.f.close()
    def put(self,a,align=64):
        a=np.ascontiguousarray(a);self.at=(self.at+align-1)//align*align;self.f.seek(self.at);self.f.write(memoryview(a).cast('B'));self.at+=a.nbytes;return self.at-a.nbytes
    def finish(self,kind,dim,hidden,kv,heads,vocab,positions,theta,head,layers):
        cos,sin=rotary(positions,theta);head=dict(head,cos=self.put(cos),sin=self.put(sin))
        rec=[struct.pack('<24q7fi',*[x for y in l['m'] for x in y],*[l.get(k,0) for k in ('n1','z1','n2','z2','ao','zo','zd','cache')],*l.get('scales',[1]*7),0) for l in layers]
        head['layer']=self.put(np.frombuffer(b''.join(rec),'u1'));size=(self.at+PAGE-1)//PAGE*PAGE;self.f.truncate(size);self.f.seek(0)
        self.f.write(struct.pack('<8s23q2f2i',b'ZDARBOR\0',2,kind,len(rec),dim,hidden,kv,heads,vocab,positions,size,*head['table'],
            *[head.get(k,0) for k in ('tnorm','order','place','inv','cos','sin','norm','input','layer')],head.get('scale',1),1e-5,head.get('zero',0),0));return size
def write_compact(path,m,positions=8192,theta=1e5):
    """Write a compact model. A matrix is (q, scale, bias): odd integers [inputs, columns] (or blocks of zeros) with a scale
    and a bias per column. The token table is stored in the given order of tokens and has no bias."""
    D,V=m['table'][0].shape
    with File(path) as f:
        def tree(q,scale,bias=None):
            need(np.abs(q).sum(0,dtype='i8').max()*255<2**31,'weights too large for 32-bit sums')
            return f.put(pack(q,f.put,odd=True).view('u1')),f.put(q.sum(0,dtype='<i4')),f.put(scale.astype('f')),0 if bias is None else f.put(bias.astype('f'))
        q,scale,order=m['table'];place=np.empty(V,'<u4');place[order]=np.arange(V)
        head=dict(table=tree(q,scale),tnorm=f.put(upward(np.sqrt((q.astype('i8')**2).sum(0).astype('d')))),order=f.put(order.astype('<u4')),place=f.put(place),norm=f.put(m['norm'].astype('f')),input=f.put(m['input'].astype('f')))
        rec=[dict(m=[tree(*x) for x in l['m']],cache=f.put(l['cache'].astype('u1')),**{k:f.put(l[k].astype('f')) for k in ('n1','z1','n2','z2','ao','zo','zd')}) for l in m['layers']]
        l=m['layers'][0];kv=len(l['cache']);return f.finish(1,D,l['m'][3][0].shape[0],kv,D//64,V,positions,theta,head,rec)
def convert(path,dest,positions=8192,theta=1e5,log=lambda s:print(s,file=sys.stderr)):
    path,dest=Path(path),Path(dest);m=source(path);D=m['table'].shape[1];V=len(m['table']);first=m['layers'][0]
    heads=first['q_proj'][0].shape[1]//64;kv=first['k_proj'][0].shape[1]//64;hidden=first['gate_proj'][0].shape[1]
    need(heads*64==D and first['q_proj'][0].shape[1]%64==0,'attention heads must have 64 dimensions');need(V%32==0 and hidden%32==0,'unsupported geometry')
    tmp=dest.with_suffix('.tmp')
    with File(tmp) as f:
        tree=lambda w,top=0:(f.put(pack(w,f.put,top).view('u1')),f.put(w.sum(0,dtype='<i4')),0,0)
        c=m['table'].astype('i4')-m['zero'];head=dict(table=tree(c.T,m['zero']-128),tnorm=f.put(upward(np.sqrt((c.astype('i8')**2).sum(1).astype('d')))),
            inv=f.put(divisor((m['table'].astype('f')-np.float32(m['zero']))*m['scale'])),norm=f.put(m['norm']),scale=m['scale'],zero=m['zero']);rec=[]
        for i,l in enumerate(m['layers']):
            w=lambda k:l[k][0]
            t=[tree(x) for x in (np.concatenate([w(k) for k in NAMES[:3]],1),w('o_proj'),interleave(w('gate_proj'),w('up_proj')),w('down_proj'))]
            rec.append(dict(m=t,n1=f.put(l['n1']),n2=f.put(l['n2']),scales=[l[k][1] for k in NAMES]));log(f"layer {i+1}/{len(m['layers'])}")
        size=f.finish(0,D,hidden,kv,heads,V,positions,theta,head,rec)
    verify(tmp,m);raw=sum(w.nbytes for l in m['layers'] for k in NAMES for w in l[k][:1])+m['table'].nbytes
    info=dict(format=2,kind='exact',file=dest.name,bytes=size,sha256=digest(tmp),source=path.name,source_sha256=digest(path),int8_bytes=raw,ratio=round(size/raw,4),layers=len(rec),dim=D,hidden=hidden,kv_heads=kv,vocab=V,positions=positions,rope_theta=theta)
    os.replace(tmp,dest);Path(str(dest)+'.json').write_text(json.dumps(info,indent=1)+'\n');return info
def verify(path,m):
    """Decode every matrix with the engine and compare it with the source."""
    from .core import library
    d=library();h=d.zd_open(str(path).encode(),1,0);need(h,'verification: '+d.zd_error().decode())
    try:
        def check(l,i,w):
            k,n=w.shape;o=np.empty((n//32,k//4,32,4),'i2');need(not d.zd_unfold(h,l,i,o.ctypes.data),'verification');need(np.array_equal(o.transpose(1,3,0,2).reshape(k,n),w),f'verification of layer {l}, matrix {i}')
        check(-1,0,(m['table'].astype('i4')-128).T)
        for l,x in enumerate(m['layers']):
            w=lambda k:x[k][0]
            for i,a in enumerate((np.concatenate([w(k) for k in NAMES[:3]],1),w('o_proj'),interleave(w('gate_proj'),w('up_proj')),w('down_proj'))):check(l,i,a)
    finally:d.zd_close(h)
