"""Convert an INT8 ONNX export of a small Llama-type model (tested: SmolLM2 135M and 360M) into one .zdram file.
The integers are not changed: every matrix is read back through the C decoder and compared with the source.
The tokenizer of the release (tokenizer.json, tokenizer_config.json) becomes part of the file."""
import hashlib,json,os,struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .tree import PANEL,Coder,pack
HEAD=4096;NAMES=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
def need(ok,message):
    if not ok:raise ValueError(message)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(1<<22):h.update(b)
    return h.hexdigest()
def seal(path):
    """Write the checksum into the header of a finished file."""
    with open(path,'r+b') as f:
        top=bytearray(f.read(HEAD));top[DIGEST:DIGEST+32]=bytes(32);h=hashlib.sha256(top)
        while b:=f.read(1<<22):h.update(b)
        f.seek(DIGEST);f.write(h.digest())
def rotary(positions,theta):
    """Correctly rounded sine and cosine. For theta 1e5 a table of last-bit corrections reproduces ONNX Runtime."""
    f=(1/(np.float32(theta)**(np.arange(0,64,2,dtype='f')/np.float32(64)))).astype('f');a=(np.arange(positions,dtype='f')[:,None]*f[None]).astype('f').astype('d')
    t=np.stack([np.cos(a).astype('f'),np.sin(a).astype('f')])
    if theta==1e5:
        d=np.load(Path(__file__).with_name('rotary.npz'))['ulp'];n=min(positions,d.shape[1]);t.view('i4')[:,:n]+=d[:,:n]
    return t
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
def norms(q):
    """Lengths of the columns in half precision, never too small."""
    x=np.sqrt((q.astype('i8')**2).sum(0).astype('d'))*(1+2**-50);n=x.astype('<f2');return np.where(n.astype('d')<x,np.nextafter(n,np.float16(np.inf)),n).astype('<f2')
HEADER='<8s12q'+'q2f'+'10q2f2i32s';DIGEST=struct.calcsize(HEADER)-32;LAYER='<'+'q2f'*4+'2q7fi';VECTORS=('n1','z1','n2','z2','ao','zo','zd')
class File:
    """Writes one .zdram file, format 5. The layout is described in src/model.hpp."""
    def __init__(self,path):self.path=path;self.f=open(path,'wb');self.at=HEAD;self.small=0
    def __enter__(self):return self
    def __exit__(self,*_):self.f.close()
    def put(self,a,align=64):
        a=np.frombuffer(a,'u1') if isinstance(a,bytes) else np.ascontiguousarray(a);self.at=(self.at+align-1)//align*align;self.f.seek(self.at);self.f.write(memoryview(a).cast('B'));self.at+=a.nbytes;return self.at-a.nbytes
    def trees(self,trees,fronts,kind,small,jobs=4):
        """Write all weight matrices, the token table first, then those of the layers in the order of their use. trees: arguments
        of pack. fronts: the vectors of every layer, written before its first matrix. Returns one directory offset per matrix, the
        offset of the codes and those of the vectors. Everything else follows."""
        with ThreadPoolExecutor(jobs) as e:
            coder=Coder(kind).train(trees,e.map) if small else None;out=[];front=[]
            for i,(o,d) in enumerate(e.map(lambda t:pack(*t,coder=coder),trees)):
                if i%4==1:front.append(self.put(fronts[i//4]))
                at=self.put(o,16)
                if small:d=d+at
                else:d['at']+=at
                out.append(d)
        self.at=self.small=(self.at+63)//64*64;return [self.put(d.view('u1')) for d in out],self.put(np.concatenate([coder.lengths.ravel(),coder.classes])) if small else 0,front
    def finish(self,kind,small,dim,hidden,kv,heads,vocab,positions,theta,head,layers,text=None,note=None):
        head=dict(head);n=(positions+15)//16*16
        if kind:t=rotary(128*(positions+127)//128,theta)[:,np.r_[:128,:positions:128]];head.update(cos=self.put(t[0]),sin=self.put(t[1]))
        rec=[struct.pack(LAYER,*[x for y in l['m'] for x in y],l['front'],l.get('cache',0),*l.get('scales',[1]*7),0) for l in layers];head['layer']=self.put(b''.join(rec))
        if text:head['text']=self.put(text)
        if note:b=json.dumps(note,ensure_ascii=False).encode();head['note']=self.put(struct.pack('<I',len(b))+b)
        if not kind:head['turn']=self.put(rotary(n,theta).reshape(2,n//16,16,32).transpose(1,0,3,2),16384) # the last item: with a memory limit only the beginning is read
        size=(self.at+1024+4095)//4096*4096;self.f.truncate(size);self.f.seek(0) # room for reads beyond the last item
        self.f.write(struct.pack(HEADER,b'ZDARBOR\0',5,kind,int(small),len(rec),dim,hidden,kv,heads,vocab,positions,size,self.small,*head['table'],
            *[head.get(k,0) for k in ('codes','place','norm','input','cos','sin','turn','layer','text','note')],head.get('scale',1),1e-5,head.get('zero',0),0,bytes(32)));self.f.flush();seal(self.path);return size
def halves(x):
    """Half precision numbers and their unit."""
    u=float(np.abs(x).max()) or 1.;return (np.asarray(x,'d')/u).astype('<f2'),u
def side(*columns):
    """The numbers of the columns, 32 of every kind, as bytes [panels, bytes]."""
    return np.concatenate([c.reshape(len(c)//32,32).view('u1') for c in columns],1)
def write_compact(path,m,positions=8192,theta=1e5,small=True,text=None,note=None):
    """Write a compact model. A matrix is (q, scale, bias): trellis integers [inputs, columns] with a scale and a bias per
    column. The token table is stored in the given order of tokens and has no bias. small: coded storage."""
    D,V=m['table'][0].shape;every=[m['table']]+[x for l in m['layers'] for x in l['m']]
    path=Path(path);tmp=path.with_suffix('.tmp')
    for x in every:need(np.abs(x[0].astype('i4')).sum(0,dtype='i8').max()*255<2**31,'weights too large for 32-bit sums')
    q,scale,order=m['table'];place=np.empty(V,'<u4');place[order]=np.arange(V);c,unit=halves(scale);trees=[(q,True,0,side(norms(q),c,order.astype('<u2'),*([(order>>16).astype('<u2')] if V>65536 else [])))];units=[(unit,1.)]
    for w,scale,bias in every[1:]:c,u=halves(scale);b,v=halves(bias);trees.append((w,True,0,side(c,b)));units.append((u,v))
    with File(tmp) as f:
        at,codes,front=f.trees(trees,[np.concatenate([np.asarray(l[k],'<f2') for k in VECTORS]) for l in m['layers']],'compact',small);at=[(t,*u) for t,u in zip(at,units)]
        head=dict(table=at[0],codes=codes,place=f.put(place.astype('<u2' if V<=65536 else '<u4')),norm=f.put(m['norm'].astype('f')),input=f.put(m['input'].astype('f')))
        rec=[dict(m=at[4*i+1:4*i+5],front=front[i],cache=f.put(l['cache'].astype('u1'))) for i,l in enumerate(m['layers'])]
        l=m['layers'][0];kv=len(l['cache']);size=f.finish(1,small,D,l['m'][3][0].shape[0],kv,D//64,V,positions,theta,head,rec,text,note)
    verify(tmp,q,[[x[0] for x in l['m']] for l in m['layers']]);os.replace(tmp,path);return size
def read_compact(path):
    """The arguments of write_compact from a compact file, number by number."""
    from .core import Model
    raw=np.memmap(path,'u1','r');h=struct.unpack(HEADER,raw[:struct.calcsize(HEADER)].tobytes());need(h[1:3]==(5,1),'not a compact file of this version')
    L,D,M,G,H,V,positions=h[4:11];place,norm,inputs=h[17:20];layer,text,note=h[23:26];get=lambda at,n,kind:np.frombuffer(raw[at:at+n*np.dtype(kind).itemsize].tobytes(),kind)
    with Model(path,1) as m:
        def ints(l,i,k,n):x=np.empty((n//32,k//4,32,4),'i2');need(not m.dll.zd_unfold(m.h,l,i,x.ctypes.data),'cannot read the weights');return x.transpose(1,3,0,2).reshape(k,n)
        def numbers(tree,n,lead): # what lies before the panels
            step=8 if h[3] else PANEL.itemsize;at=raw[tree:tree+n//32*step].reshape(-1,step)[:,:8].copy().view('<i8')[:,0]-lead;return np.stack([get(a,lead//2,'<f2') for a in at])
        t=h[13];wide=V>65536;x=numbers(t,V,256 if wide else 192);order=x[:,64:].copy().view('<u2').astype('i8');order=order[:,:32]+(order[:,32:]<<16 if wide else 0);out=dict(table=(ints(-1,0,D,V),x[:,32:64].reshape(-1).astype('d')*h[14],order.reshape(-1)),norm=get(norm,D,'<f4'),input=get(inputs,D,'<f4'),layers=[])
        size=struct.calcsize(LAYER)
        for l in range(L):
            y=struct.unpack(LAYER,raw[layer+l*size:layer+(l+1)*size].tobytes());o=dict(m=[],cache=get(y[13],G*32,'u1').reshape(G,2,16));v=get(y[12],6*D+M,'<f2')
            for i,(k,n) in enumerate(((D,(H+2*G)*64),(D,D),(D,2*M),(M,D))):q=y[3*i:3*i+3];x=numbers(q[0],n,128);o['m'].append((ints(l,i,k,n),x[:,:32].reshape(-1).astype('d')*q[1],x[:,32:].reshape(-1).astype('d')*q[2]))
            for i,k in enumerate(VECTORS):o[k]=v[i*D:(i+1)*D] if i<6 else v[6*D:]
            out['layers'].append(o)
        info=m.note()
    n=struct.unpack('<6i',raw[text:text+24].tobytes())[5] if text else 0;return out,positions,raw[text:text+n].tobytes() if text else None,info
def convert(path,dest,positions=8192,theta=1e5,small=False,text=None,note=None):
    """small: coded storage, smaller and slower. text: see text.py. note: what `info` shows, for example the licence of the model."""
    path,dest=Path(path),Path(dest);m=source(path);D=m['table'].shape[1];V=len(m['table']);first=m['layers'][0]
    heads=first['q_proj'][0].shape[1]//64;kv=first['k_proj'][0].shape[1]//64;hidden=first['gate_proj'][0].shape[1]
    need(heads*64==D and first['q_proj'][0].shape[1]%64==0,'attention heads must have 64 dimensions');need(V%32==0 and hidden%32==0,'unsupported geometry')
    tmp=dest.with_suffix('.tmp');note=dict(kind='exact',source=path.name,source_sha256=digest(path),int8_bytes=sum(l[k][0].nbytes for l in m['layers'] for k in NAMES)+m['table'].nbytes,**note or {})
    w=[(np.concatenate([l[k][0] for k in NAMES[:3]],1),l['o_proj'][0],interleave(l['gate_proj'][0],l['up_proj'][0]),l['down_proj'][0]) for l in m['layers']];c=m['table'].astype('i2')-np.int16(m['zero'])
    with File(tmp) as f:
        at,codes,front=f.trees([(c.T,False,m['zero']-128,side(norms(c.T)))]+[(x,False) for l in w for x in l],[np.concatenate([l['n1'],l['n2']]) for l in m['layers']],'exact',small);at=[(t,1.,1.) for t in at]
        head=dict(table=at[0],codes=codes,norm=f.put(m['norm']),scale=m['scale'],zero=m['zero'])
        rec=[dict(m=at[4*i+1:4*i+5],front=front[i],scales=[l[k][1] for k in NAMES]) for i,l in enumerate(m['layers'])]
        size=f.finish(0,small,D,hidden,kv,heads,V,positions,theta,head,rec,text,note)
    verify(tmp,(m['table'].astype('i2')-128).T,w);os.replace(tmp,dest);return dict(note,bytes=size,ratio=round(size/note['int8_bytes'],4))
def verify(path,table,layers):
    """Decode every matrix with the engine and compare it with the source: table [dimensions, tokens] and four matrices per layer."""
    from .core import library
    d=library();h=d.zd_open(str(path).encode(),1,0,0);need(h,'verification: '+d.zd_error().decode())
    def check(j):
        l,i,w=j;k,n=w.shape;o=np.empty((n//32,k//4,32,4),'i2');need(not d.zd_unfold(h,l,i,o.ctypes.data),'verification')
        for p in range(n//32):need(np.array_equal(o[p].transpose(0,2,1).reshape(k,32),w[:,32*p:32*p+32]),f'verification of layer {l}, matrix {i}')
    try:
        with ThreadPoolExecutor(4) as e:list(e.map(check,[(-1,0,table)]+[(l,i,w) for l,x in enumerate(layers) for i,w in enumerate(x)]))
    finally:d.zd_close(h)
