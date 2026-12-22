"""Models and sessions on top of the C library. Sessions are thread-safe; calls on one session run one at a time."""
import ctypes as C,hashlib,json,os,sys,threading
from pathlib import Path
import numpy as np
V,I=C.c_void_p,C.c_int
NEON,SCALAR,FAULT=1,2,4
class Error(RuntimeError):pass
class Cancelled(Error):pass
class Lane(C.Structure):_fields_=[('session',V),('token',C.c_int64),('hidden',V)]
_dll=None
def library():
    global _dll
    if _dll is None:
        name='libzerodram.'+('dylib' if sys.platform=='darwin' else 'so');path=os.environ.get('ZERODRAM_LIBRARY') or Path(__file__).with_name(name)
        if not Path(path).exists():raise Error(f'{name} is missing: run ./build.sh first')
        d=C.CDLL(str(path))
        for name,res,*args in [('error',C.c_char_p),('open',V,C.c_char_p,I,I),('close',None,V),('info',I,V,V),('tier',C.c_char_p,V),('session_open',V,V,I),('session_close',None,V),('fork',V,V),
                ('length',I,V),('truncate',I,V,I),('append',I,V,V,I,I,V,V),('run',I,V,I),('select',I,V,V,I,I,V,V),('scores',I,V,V,V),('export_kv',I,V,I,I,V),('unfold',I,V,I,I,V),('stats',I,V,V),('round',None,V,I,I,V,V,V,V,I,V),('pack',C.c_int64,V,I,I,I,I,V,V,C.c_int64,V,V,V)]:
            f=getattr(d,'zd_'+name);f.restype=res;f.argtypes=args
        _dll=d
    return _dll
def check(status):
    if status:
        m=library().zd_error().decode();raise (Cancelled if m=='cancelled' else Error)(m)
class Cancel:
    """Set from any thread to stop a running append. The session keeps its previous length."""
    def __init__(self):self.flag=C.c_int32(0)
    def set(self):self.flag.value=1
class Model:
    """Read-only weights, shared by all sessions. threads: used by one call; the result never depends on it."""
    def __init__(self,path,threads=None,flags=0,verify=True):
        self.path=Path(path);info=Path(str(path)+'.json')
        if verify:
            if not info.exists():raise Error(f'{info} is missing: convert the model again or pass verify=False')
            h=hashlib.sha256()
            with open(path,'rb') as f:
                while b:=f.read(1<<22):h.update(b)
            if h.hexdigest()!=json.loads(info.read_text())['sha256']:raise Error('the weight file does not match its checksum')
        self.dll=library();self.threads=threads or min(4,os.cpu_count() or 1);self.h=self.dll.zd_open(str(path).encode(),self.threads,flags)
        if not self.h:raise Error(self.dll.zd_error().decode())
        a=np.zeros(10,'i8');self.dll.zd_info(self.h,a.ctypes.data)
        self.layers,self.dim,self.hidden,self.kv_heads,self.heads,self.vocab,self.positions,self.bytes,kind,cache=a.tolist();self.kind=('exact','compact')[kind];self.cache_bytes=cache/32;self.tier=self.dll.zd_tier(self.h).decode()
    def session(self,capacity=2048,domain='row'):return Session(self,capacity,domain)
    def select(self,hidden,k=1):
        """The k best tokens and scores of each row, identical to scoring the whole vocabulary."""
        x=np.ascontiguousarray(np.atleast_2d(hidden),'f')
        if x.shape[1]!=self.dim or not len(x):raise Error('invalid state')
        i=np.empty((len(x),k),'u4');s=np.empty((len(x),k),'f');check(self.dll.zd_select(self.h,x.ctypes.data,len(x),k,i.ctypes.data,s.ctypes.data));return i,s
    def scores(self,hidden):
        x=np.ascontiguousarray(hidden,'f').reshape(self.dim);o=np.empty(self.vocab,'f');self.dll.zd_scores(self.h,x.ctypes.data,o.ctypes.data);return o
    def stats(self):
        a=np.zeros(8,'i8');self.dll.zd_stats(self.h,a.ctypes.data);return dict(zip(('mapped','scratch','scratch_sets','selections','exact_scores'),a.tolist()))
    def close(self):
        if self.h:self.dll.zd_close(self.h);self.h=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
class Session:
    """Token history of one conversation. domain='row' (default) gives results that do not depend on how the
    tokens are split into calls. domain='prompt' reproduces the quantisation of the original ONNX graph."""
    def __init__(self,model,capacity=2048,domain='row',handle=None):
        if domain not in ('row','prompt'):raise Error('domain must be row or prompt')
        self.model,self.capacity,self.domain,self.dll,self.lock=model,capacity,domain,model.dll,threading.RLock()
        if not model.h:raise Error('the model is closed')
        self.h=handle or self.dll.zd_session_open(model.h,capacity)
        if not self.h:raise Error(self.dll.zd_error().decode())
    def _live(self):
        if not self.h:raise Error('the session is closed')
    def __len__(self):
        with self.lock:self._live();return self.dll.zd_length(self.h)
    def append(self,ids,cancel=None):
        """Append tokens and return the hidden state of the last one. A failed or cancelled call changes nothing."""
        a=np.asarray(ids)
        if a.ndim!=1 or a.dtype.kind not in 'iu' or not len(a):raise Error('expected a list of token numbers')
        a=np.ascontiguousarray(a,'i8');x=np.empty(self.model.dim,'f')
        with self.lock:self._live();check(self.dll.zd_append(self.h,a.ctypes.data,len(a),self.domain=='prompt',x.ctypes.data,C.addressof(cancel.flag) if cancel else None))
        return x
    def rewind(self,n):
        with self.lock:self._live();check(self.dll.zd_truncate(self.h,n))
    def fork(self):
        """Independent session with the same history. On macOS memory is shared until one side writes."""
        with self.lock:
            self._live();h=self.dll.zd_fork(self.h)
            if not h:raise Error(self.dll.zd_error().decode())
            return Session(self.model,self.capacity,self.domain,h)
    def kv(self):
        m=self.model;n=len(self);o=np.empty((m.layers,2,m.kv_heads,n,64),'f')
        with self.lock:
            self._live()
            for l in range(m.layers):
                for v in (0,1):check(self.dll.zd_export_kv(self.h,l,v,o[l,v].ctypes.data))
        return o
    def close(self):
        with self.lock:
            if self.h:self.dll.zd_session_close(self.h);self.h=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
def run(jobs):
    """jobs: [(session, tokens)], at most 256 tokens in total. One pass over the weights for all rows. Returns one
    [tokens, dim] array per job, equal to appending the tokens one at a time. A session may appear once."""
    n=sum(len(t) for _,t in jobs)
    if not 0<n<=256 or any(not len(t) for _,t in jobs) or len({id(s) for s,_ in jobs})!=len(jobs):raise Error('expected 1 to 256 tokens and distinct sessions')
    lanes=(Lane*n)();out=[];i=0;held=[]
    try:
        for s in sorted((s for s,_ in jobs),key=id):s.lock.acquire();held.append(s)   # one global order: no deadlock
        for s,ids in jobs:
            s._live();x=np.empty((len(ids),s.model.dim),'f');out.append(x)
            for j,t in enumerate(ids):lanes[i]=Lane(s.h,int(t),x[j:].ctypes.data);i+=1
        check(held[0].dll.zd_run(lanes,n));return out
    finally:
        for s in held:s.lock.release()
