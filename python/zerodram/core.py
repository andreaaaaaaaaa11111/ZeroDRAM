"""Models and sessions on top of the C library. Sessions are thread-safe; calls on one session run one at a time."""
import ctypes as C,json,os,sys,threading
from pathlib import Path
import numpy as np
V,I=C.c_void_p,C.c_int
NEON,SCALAR,FAULT,DISK=1,2,4,8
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
        for name,res,*args in [('error',C.c_char_p),('open',V,C.c_char_p,I,I,C.c_int64),('close',None,V),('info',I,V,V),('tier',C.c_char_p,V),('session_open',V,V,I),('session_close',None,V),('fork',V,V),
                ('length',I,V),('size',C.c_int64,V),('guess',C.c_int64,V,V,C.c_int64,V),('truncate',I,V,I),('append',I,V,V,I,I,V,V),('run',I,V,I),('select',I,V,V,I,I,I,V,V),('scores',I,V,V,V),('export_kv',I,V,I,I,V),('unfold',I,V,I,I,V),('stats',I,V,V),('encode',C.c_int64,V,C.c_char_p,C.c_int64,I,V,C.c_int64),('decode',C.c_int64,V,V,C.c_int64,V,C.c_int64),('chat',C.c_int64,V,V,V,I,V,C.c_int64),('note',C.c_char_p,V),('names',I,V,V,V),('round',None,V,I,I,V,V,V,I,V),('pack',C.c_int64,V,I,I,I,I,V,V,V,I,C.c_int64,V,V,V)]:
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
    def __init__(self,path,threads=None,flags=0,memory=0):
        """memory: 0, or a limit in bytes for weights and working space; the other weights are read from the file in every pass.
        flags=DISK: conversations stay in an encrypted temporary file."""
        self.path=Path(path);self.dll=library();self.threads=threads or min(4,os.cpu_count() or 1);self.h=self.dll.zd_open(str(path).encode(),self.threads,flags,int(memory))
        if not self.h:raise Error(self.dll.zd_error().decode())
        a=np.zeros(10,'i8');self.dll.zd_info(self.h,a.ctypes.data)
        self.layers,self.dim,self.hidden,self.kv_heads,self.heads,self.vocab,self.positions,self.bytes,kind,cache=a.tolist();self.kind=('exact','compact')[kind];self.cache_bytes=cache/32;self.tier=self.dll.zd_tier(self.h).decode()
    def session(self,capacity=2048,domain='row'):return Session(self,capacity,domain)
    def select(self,hidden,k=1,exact=True):
        """The k best tokens and scores of each row, identical to scoring the whole vocabulary. exact=False: quick scores for sampling."""
        x=np.ascontiguousarray(np.atleast_2d(hidden),'f')
        if x.shape[1]!=self.dim or not len(x):raise Error('invalid state')
        i=np.empty((len(x),k),'u4');s=np.empty((len(x),k),'f');check(self.dll.zd_select(self.h,x.ctypes.data,len(x),k,exact,i.ctypes.data,s.ctypes.data));return i,s
    def scores(self,hidden):
        x=np.ascontiguousarray(hidden,'f').reshape(self.dim);o=np.empty(self.vocab,'f');check(self.dll.zd_scores(self.h,x.ctypes.data,o.ctypes.data));return o
    def _text(self,f,kind,size):
        while True: # the first guess of the size is nearly always enough
            a=np.empty(size,kind);n=f(a.ctypes.data,size)
            if n<0:raise Error(self.dll.zd_error().decode())
            if n<=size:return a[:n]
            size=n
    def encode(self,text,special=False):
        """Token numbers of a text. special: strings such as <|im_end|> count as the token of that name."""
        b=text.encode('utf8','surrogatepass') if isinstance(text,str) else bytes(text);return self._text(lambda p,n:self.dll.zd_encode(self.h,b,len(b),special,p,n),'i8',len(b)+1)
    def decode_bytes(self,ids):a=np.ascontiguousarray(ids,'i8');return self._text(lambda p,n:self.dll.zd_decode(self.h,a.ctypes.data,len(a),p,n),'u1',16*len(a)+1).tobytes()
    def decode(self,ids):return self.decode_bytes(ids).decode('utf8','replace')
    def chat(self,messages):
        """Prompt for the next answer. messages: dicts with role and content."""
        k=len(messages);r=(C.c_char_p*k)(*[m['role'].encode() for m in messages]);t=(C.c_char_p*k)(*[m['content'].encode() for m in messages]);return self._text(lambda p,n:self.dll.zd_chat(self.h,r,t,k,p,n),'i8',256+sum(len(x) for x in t))
    def guess(self,tokens):
        """A likely next token from the table in the file and the chance that it is right, or (-1, 0). The model is not asked."""
        ids=np.ascontiguousarray(tokens,'i8');chance=C.c_float();t=self.dll.zd_guess(self.h,ids.ctypes.data,ids.size,C.byref(chance));return t,chance.value if t>=0 else 0.
    def note(self):return json.loads(self.dll.zd_note(self.h) or b'{}')
    def stats(self):
        a=np.zeros(8,'i8');self.dll.zd_stats(self.h,a.ctypes.data);return dict(zip(('file','scratch','scratch_sets','selections','exact_scores','weights_held','disk_workspace','least'),a.tolist()))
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
    def size(self):
        """Bytes of its cache."""
        with self.lock:self._live();return self.dll.zd_size(self.h)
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
