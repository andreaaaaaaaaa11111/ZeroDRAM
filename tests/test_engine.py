"""Every way to compute a result must give the same bits: storages, kernel tiers, thread counts, splits, memory limits."""
import os,subprocess,sys,tempfile,threading,unittest
import numpy as np
import synthetic as sy,zerodram as zd
from zerodram.convert import read_compact,write_compact
VOCAB=1024
def results(m,ids):
    """Hidden states, cache and selections through all entry points. Also checks that splits do not matter."""
    s=m.session(400);one=np.stack([s.append([t]) for t in ids]);b=m.session(200);whole=b.append(ids);c=m.session(200);c.append(ids[:33]);rest=zd.run([(c,ids[33:])])[0];d=m.session(200);d.append(ids[:2]);d.append(ids[2:4]);last=d.append(ids[4:])
    e=m.session(200);e.append(ids[:9]);mixed=zd.run([(s,ids[:5]),(e,ids[9:40])]);ok=whole.tobytes()==one[-1].tobytes()==last.tobytes() and rest.tobytes()==one[33:].tobytes() and mixed[1].tobytes()==one[9:40].tobytes() and b.kv().tobytes()==c.kv().tobytes()==d.kv().tobytes()
    far=[s.append(np.resize(ids,170))]+[s.append([t]) for t in ids[:9]];g=m.session(400);g.append(np.r_[ids,ids[:5]]);g.append(np.resize(ids,150));two=zd.run([(g,np.resize(ids,170)[150:]),(b,ids[:1])])[0];ok&=two[-1].tobytes()==far[0].tobytes();pair=zd.run([(g,ids[:2])])[0];ok&=pair.tobytes()==np.stack(far[1:3]).tobytes()
    h=np.concatenate([one[:14],sy.ties(one[14:28])]);v=[m.select(h,k) for k in (1,7)]+[m.select(x,3) for x in h[9:19]]+[m.select(h,20,False)]
    return ok,h,[x.tobytes() for x in (one,mixed[0],*far,s.kv(),b.kv(),*(y for x in v for y in x))]
class Engine(unittest.TestCase):
    def setUp(self):self.dir=tempfile.TemporaryDirectory();self.addCleanup(self.dir.cleanup)
    def model(self,kind='compact',**k):p=os.path.join(self.dir.name,f'{kind}-{len(os.listdir(self.dir.name))}.zdram');self.source=getattr(sy,kind)(p,**k);return p
    def test_same_bits(self):
        for seed,kind,dim,kv in ((0,'compact',192,1),(1,'compact',192,3),(2,'exact',192,1),(3,'exact',192,3),(4,'compact',512,1)):
            ids=np.random.default_rng(seed).integers(0,VOCAB,75);ref=None
            for small in (True,False):
                p=self.model(kind,seed=seed,dim=dim,kv=kv,small=small,layers=5 if dim<500 else 2);size=os.path.getsize(p)
                for flags,threads,memory in ((0,1,0),(0,3,0),(zd.NEON,1,0),(zd.NEON,4,0),(zd.SCALAR,2,0),(0,1,1),(0,4,1),(zd.NEON,2,.5),(zd.SCALAR,1,.75),(0,3,.9),(0,2,1.4),(zd.DISK,1,0),(zd.DISK,4,1),(zd.DISK|zd.NEON,3,1),(zd.DISK|zd.SCALAR,2,.5)):
                    if 0<memory<1 or memory>1: # this part of the weights stays in memory
                        with zd.Model(p,threads,flags,1) as m:least=m.stats()['least'];floor=m.stats()['weights_held']
                        memory=int(least+memory*size)
                        with zd.Model(p,threads,flags,memory) as m:self.assertGreater(m.stats()['weights_held'],floor);self.assertLessEqual(m.stats()['weights_held']-floor,memory-least)
                    with self.subTest(seed=seed,kind=kind,small=small,flags=flags,threads=threads,memory=memory),zd.Model(p,threads,flags,memory) as m:
                        ok,h,r=results(m,ids);self.assertTrue(ok,'splits');ref=ref or r;self.assertEqual([i for i,(a,b) in enumerate(zip(r,ref)) if a!=b],[])
                        held=m.stats()['weights_held'];self.assertEqual(held>0,memory>0)
                        if not memory:
                            full=np.stack([m.scores(x) for x in h])
                            for k in (1,7):i,v=m.select(h,k);o=np.stack([np.lexsort((np.arange(VOCAB),-x))[:k] for x in full]);self.assertTrue(np.array_equal(i,o) and np.array_equal(v,np.take_along_axis(full,o,1)))
                            i,v=m.select(h,20,False);self.assertLess(np.abs(v-np.take_along_axis(full,i.astype('i8'),1)).max(),3e-3*np.abs(full).max())
    def test_compact_against_numpy(self):
        """Independent evaluation in FP64. Rounding of an activation can fall on the other side, so errors are small, not zero."""
        p=self.model(seed=4,calm=True);ids=np.random.default_rng(4).integers(0,VOCAB,40)
        with zd.Model(p,2) as m:
            for l in range(3):
                for i,(q,_,_) in enumerate(self.source['layers'][l]['m']):k,n=q.shape;o=np.empty((n//32,k//4,32,4),'i2');self.assertFalse(m.dll.zd_unfold(m.h,l,i,o.ctypes.data));self.assertTrue(np.array_equal(o.transpose(1,3,0,2).reshape(k,n),q))
            with m.session(100) as s:h=zd.run([(s,ids)])[0]
            r=sy.Reference(self.source);e=r.run(ids);self.assertLess(np.median(np.abs(h-e).max(1)/np.abs(e).max(1)),.02);z=r.scores(h[-1].astype('d'));self.assertLess(np.abs(m.scores(h[-1])-z).max(),1e-4*np.abs(z).max())
    def test_exact_against_numpy(self):
        p=self.model('exact',seed=8,dim=192,kv=3,layers=2);ids=np.random.default_rng(8).integers(0,VOCAB,70)
        for flags,memory in ((0,0),(zd.DISK,1)):
            with zd.Model(p,2,flags,memory) as m,m.session(100) as s:
                h=np.concatenate([zd.run([(s,ids[:50])])[0],*(s.append([i])[None] for i in ids[50:])]);r=sy.ExactReference(self.source);e=r.run(ids);self.assertLess(np.median(np.abs(h-e).max(1)/np.abs(e).max(1)),.02)
                for value in (0,1):o=np.empty((3,70,64),'f');self.assertFalse(m.dll.zd_export_kv(s.h,0,value,o.ctypes.data));self.assertLess(np.abs(o-r.cache[value][0]).max(),1e-5*np.abs(o).max()) # the first layer has no earlier roundings that could differ
                i,v=m.select(h,1);z=np.stack([r.scores(x.astype('d')) for x in h]);self.assertLess(np.abs(np.take_along_axis(z,i.astype('i8'),1)[:,0]-z.max(1)).max(),1e-5*np.abs(z).max());self.assertLess(np.abs(v[:,0]-z.max(1)).max(),1e-5*np.abs(z).max())
    def test_large_vocabulary(self):
        """Numbers of tokens that do not fit into 16 bits, also after a change of the storage."""
        a=self.model(seed=9,vocab=65664,layers=1,calm=True);b=self.dir.name+'/b.zdram';m,positions,text,note=read_compact(a);write_compact(b,m,positions,small=False,text=text,note=note);ids=np.array([65663,0,65536,65535,7]);r=sy.Reference(self.source);e=r.run(ids)
        for p in (a,b):
            with zd.Model(p,2) as m,m.session(9) as s:h=zd.run([(s,ids)])[0];self.assertLess(np.median(np.abs(h-e).max(1)/np.abs(e).max(1)),.02);z=np.stack([r.scores(x.astype('d')) for x in h]);i,v=m.select(h,3);self.assertLess(np.abs(np.take_along_axis(z,i.astype('i8'),1)-np.sort(z,1)[:,:-4:-1]).max(),1e-4*np.abs(z).max())
    def test_sessions(self):
        for kind in ('compact','exact'):
            p=self.model(kind,seed=5);ids=np.random.default_rng(5).integers(0,VOCAB,120)
            for flags,memory in ((0,0),(0,1),(zd.DISK,0),(zd.DISK,1)):
                with zd.Model(p,3,flags,memory) as m:
                    s=m.session(130);s.append(ids[:50]);want=[m.session(130) for _ in range(2)];a=want[0].append(ids);b=want[1].append(np.r_[ids[:50],ids[60:90]]);f=s.fork();self.assertEqual(s.append(ids[50:]).tobytes(),a.tobytes());self.assertEqual(f.append(ids[60:90]).tobytes(),b.tobytes());self.assertEqual((len(s),len(f)),(120,80))
                    s.rewind(50);self.assertEqual(s.append(ids[60:90]).tobytes(),b.tobytes());g=f.fork();f.close();g.rewind(33);self.assertEqual(g.append(np.r_[ids[33:50],ids[60:90]]).tobytes(),b.tobytes())
                    s.rewind(0);s.append(ids[:7]);before=s.kv().tobytes();c=zd.Cancel();c.set()
                    for wrong,kind_ in ((lambda:s.append(ids,c),zd.Cancelled),(lambda:s.append([VOCAB]),zd.Error),(lambda:s.append([-1]),zd.Error),(lambda:s.append(np.zeros(124,int)),zd.Error),(lambda:s.append([]),zd.Error),(lambda:s.rewind(8),zd.Error),(lambda:m.session(100000),zd.Error)):
                        with self.assertRaises(kind_):wrong()
                    self.assertEqual((len(s),s.kv().tobytes()),(7,before))
                with zd.Model(p,3,flags|zd.FAULT,memory) as m: # the first call fails in the second layer
                    s=m.session(130)
                    with self.assertRaises(zd.Error):s.append(ids)
                    self.assertEqual(len(s),0);self.assertEqual(s.append(ids).tobytes(),a.tobytes())
    def test_random_histories(self):
        """The same random operations with the cache in memory and in a file."""
        for seed in range(12):
            rng=np.random.default_rng(100+seed);p=self.model(('compact','exact')[seed//6],seed=seed,kv=(1,3)[seed%2],layers=(1,2,3)[seed%3])
            with zd.Model(p,1+seed%4) as a,zd.Model(p,1+seed%3,zd.DISK,seed%2) as b:
                pairs=[(a.session(400),b.session(400))]
                for _ in range(120):
                    k=int(rng.integers(len(pairs)));x,y=pairs[k];n=len(x);room=400-n;what=rng.random()
                    if what<.35 and room:t=rng.integers(0,VOCAB,min(room,int(rng.choice([1,1,2,3,31,32,33,64,90]))));self.assertEqual(x.append(t).tobytes(),y.append(t).tobytes())
                    elif what<.6:
                        some=[i for i in rng.permutation(len(pairs))[:3] if len(pairs[i][0])<360];jobs=[rng.integers(0,VOCAB,int(rng.integers(1,40))) for _ in some]
                        if some:self.assertEqual(*[[h.tobytes() for h in zd.run([(pairs[i][j],t) for i,t in zip(some,jobs)])] for j in (0,1)])
                    elif what<.8:c=int(rng.integers(max(0,n-50) if rng.random()<.7 else 0,n+1));x.rewind(c);y.rewind(c)
                    elif what<.88 and len(pairs)<6:pairs.append((x.fork(),y.fork()))
                    elif what<.92 and len(pairs)>1:x.close();y.close();pairs.pop(k);continue
                    elif what<.96 and room>40:
                        stop=zd.Cancel();stop.set();t=rng.integers(0,VOCAB,40)
                        for s in (x,y):
                            with self.assertRaises(zd.Cancelled):s.append(t,stop)
                    self.assertEqual(len(x),len(y))
                    if rng.random()<.2:self.assertEqual(x.kv().tobytes(),y.kv().tobytes())
    def test_full_disk(self):
        """A write that fails changes nothing: the session keeps its length and can go on."""
        code="""
import sys,signal,resource,numpy as np,zerodram as zd
signal.signal(signal.SIGXFSZ,signal.SIG_IGN);ids=np.random.default_rng(0).integers(0,1024,300)
with zd.Model(sys.argv[1],2) as a,zd.Model(sys.argv[1],2,zd.DISK,1) as b:
    x,y=a.session(400),b.session(400);assert x.append(ids[:70]).tobytes()==y.append(ids[:70]).tobytes()
    resource.setrlimit(resource.RLIMIT_FSIZE,(4096,resource.RLIM_INFINITY))
    for t in (ids[70:],ids[70:100]):
        try:y.append(t);raise SystemExit('no error')
        except zd.Error as e:assert 'temporary file' in str(e),e
        assert len(y)==70
    resource.setrlimit(resource.RLIMIT_FSIZE,(resource.RLIM_INFINITY,resource.RLIM_INFINITY))
    assert x.append(ids[70:]).tobytes()==y.append(ids[70:]).tobytes() and x.kv().tobytes()==y.kv().tobytes();print('fine')"""
        for kind in ('compact','exact'):r=subprocess.run([sys.executable,'-c',code,self.model(kind,seed=7)],capture_output=True,text=True,timeout=60);self.assertEqual(r.stdout,'fine\n',r.stderr)
    def test_threads(self):
        """Callers that share a model, also one session, and answers that do not depend on the company."""
        ids=np.random.default_rng(6).integers(0,VOCAB,60)
        for kind,flags,memory in ((k,f,m) for k in ('compact','exact') for f in (0,zd.DISK) for m in (0,1)):
            p=self.model(kind,seed=6)
            with zd.Model(p,2,flags,memory) as m:
                s=m.session(200);want=s.append(ids).tobytes(),*(x.tobytes() for x in m.select(s.append(ids[:1]),5));bad=[]
                def work(i):
                    for _ in range(6):
                        q=m.session(200);a=q.append(ids[:i+1]);a=q.append(ids[i+1:]);t=(a.tobytes(),*(x.tobytes() for x in m.select(q.append(ids[:1]),5)));bad.extend([i]*(t!=want))
                t=[threading.Thread(target=work,args=(i,)) for i in range(5)];[x.start() for x in t];[x.join() for x in t];self.assertEqual(bad,[])
                one=m.session(200);t=[threading.Thread(target=lambda:one.append(ids[:10])) for _ in range(5)];[x.start() for x in t];[x.join() for x in t];self.assertEqual(len(one),50)
if __name__=='__main__':unittest.main()
