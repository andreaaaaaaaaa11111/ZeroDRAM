"""Every way to compute a result must give the same bits: storages, kernel tiers, thread counts, splits, memory limits."""
import threading,unittest,os,tempfile
import numpy as np
import synthetic as sy,zerodram as zd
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
                for flags,threads,memory in ((0,1,0),(0,3,0),(zd.NEON,1,0),(zd.NEON,4,0),(zd.SCALAR,2,0),(0,1,1),(0,4,1),(zd.NEON,2,size//2),(zd.SCALAR,1,size*3//4),(0,3,size*9//10)):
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
    def test_sessions(self):
        for kind in ('compact','exact'):
            p=self.model(kind,seed=5);ids=np.random.default_rng(5).integers(0,VOCAB,120)
            for memory in (0,1):
                with zd.Model(p,3,memory=memory) as m:
                    s=m.session(130);s.append(ids[:50]);want=[m.session(130) for _ in range(2)];a=want[0].append(ids);b=want[1].append(np.r_[ids[:50],ids[60:90]]);f=s.fork();self.assertEqual(s.append(ids[50:]).tobytes(),a.tobytes());self.assertEqual(f.append(ids[60:90]).tobytes(),b.tobytes());self.assertEqual((len(s),len(f)),(120,80))
                    s.rewind(50);self.assertEqual(s.append(ids[60:90]).tobytes(),b.tobytes());g=f.fork();f.close();g.rewind(33);self.assertEqual(g.append(np.r_[ids[33:50],ids[60:90]]).tobytes(),b.tobytes())
                    s.rewind(0);s.append(ids[:7]);before=s.kv().tobytes();c=zd.Cancel();c.set()
                    for wrong,kind_ in ((lambda:s.append(ids,c),zd.Cancelled),(lambda:s.append([VOCAB]),zd.Error),(lambda:s.append([-1]),zd.Error),(lambda:s.append(np.zeros(124,int)),zd.Error),(lambda:s.append([]),zd.Error),(lambda:s.rewind(8),zd.Error),(lambda:m.session(100000),zd.Error)):
                        with self.assertRaises(kind_):wrong()
                    self.assertEqual((len(s),s.kv().tobytes()),(7,before))
                with zd.Model(p,3,zd.FAULT,memory) as m: # the first call fails in the second layer
                    s=m.session(130)
                    with self.assertRaises(zd.Error):s.append(ids)
                    self.assertEqual(len(s),0);self.assertEqual(s.append(ids).tobytes(),a.tobytes())
    def test_threads(self):
        """Callers that share a model, also one session, and answers that do not depend on the company."""
        p=self.model(seed=6);ids=np.random.default_rng(6).integers(0,VOCAB,60)
        for memory in (0,1):
            with zd.Model(p,2,memory=memory) as m:
                s=m.session(200);want=s.append(ids).tobytes(),*(x.tobytes() for x in m.select(s.append(ids[:1]),5));bad=[]
                def work(i):
                    for _ in range(6):
                        q=m.session(200);a=q.append(ids[:i+1]);a=q.append(ids[i+1:]);t=(a.tobytes(),*(x.tobytes() for x in m.select(q.append(ids[:1]),5)));bad.extend([i]*(t!=want))
                t=[threading.Thread(target=work,args=(i,)) for i in range(5)];[x.start() for x in t];[x.join() for x in t];self.assertEqual(bad,[])
                one=m.session(200);t=[threading.Thread(target=lambda:one.append(ids[:10])) for _ in range(5)];[x.start() for x in t];[x.join() for x in t];self.assertEqual(len(one),50)
if __name__=='__main__':unittest.main()
