"""Timings of prefill, decode, shared batches and selection. Usage: bench.py MODEL.zdram [threads ...]. JSON lines.
Configurations alternate inside every round, so slow drifts of the machine reach all of them. Medians are reported."""
import json,statistics as st,sys,time
import numpy as np
import zerodram as zd
def timed(f):
    t=time.perf_counter();r=f();return (time.perf_counter()-t)*1e3,r
def main(path,threads,rounds=7):
    rng=np.random.default_rng(1);ms={T:zd.Model(path,T,verify=T==threads[0]) for T in threads};m0=ms[threads[0]];r={}
    add=lambda *k,v:r.setdefault(k,[]).append(v)
    ids=rng.integers(0,m0.vocab,2048).tolist()
    for i in range(rounds):
        for T,m in ms.items():
            for n in (32,128,512,1024,2048):
                for d in ('row','prompt'):
                    with m.session(2048,d) as s:v,h=timed(lambda:s.append(ids[:n]));add('prefill',d,T,n,v=v)
            for ctx in (32,128,1024):
                with m.session(ctx+65) as s:
                    h=s.append(ids[:ctx])
                    for t in ids[:16 if ctx==1024 else 32]:a,h=timed(lambda:s.append([t]));b,_=timed(lambda:m.select(h));add('step','row',T,ctx,v=a);add('select 1','row',T,1,v=b)
            for c in (2,4,8,16,32):
                ss=[m.session(160) for _ in range(c)];[s.append(ids[j:j+128]) for j,s in enumerate(ss)]
                for j in range(4):a,x=timed(lambda:np.concatenate(zd.run([(s,[ids[j]]) for s in ss])));b,_=timed(lambda:m.select(x));add('sessions','row',T,c,v=a);add('select n','row',T,c,v=b)
                for s in ss:s.close()
    for k,v in r.items():print(json.dumps(dict(kind=k[0],domain=k[1],threads=k[2],n=k[3],ms=round(st.median(v),3),best=round(min(v),3),p90=round(sorted(v)[len(v)*9//10],3))),flush=True)
if __name__=='__main__':main(sys.argv[1],[int(x) for x in sys.argv[2:]] or [1,4])
