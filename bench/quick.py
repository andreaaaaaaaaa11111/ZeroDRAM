"""Alternate builds in fresh processes and print medians [min-max] in ms. Short on purpose.
Usage: quick.py ROUNDS CASES MODEL[,MODEL] LIBRARY ...   CASES: threads:kind:n[,..] with kind prefill, step, run, select"""
import json,os,statistics as st,subprocess,sys,time
CHILD='''
import sys,time,json,numpy as np,zerodram as zd
ids=np.random.default_rng(1).integers(0,49152,2100).tolist();r={};ms={}
def best(f,n):
    v=[]
    for _ in range(n):t=time.perf_counter();f();v.append((time.perf_counter()-t)*1e3)
    return sorted(v)[len(v)//2]
for p in sys.argv[2].split(','):
    for c in sys.argv[1].split(','):
        T,kind,n=c.split(':');T,n=int(T),int(n);m=ms.get((p,T)) or ms.setdefault((p,T),zd.Model(p,T,verify=False))
        if kind=='prefill':
            ss=[m.session(n+1) for _ in range(5)];it=iter(ss);v=best(lambda:next(it).append(ids[:n]),5)
        elif kind=='step':
            s=m.session(n+80);s.append(ids[:n]);v=best(lambda:s.append([7]),60)
        else:
            ss=[m.session(200) for _ in range(n)];[s.append(ids[j:j+128]) for j,s in enumerate(ss)];x=np.concatenate(zd.run([(s,[5]) for s in ss]))
            v=best((lambda:zd.run([(s,[9]) for s in ss])) if kind=='run' else (lambda:m.select(x)),25)
        r[f'{p.split("/")[-1][:4]} T{T} {kind} {n}']=v
print(json.dumps(r))'''
if __name__=='__main__':
    rounds,cases,models,*libs=sys.argv[1:];out={}
    for i in range(int(rounds)):
        for lib in (libs if i%2==0 else libs[::-1]):
            r=subprocess.run([sys.executable,'-c',CHILD,cases,models],env=dict(os.environ,ZERODRAM_LIBRARY=lib),capture_output=True,text=True)
            if r.returncode:sys.exit(r.stderr)
            for k,v in json.loads(r.stdout).items():out.setdefault(k,{}).setdefault(lib,[]).append(v)
            time.sleep(1)
    for k,v in out.items():print(k.ljust(22),'  '.join(f'{os.path.basename(os.path.dirname(l))} {st.median(x):.2f} [{min(x):.2f}-{max(x):.2f}]' for l,x in v.items()))
