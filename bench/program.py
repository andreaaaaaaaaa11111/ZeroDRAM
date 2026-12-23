"""Speed and memory of the program. Every run is a new process, and all configurations take turns in every round.
Usage: program.py OUT.jsonl ROUNDS MODEL[,MEMORY[,THREADS]] ...   MEMORY: limit in MB, 0 for none. JSON lines: medians and ranges.
With a limit the weights come from the disk, unless the system still has the file in its cache: use a copy that was never read
otherwise, or the numbers show the speed of the cache."""
import json,os,platform,statistics as st,subprocess,sys,time
from pathlib import Path
import zerodram as zd
def machine():
    run=lambda *a:subprocess.run(a,capture_output=True,text=True).stdout.strip();o=dict(date=time.strftime('%Y-%m-%d %H:%M'),system=platform.platform(),commit=run('git','-C',str(Path(__file__).parent),'rev-parse','--short','HEAD'))
    if sys.platform=='darwin':o.update(cpu=run('sysctl','-n','machdep.cpu.brand_string'),model=run('sysctl','-n','hw.model'),memory=int(run('sysctl','-n','hw.memsize')),low_power=run('sh','-c',"pmset -g | awk '/lowpowermode/{print $2}'"),power=run('sh','-c',"pmset -g batt | head -1"))
    return o
def main(out,rounds,configs):
    program=os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'));r={};first=machine()
    for i in range(int(rounds)):
        for c in configs[i%len(configs):]+configs[:i%len(configs)]:
            path,memory,threads=(c.split(',')+['0','4'][c.count(','):])[:3]
            p=subprocess.run([program,'bench',path,'--json','--threads',threads,*(['--memory',memory] if float(memory) else [])],capture_output=True,text=True)
            if p.returncode:raise SystemExit(c+': '+p.stderr)
            r.setdefault((Path(path).stem,memory,threads),[]).append(json.loads(p.stdout));time.sleep(1)
    with open(out,'a') as f:
        f.write(json.dumps(dict(first,rounds=int(rounds),ended=time.strftime('%H:%M')))+'\n')
        for (path,memory,threads),v in r.items():
            o=dict(model=path,limit_mb=float(memory),threads=int(threads),tier=v[0]['tier'])
            for k in v[0]:
                if k in ('file','tier','threads'):continue
                x=[d[k] for d in v]
                if isinstance(x[0],bool) or len(set(x))==1:o[k]=x[0]
                else:o[k]=round(st.median(x),3);o[k+'_range']=[min(x),max(x)]
            f.write(json.dumps(o)+'\n')
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3:])
