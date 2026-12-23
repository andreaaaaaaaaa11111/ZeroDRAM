"""What a draft model gains. Every run is a new process, all configurations take turns, and all must write the same text.
Usage: draft.py OUT.jsonl MODEL DRAFT MEMORY[,MEMORY ..]   MEMORY: limits in MB, 0 for none. Seeds are fixed."""
import json,os,statistics as st,subprocess,sys,time
from pathlib import Path
import zerodram as zd
ASK=['How does a bicycle stay upright?','Write a short story about a lighthouse keeper.','What is the capital of France and why is it famous?','Write a Python function that checks if a number is prime.','Give me three tips to sleep better.',
    'Scrivi una breve lettera di ringraziamento.','Explain what inflation is to a child.','List the planets of the solar system with one fact each.']
def main(out,model,draft,limits):
    program=os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'));r={}
    for i,q in enumerate(ASK):
        text=set();configs=[(m,d) for m in limits.split(',') for d in (False,True)]
        for m,d in configs[i%len(configs):]+configs[:i%len(configs)]:
            p=subprocess.run([program,'run',model,'--json','--seed',str(i),'--max-tokens','150',*(['--memory',m] if float(m) else []),*(['--draft',draft] if d else []),q],capture_output=True,text=True)
            if p.returncode:raise SystemExit(p.stderr)
            x=json.loads(p.stdout);text.add(x['text']);r.setdefault((m,d),[]).append(x);time.sleep(.7)
        if len(text)!=1:raise SystemExit('the answers differ: '+q)
    with open(out,'a') as f:
        for (m,d),v in r.items():
            n=sum(x['tokens'] for x in v);f.write(json.dumps(dict(model=Path(model).stem,draft=Path(draft).stem if d else None,limit_mb=float(m),answers=len(v),tokens=n,passes=sum(x['passes'] for x in v),guessed=sum(x['guessed'] for x in v),right=sum(x['right'] for x in v),
                tokens_per_second=round(st.median(x['tokens_per_second'] for x in v),1),range=[min(x['tokens_per_second'] for x in v),max(x['tokens_per_second'] for x in v)],process_peak=max(x['process_peak'] for x in v),same_text=True))+'\n')
if __name__=='__main__':main(*sys.argv[1:])
