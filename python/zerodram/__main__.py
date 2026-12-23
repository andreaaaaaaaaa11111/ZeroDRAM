"""python -m zerodram: makes weight files. The program `zerodram` uses them.

  convert  SOURCE.onnx OUT.zdram               INT8 model of Hugging Face, every integer unchanged
  samples  MODEL.zdram OUT.npy TEXT [TEXT ..]  rows of tokens for compress, from text files and from the model itself
  compress SOURCE OUT.zdram --samples ROWS.npy smaller, not identical; SOURCE is a .gguf (Q8_0, F16, F32) or an .onnx file
  repack   MODEL.zdram OUT.zdram [--plain]     the same compact file in the other storage, every number unchanged"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
def tokenizer(args):
    from . import text
    p=args.tokenizer or Path(args.source).with_name('tokenizer.json')
    if Path(p).exists():return text.from_json(p,args.tokenizer_config)
    if str(args.source).endswith('.gguf'):
        from .teacher import metadata
        return text.from_gguf(metadata(args.source))
    if args.tokenizer:raise SystemExit(f'{p} does not exist')
    print('no tokenizer.json next to the source: the file will work from Python only',file=sys.stderr)
def note(args):return {k:v for k,v in dict(source=args.name or Path(args.source).name,license=args.license,origin=args.origin).items() if v}
def convert(args):
    from .convert import convert
    print(json.dumps(convert(args.source,args.out,args.positions,args.theta,small=not args.plain,text=tokenizer(args),note=note(args))))
def samples(args):
    from . import Model,run
    rng=np.random.default_rng(args.seed);T=args.length+1;rows=[]
    with Model(args.model) as m:
        for f in args.text:
            i=m.encode(Path(f).read_text(errors='replace'));cut=[i[a:a+T] for a in range(0,len(i)-T+1,T)];rows+=[cut[j] for j in rng.permutation(len(cut))[:args.windows]]
        ask=[x for x in Path(args.prompts).read_text().splitlines() if x.strip()] if args.prompts else []
        for a in range(0,args.chats if ask else 0,32): # answers of the model at temperature 1
            ids=[m.chat([dict(role='user',content=ask[int(j)])])[:T].tolist() for j in rng.integers(0,len(ask),min(32,args.chats-a))];s=[m.session(T) for _ in ids];h=np.stack([x.append(i) for x,i in zip(s,ids)])
            while any(len(i)<T for i in ids):
                k,v=m.select(h,64,False);p=np.exp(v-v[:,:1]);p/=p.sum(1,keepdims=True);live=[r for r,i in enumerate(ids) if len(i)<T]
                for r in live:ids[r].append(int(k[r,rng.choice(64,p=p[r])]))
                live=[r for r in live if len(ids[r])<T]
                if live:h[live]=np.concatenate(run([(s[r],ids[r][-1:]) for r in live]))
            rows+=ids
    a=np.array(rows,'i4')[rng.permutation(len(rows))];np.save(args.out,a);print(json.dumps(dict(rows=len(a),tokens=int(a.size))))
def compress(args):
    from . import compress as c
    from .teacher import load
    t=time.time();log=lambda *x:print(f'{time.time()-t:6.0f} s',*x,file=sys.stderr,flush=True);text=tokenizer(args);m=load(args.source);ids=np.load(args.samples);ids=ids[:,:-1]
    if ids.ndim!=2 or len(ids)<64:raise SystemExit('at least 64 rows of samples are needed, 1000 and more are better')
    size=c.build(args.out,m,ids,args.layers,args.table,args.cache,small=not args.plain,positions=args.positions,text=text,note=dict(kind='compact',**note(args)),log=log);print(json.dumps(dict(bytes=size)))
def repack(args):
    from .convert import read_compact,write_compact
    m,positions,text,info=read_compact(args.model);print(json.dumps(dict(bytes=write_compact(args.out,m,positions,args.theta,not args.plain,text,info))))
def main():
    p=argparse.ArgumentParser('python -m zerodram',description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);sub=p.add_subparsers(required=True,metavar='COMMAND')
    def command(name,f,help):q=sub.add_parser(name,help=help,formatter_class=argparse.ArgumentDefaultsHelpFormatter);q.set_defaults(run=f);return q
    a=command('convert',convert,'exact file from an INT8 .onnx');b=command('compress',compress,'compact file');s=command('samples',samples,'token rows for compress')
    for q in (a,b):
        q.add_argument('source');q.add_argument('out');q.add_argument('--tokenizer',help='tokenizer.json');q.add_argument('--tokenizer-config',help='tokenizer_config.json');q.add_argument('--positions',type=int,default=8192)
        q.add_argument('--name',help='name of the model, for `zerodram info`');q.add_argument('--license');q.add_argument('--origin')
    b.add_argument('--samples',required=True,help='rows of tokens [N, 257], .npy');b.add_argument('--layers',type=float,default=1.114e-4,help='step of the layer weights: four times larger is one bit less');b.add_argument('--table',type=float,default=1.83e-4,help='step of the token table');b.add_argument('--cache',type=float,default=5.25,help='bits per number of the conversation cache')
    s.add_argument('model');s.add_argument('out');s.add_argument('text',nargs='*');s.add_argument('--windows',type=int,default=24,help='rows from one text');s.add_argument('--prompts',help='file with one question per line');s.add_argument('--chats',type=int,default=0,help='rows written by the model');s.add_argument('--length',type=int,default=256);s.add_argument('--seed',type=int,default=0)
    r=command('repack',repack,'other storage of a compact file');r.add_argument('model');r.add_argument('out')
    for q in (a,b,r):q.add_argument('--plain',action='store_true',help='larger and faster storage instead of the coded one')
    for q in (a,r):q.add_argument('--theta',type=float,default=1e5,help='base of the rotary embedding')
    x=p.parse_args();x.run(x)
if __name__=='__main__':main()
