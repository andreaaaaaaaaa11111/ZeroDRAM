"""From a floating point model to a compact file through the command line, with a small random GGUF model."""
import json,os,struct,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import synthetic,zerodram as zd
from zerodram.teacher import Net,load
def gguf(path,seed=0,dim=192,hidden=256,layers=2,vocab=1024,kv=1):
    """A random Llama-type model with F32 tensors and a tokenizer."""
    rng=np.random.default_rng(seed);H=dim//64;_,tokens,merges=synthetic.tokenizer(rng,vocab);f=lambda *s:rng.normal(size=s).astype('<f4');T={'token_embd.weight':f(vocab,dim)*np.exp(.4*f(vocab,1)),'output_norm.weight':np.exp(.2*f(dim))*3}
    for l in range(layers):
        p=f'blk.{l}.';T.update({p+'attn_norm.weight':np.exp(.2*f(dim)),p+'ffn_norm.weight':np.exp(.2*f(dim))})
        for k,o,i,s in (('attn_q',dim,dim,1),('attn_k',kv*64,dim,1),('attn_v',kv*64,dim,1),('attn_output',dim,dim,.4),('ffn_gate',hidden,dim,1),('ffn_up',hidden,dim,1),('ffn_down',dim,hidden,.4)):T[p+k+'.weight']=f(o,i)*np.float32(s/i**.5)
    s=lambda x:struct.pack('<Q',len(x.encode()))+x.encode();u=lambda v:struct.pack('<II',4,v);a=lambda t,v:struct.pack('<IIQ',9,t,len(v))+(b''.join(map(s,v)) if t==8 else np.array(v,'<i4').tobytes())
    meta={'llama.block_count':u(layers),'llama.attention.head_count':u(H),'llama.attention.head_count_kv':u(kv),'llama.rope.freq_base':struct.pack('<If',6,1e5),'tokenizer.ggml.model':struct.pack('<I',8)+s('gpt2'),'tokenizer.ggml.pre':struct.pack('<I',8)+s('smollm'),
        'tokenizer.ggml.tokens':a(8,tokens),'tokenizer.ggml.token_type':a(5,[3]*4+[1]*(vocab-4)),'tokenizer.ggml.merges':a(8,[' '.join(x) for x in merges]),'tokenizer.ggml.bos_token_id':u(1),'tokenizer.ggml.eos_token_id':u(2),
        'tokenizer.chat_template':struct.pack('<I',8)+s("{{'<|im_start|>system\nBe brief.<|im_end|>' if x}} message['role']")}
    head=b'GGUF'+struct.pack('<IQQ',3,len(T),len(meta))+b''.join(s(k)+v for k,v in meta.items());at=0
    for k,x in T.items():head+=s(k)+struct.pack(f'<I{x.ndim}QIQ',x.ndim,*x.shape[::-1],0,at);at+=(x.nbytes+31)//32*32
    with open(path,'wb') as o:
        o.write(head+bytes(-len(head)%32))
        for x in T.values():o.write(x.astype('<f4').tobytes()+bytes(-x.nbytes%32))
class Tools(unittest.TestCase):
    def test_compress(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);gguf(d/'m.gguf');rng=np.random.default_rng(1);rows=rng.integers(4,1024,(96,65));np.save(d/'rows.npy',rows)
            env=dict(os.environ,PYTHONPATH=str(Path(zd.__file__).parents[1]));run=lambda *a:subprocess.run([sys.executable,'-m','zerodram',*map(str,a)],env=env,capture_output=True,text=True,timeout=100);size={};error={}
            m=load(d/'m.gguf');ids=rng.integers(4,1024,64);want=Net(m,64).hidden(ids[None])@m['table'].T
            for step in (1e-6,1e-3):
                for plain in ((),('--plain',)):
                    r=run('compress',d/'m.gguf',d/'c.zdram','--samples',d/'rows.npy','--layers',step,'--table',step,'--cache',8,'--license','none',*plain);self.assertEqual(r.returncode,0,r.stderr);size[step,plain]=json.loads(r.stdout)['bytes']
                    with zd.Model(d/'c.zdram',2) as c:
                        s=c.session(64);got=np.stack([c.scores(s.append([t])) for t in ids]);e=float(np.abs(got-want).mean()/np.abs(want).std());self.assertEqual(error.setdefault(step,e),e);self.assertEqual((c.note()['license'],c.decode(c.encode('hello'))),('none','hello'))
            self.assertLess(error[1e-6],.03);self.assertLess(error[1e-6],error[1e-3]*.6);self.assertLess(size[1e-3,()],size[1e-6,()]*.7);self.assertLess(size[1e-3,()],size[1e-3,('--plain',)])
            (d/'t.txt').write_text('A line of text. '*600);(d/'q.txt').write_text('Who?\nWhy?\n');r=run('samples',d/'c.zdram',d/'more.npy',d/'t.txt','--prompts',d/'q.txt','--chats',5,'--length',64,'--windows',7);self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(np.load(d/'more.npy').shape,(12,65))
if __name__=='__main__':unittest.main()
