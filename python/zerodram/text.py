"""The tokenizer as a section of the weight file, see src/text.hpp. Supported: byte-level BPE with single digits and the chat
format of SmolLM2, whose tokens are numbered as special tokens, single bytes, then merges by rank."""
import json,re,struct
from pathlib import Path
import numpy as np
def need(ok,message):
    if not ok:raise ValueError('unsupported tokenizer: '+message)
def characters():
    """The printable character that stands for every byte in GPT-2 vocabularies."""
    keep=[*range(33,127),*range(161,173),*range(174,256)];m={b:chr(b) for b in keep};n=0
    for b in range(256):
        if b not in m:m[b]=chr(256+n);n+=1
    return {c:b for b,c in m.items()}
def section(tokens,merges,special,start,end,template):
    """tokens: strings by number, merges: pairs of strings by rank, special: set of numbers."""
    V=len(tokens);S=len(special);M=len(merges);B=V-S-M;number={t:i for i,t in enumerate(tokens)};byte=characters()
    need(special==set(range(S)) and S>0,'special tokens must come first');need(0<B<=256 and all(len(t)==1 and t in byte for t in tokens[S:S+B]),'single bytes must follow the special tokens')
    need(all(a+b==t for (a,b),t in zip(merges,tokens[S+B:])),'merges must be numbered by rank')
    p=np.array([[number[a],number[b]] for a,b in merges],'<u2' if V<=65536 else '<u4').reshape(M,2);need((p.max(1)<np.arange(S+B,V)).all() and p.min()>=S,'a merge uses later tokens')
    chat=re.search(re.escape(tokens[start])+r'system\n(.*?)'+re.escape(tokens[end]),template or '',re.S);need(chat and "message['role']" in template,'only the chat format of SmolLM2 is known')
    text=lambda s:struct.pack('<H',len(s.encode()))+s.encode();single=bytes(byte[t] for t in tokens[S:S+B])
    body=single+bytes(-B%4)+p.tobytes()+b''.join(text(t) for t in tokens[:S])+text(chat[1]);return struct.pack('<6i',S,B,M,start,end,24+len(body))+body
def from_json(path,config=None):
    """tokenizer.json and tokenizer_config.json of the Hugging Face release."""
    path=Path(path);t=json.loads(path.read_text());c=json.loads(Path(config or path.with_name('tokenizer_config.json')).read_text());m=t['model'];pre=t.get('pre_tokenizer') or {}
    need(m['type']=='BPE' and not t.get('normalizer') and [p['type'] for p in pre.get('pretokenizers',[])]==['Digits','ByteLevel'] and pre['pretokenizers'][0]['individual_digits'] and not pre['pretokenizers'][1]['add_prefix_space'],'expected byte-level BPE with single digits')
    v=m['vocab'];tokens=[None]*len(v)
    for s,i in v.items():tokens[i]=s
    name=lambda k:v[c[k] if isinstance(c[k],str) else c[k]['content']]
    return section(tokens,[tuple(x) if isinstance(x,list) else tuple(x.split(' ')) for x in m['merges']],{a['id'] for a in t['added_tokens']},name('bos_token'),name('eos_token'),c.get('chat_template'))
def from_gguf(meta):
    g=lambda k:meta['tokenizer.ggml.'+k];need(g('model')=='gpt2' and g('pre')=='smollm','expected the smollm type')
    return section(g('tokens'),[tuple(x.split(' ')) for x in g('merges')],{i for i,t in enumerate(g('token_type')) if t==3},g('bos_token_id'),g('eos_token_id'),meta.get('tokenizer.chat_template'))
