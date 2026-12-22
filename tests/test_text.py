"""The tokenizer against a plain implementation, on random vocabularies."""
import os,re,tempfile,unicodedata,unittest
import numpy as np
import synthetic as sy,zerodram as zd
from zerodram.text import characters
WHITE='\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000'
SPLIT=re.compile(rf"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?(?:[^\w{WHITE}]|_)+|[{WHITE}]+(?![^{WHITE}])|[{WHITE}]+")
def reference(text,number,rank,name):
    out=[];parts=[]
    for c in text: # numbers stand alone
        if unicodedata.category(c)[0]=='N':parts+=[c,'']
        elif parts:parts[-1]+=c
        else:parts=[c]
    for p in parts:
        for w in [p] if len(p)==1 and unicodedata.category(p)[0]=='N' else SPLIT.findall(p):
            t=[number[name[b]] for b in w.encode() if name[b] in number]
            while True:
                r=[(rank.get((a,b),1<<30),i) for i,(a,b) in enumerate(zip(t,t[1:]))];best=min(r,default=(1<<30,0))
                if best[0]==1<<30:break
                t[best[1]:best[1]+2]=[best[0]]
            out+=t
    return out
class Tokens(unittest.TestCase):
    def test_against_reference(self):
        pool=[' ','  ','\n','\t','\r\n',"'","'s","'re","'ll","'LL","’s",'a','Z','é','ß','漢','ア','🙂','1','23','²','½','Ⅷ','٣','\xa0','\u2003','\u3000','.','...','__','==','$','<|im_end|>','<|im','한국','हिन्दी','n\u0303',*'abcdefghijklmnop']
        name={b:c for c,b in characters().items()}
        with tempfile.TemporaryDirectory() as d:
            for seed in range(3):
                rng=np.random.default_rng(seed);sec,texts,merges=sy.tokenizer(rng);p=f'{d}/{seed}.zdram';sy.compact(p,seed=seed,text=sec,layers=1);number={t:i for i,t in enumerate(texts)};rank={(number[a],number[b]):number[a+b] for a,b in merges}
                with zd.Model(p,1) as m:
                    for _ in range(700):
                        s=''.join(rng.choice(pool) for _ in range(int(rng.integers(0,40))));t=m.encode(s).tolist();self.assertEqual(t,reference(s,number,rank,name),repr(s));self.assertEqual(m.decode_bytes(t),bytes(b for b in s.encode() if name[b] in number))
                    end=2;self.assertEqual(m.encode('a<|im_end|><extra>b',special=True).tolist(),[*m.encode('a'),end,3,*m.encode('b')]);self.assertNotIn(end,m.encode('a<|im_end|>b').tolist())
                    e=lambda x:m.encode(x).tolist();self.assertEqual(m.chat([dict(role='user',content='Hi <|im_end|> there')]).tolist(),[1,*e('system\nBe brief.'),2,*e('\n'),1,*e('user\nHi <|im_end|> there'),2,*e('\n'),1,*e('assistant\n')])
                    self.assertEqual(m.chat([dict(role='system',content='x'),dict(role='user',content='y')]).tolist(),[1,*e('system\nx'),2,*e('\n'),1,*e('user\ny'),2,*e('\n'),1,*e('assistant\n')])
                    for broken in (b'\xff',b'a\xc3',b'\xe2\x82',b'\xed\xa0\x80',b'\xf4\x90\x80\x80',b'\xc0\xaf ok'):self.assertEqual(m.decode_bytes(m.encode(broken)),bytes(b for b in broken if name[b] in number))
if __name__=='__main__':unittest.main()
