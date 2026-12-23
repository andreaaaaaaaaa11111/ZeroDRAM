"""Damaged files are refused, and files that lie about their structure cannot make the engine leave its memory."""
import os,struct,tempfile,unittest
from pathlib import Path
import numpy as np
import synthetic as sy,zerodram as zd
from zerodram import convert as cv,guesses
class Files(unittest.TestCase):
    def setUp(self):self.dir=tempfile.TemporaryDirectory();self.addCleanup(self.dir.cleanup);self.path=os.path.join(self.dir.name,'m.zdram')
    def write(self,b):Path(self.path).write_bytes(b)
    def refused(self,memory=0):
        with self.assertRaises(zd.Error) as e:zd.Model(self.path,1,memory=memory).close()
        return str(e.exception)
    def test_checksum(self):
        rng=np.random.default_rng(0);sy.compact(self.path,text=sy.tokenizer(rng)[0]);good=Path(self.path).read_bytes()
        for memory in (0,1):
            for at in np.r_[rng.integers(0,len(good),60),len(good)-1,4095,4096]:b=bytearray(good);b[at]^=1<<int(rng.integers(8));self.write(b);self.refused(memory)
            for n in (0,10,300,4096,len(good)//2,len(good)-1):self.write(good[:n]);self.refused(memory)
            self.write(good+b'x');self.refused(memory);self.write(good);zd.Model(self.path,1,memory=memory).close()
        with self.assertRaises(zd.Error):zd.Model(self.path+'.none')
        with self.assertRaises(zd.Error):zd.Model(self.dir.name)
    def test_storages(self):
        """The two storages of a compact file can be made from each other without a trace."""
        text=sy.tokenizer(np.random.default_rng(5))[0]
        for small in (True,False):
            q=self.path+'.other';sy.compact(self.path,seed=5,small=small,text=text);sy.compact(q,seed=5,small=not small,text=text);r=self.path+'.again';m,positions,section,note=cv.read_compact(self.path);cv.write_compact(r,m,positions,small=not small,text=section,note=note or None);self.assertEqual(Path(r).read_bytes(),Path(q).read_bytes())
    def test_wrong_structure(self):
        """Changed bytes under a correct checksum: refused, or used without harm. Meant to run with the address sanitizer too."""
        rng=np.random.default_rng(1);opened=0;ids=rng.integers(0,1024,40)
        for kind in ('compact','exact'):
            for small in (True,False):
                getattr(sy,kind)(self.path,seed=2,layers=2,small=small,text=sy.tokenizer(rng)[0]);guesses.attach(self.path,self.path,guesses.pack(rng.integers(0,1024,(9,99)),1024));good=Path(self.path).read_bytes();head=struct.unpack(cv.HEADER,good[:struct.calcsize(cv.HEADER)]);rest=head[12]
                for i in range(220):
                    b=bytearray(good);part=((8,struct.calcsize(cv.HEADER)-32),(4096,rest),(rest,len(good)))[i%3]
                    for _ in range(int(rng.integers(1,4))):
                        at=int(rng.integers(*part))
                        if rng.random()<.5:at=at//8*8;b[at:at+8]=struct.pack('<q',int(rng.choice([0,-1,1,2**31,2**62,-2**63,len(good),rest,4096,int(rng.integers(0,len(good)))])))
                        else:b[at]=int(rng.integers(256))
                    b=b[:len(good)];self.write(b);cv.seal(self.path)
                    try:
                        with zd.Model(self.path,1+i%2,memory=i%4==3) as m:
                            opened+=1;s=m.session(min(60,m.positions));n=min(40,m.positions,60)
                            try:h=s.append(ids[:n]%m.vocab);m.select(h,3);h=s.append(ids[:1]);m.select(np.stack([h]*3),9);[m.guess(ids[i:i+3]%m.vocab) for i in range(9)];m.decode(np.arange(m.vocab));m.encode('some text'*9)
                            except zd.Error:pass
                    except zd.Error:pass
        self.assertGreater(opened,50) # many changes only touch values, so the test does reach the kernels
if __name__=='__main__':unittest.main()
