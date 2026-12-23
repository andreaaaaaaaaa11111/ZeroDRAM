"""The program: answers do not depend on what else runs, streams, limits, wrong requests, hang-ups, separate owners.
ZERODRAM_MODEL: a real weight file instead of a small random one. ZERODRAM_PROGRAM: another build."""
import http.client,json,os,socket,subprocess,tempfile,threading,time,unittest
from pathlib import Path
import numpy as np
import zerodram as zd
import synthetic
from zerodram import guesses
PROGRAM=os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'))
TEXT=['Tell me a story about a fox.','What is 12 times 12?','Scrivi una poesia sul mare.','Write a function that sorts a list.','Who was Albert Einstein?','List ten animals.','Explain gravity.','Città, naïve, 東京, 🦊 \\ "quoted"\n\ttabs']
class Server(unittest.TestCase):
    options=()
    @classmethod
    def setUpClass(cls):
        cls.dir=tempfile.TemporaryDirectory();cls.model=os.environ.get('ZERODRAM_MODEL')
        if not cls.model:cls.model=cls.dir.name+'/m.zdram';synthetic.compact(cls.model,seed=3,kv=1,calm=True,text=synthetic.tokenizer(np.random.default_rng(3))[0])
        cls.process=cls.start('--sessions','6');cls.single=[cls.text(cls.call(cls.ask(q,temperature=0))) for q in TEXT]+[cls.text(cls.call(cls.ask(q,temperature=.8,seed=i))) for i,q in enumerate(TEXT)]
    @classmethod
    def tearDownClass(cls):
        cls.process.terminate();text=cls.process.communicate(timeout=20)[1].decode();cls.dir.cleanup();assert cls.process.returncode==0,(cls.process.returncode,text[-6000:])
    @classmethod
    def start(cls,*args,env=None):
        with socket.socket() as s:s.bind(('127.0.0.1',0));cls.port=s.getsockname()[1]
        p=subprocess.Popen([PROGRAM,'serve',cls.model,'--port',str(cls.port),'--threads','2',*(cls.model if o=='itself' else o for o in cls.options),*args],stderr=subprocess.PIPE,env=dict(os.environ,**env or {}))
        for _ in range(400):
            try:socket.create_connection(('127.0.0.1',cls.port),1).close();return p
            except OSError:
                time.sleep(.05)
                if p.poll() is not None:raise RuntimeError(p.stderr.read())
        raise RuntimeError('no answer')
    @classmethod
    def call(cls,body=None,path='/v1/chat/completions',method='POST',head=None,raw=None,port=None):
        c=http.client.HTTPConnection('127.0.0.1',port or cls.port,timeout=60)
        try:c.request(method,path,raw if raw is not None else json.dumps(body) if body is not None else None,{'Content-Type':'application/json',**(head or {})});r=c.getresponse();return r.status,r.read()
        finally:c.close()
    @staticmethod
    def ask(q,**k):return dict(dict(messages=[dict(role='user',content=q)],max_tokens=40),**k)
    @staticmethod
    def text(r):assert r[0]==200,r;return json.loads(r[1])['choices'][0]['message']['content']
    def raw(self,b,wait=1):
        with socket.create_connection(('127.0.0.1',self.port),5) as s:
            s.sendall(b);s.settimeout(wait);o=b''
            try:
                while x:=s.recv(9999):o+=x
            except (socket.timeout,ConnectionResetError):pass
            return o
    def test_many_at_once(self):
        out=[None]*16
        def job(i):out[i]=self.text(self.call(self.ask(TEXT[i%8],**(dict(temperature=0) if i<8 else dict(temperature=.8,seed=i-8)))))
        for _ in range(3):
            t=[threading.Thread(target=job,args=(i,)) for i in range(16)];[x.start() for x in t];[x.join() for x in t];self.assertEqual(out,self.single)
        self.assertNotEqual(self.single[:8],self.single[8:])
    def test_prompt_is_understood(self):
        with zd.Model(self.model) as m:
            for q in TEXT+['a\u0000b','\ud83e','x'*300]:
                want=len(m.chat([dict(role='user',content=q.encode('utf8','replace').decode() if q!='\ud83e' else '\ufffd')]));u=json.loads(self.call(self.ask(q,max_tokens=1))[1])['usage']
                if '\u0000' not in q:self.assertEqual(u['prompt_tokens'],want,q[:20])
                self.assertEqual((u['completion_tokens'],u['total_tokens']),(1,u['prompt_tokens']+1))
    def test_stream(self):
        s,d=self.call(self.ask(TEXT[2],temperature=0,stream=True,stream_options=dict(include_usage=True)));e=[x[6:] for x in d.decode().split('\n\n') if x];j=[json.loads(x) for x in e[:-1]]
        self.assertEqual((s,e[-1]),(200,'[DONE]'));self.assertEqual(''.join(x['choices'][0]['delta'].get('content','') for x in j if x['choices']),self.single[2])
        self.assertGreater(j[-1]['usage']['completion_tokens'],0);self.assertEqual(j[-1]['choices'],[]);self.assertIn(j[-2]['choices'][0]['finish_reason'],('stop','length'))
    def test_reuse_and_owners(self):
        m=[dict(role='user',content='A longer question, so that some of it can be used again. '+TEXT[0])];a=self.text(self.call(dict(messages=m,max_tokens=40,temperature=0)));m+=[dict(role='assistant',content=a),dict(role='user',content='Go on.')]
        cached=lambda r:json.loads(r[1])['usage']['prompt_tokens_details']['cached_tokens'];b=dict(messages=m,max_tokens=20,temperature=0);first=self.call(b);other=self.call(dict(b,user='someone else'));again=self.call(dict(b,user='someone else'))
        self.assertGreater(cached(first),30);self.assertEqual(cached(other),0);self.assertGreater(cached(again),30);self.assertEqual(self.text(first),self.text(other));self.assertEqual(self.text(first),self.text(again))
    def test_ends(self):
        t=self.single[4];w=next((t[i:i+3] for i in range(len(t)//2,len(t)-3) if t[i:i+3].isascii()),None);self.assertIsNotNone(w,t)
        r=self.call(self.ask(TEXT[4],temperature=0,stop=[w]));self.assertEqual(self.text(r),t[:t.find(w)]);self.assertEqual(json.loads(r[1])['choices'][0]['finish_reason'],'stop')
        r=self.call(self.ask(TEXT[0],temperature=0,max_tokens=5));self.assertLessEqual(json.loads(r[1])['usage']['completion_tokens'],5)
        s,d=self.call(dict(prompt='Once upon a time',max_tokens=8,temperature=0),'/v1/completions');self.assertEqual((s,json.loads(d)['object']),(200,'text_completion'))
    def test_other_pages(self):
        self.assertTrue(json.loads(self.call(None,'/v1/models','GET')[1])['data'][0]['id']);h=json.loads(self.call(None,'/health','GET')[1]);self.assertEqual(h['memory']['weights_held']>0,'--memory' in self.options);self.assertIn(b'<!doctype html>',self.call(None,'/','GET')[1])
    def test_wrong_requests(self):
        a=self.ask;evil={'Origin':'http://evil.example'}
        for name,want,args in [('not JSON',400,dict(raw='{')),('deep JSON',400,dict(raw='['*100000)),('no messages',400,dict(body={})),('wrong role',400,dict(body=dict(messages=[dict(role='x',content='a')]))),('image',400,dict(body=dict(messages=[dict(role='user',content=[dict(type='image_url')])]))),
            ('temperature',400,dict(body=a('a',temperature=9))),('n',400,dict(body=a('a',n=2))),('tools',400,dict(body=a('a',tools=[{}]))),('too long',400,dict(body=a('word '*9000))),('unknown',404,dict(body={},path='/x')),('method',405,dict(method='GET')),('other site',403,dict(body=a('a'),head=evil)),('null origin',403,dict(body=a('a'),head={'Origin':'null'})),
            ('rebinding',403,dict(body=a('a'),head={'Host':f'evil.example:{self.port}'})),('form',415,dict(body=a('a'),head={'Content-Type':'text/plain'})),('huge',413,dict(raw='',head={'Content-Length':'99999999'}))]:
            with self.subTest(name):s,d=self.call(**args);self.assertEqual(s,want,d[:200]);self.assertIn(b'error',d)
        H=b'Host: localhost\r\n'
        for name,want,b in [('bad line',400,b'hello\r\n\r\n'),('long header',431,b'GET / HTTP/1.1\r\n'+H+b'A: '+b'a'*20000+b'\r\n\r\n'),('chunked body',411,b'POST /v1/completions HTTP/1.1\r\n'+H+b'Transfer-Encoding: chunked\r\n\r\n'),('two lengths',400,b'POST / HTTP/1.1\r\n'+H+b'Content-Length: 1\r\nContent-Length: 2\r\n\r\n'),('folded header',400,b'GET / HTTP/1.1\r\n'+H+b' x\r\n\r\n'),('no host',403,b'GET / HTTP/1.1\r\n\r\n')]:
            with self.subTest(name):self.assertIn(b' %d '%want,self.raw(b).split(b'\r\n')[0])
        self.assertEqual(self.raw(b'GET /health HTTP/1.1\r\n'+H+b'\r\nGET /health HTTP/1.1\r\n'+H+b'Connection: close\r\n\r\n').count(b'HTTP/1.1 200'),2)
    def test_hang_up(self):
        b=json.dumps(self.ask('Write a very long story.',max_tokens=400,temperature=1,seed=1,stream=True)).encode()
        with socket.create_connection(('127.0.0.1',self.port)) as s:s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n'%len(b)+b);s.recv(2000)
        for _ in range(100):
            if not json.loads(self.call(None,'/health','GET')[1])['sessions']['active']:break
            time.sleep(.05)
        else:self.fail('still writing')
        self.assertEqual(self.text(self.call(self.ask(TEXT[7],temperature=0))),self.single[7])
class Draft(unittest.TestCase):
    """A draft model changes the number of passes, never an answer: with the model itself (nearly every guess is right), another
    model (hardly any is), and under a memory limit."""
    def test_same_answers(self):
        with tempfile.TemporaryDirectory() as d:
            tokens=synthetic.tokenizer(np.random.default_rng(3))[0];m,other,wrong=(f'{d}/{k}.zdram' for k in ('m','other','wrong'))
            synthetic.compact(m,seed=3,kv=1,calm=True,text=tokens);synthetic.compact(other,seed=4,dim=128,hidden=192,layers=2,kv=1,calm=True,text=tokens);synthetic.compact(wrong,seed=4,kv=1,text=synthetic.tokenizer(np.random.default_rng(4))[0])
            def run(*a):
                r=subprocess.run([PROGRAM,'run',m,'--threads','2','--json','--max-tokens','60','--context','300',*a],capture_output=True,text=True,timeout=100);self.assertEqual(r.returncode,0,r.stderr);return json.loads(r.stdout)
            for i,q in enumerate(TEXT):
                kind=('--temperature','0') if i%2 else ('--temperature','.8','--seed',str(i));base=run(*kind,q)
                for more in ((),('--memory','1')):
                    for draft in (m,other):
                        r=run(*kind,'--draft',draft,*more,q);self.assertEqual((r['text'],r['state'],r['tokens']),(base['text'],base['state'],base['tokens']))
                        if draft==m and r['tokens']>30:self.assertGreater(r['guessed'],9);self.assertGreater(r['right'],r['guessed']*.4)
            r=subprocess.run([PROGRAM,'run',m,'--draft',wrong,'hello'],capture_output=True,text=True,timeout=100);self.assertEqual(r.returncode,1);self.assertIn('other tokens',r.stderr)
class Guesses(unittest.TestCase):
    """A table of likely next tokens, made of the answers themselves, saves passes. An unfit one saves none. Neither changes an answer."""
    def test_same_answers(self):
        with tempfile.TemporaryDirectory() as d:
            m,good,bad=(f'{d}/{k}.zdram' for k in ('m','good','bad'));synthetic.compact(m,seed=3,kv=1,calm=True,text=synthetic.tokenizer(np.random.default_rng(3))[0])
            def run(f,*a):
                r=subprocess.run([PROGRAM,'run',f,'--threads','2','--json','--max-tokens','60','--context','300',*a],capture_output=True,text=True,timeout=100);self.assertEqual(r.returncode,0,r.stderr);return json.loads(r.stdout)
            ask=[(*(('--temperature','0') if i%2 else ('--temperature','.8','--seed',str(i))),q) for i,q in enumerate(TEXT)];base=[run(m,*a) for a in ask]
            rows=np.full((len(TEXT),200),-1)
            with zd.Model(m) as x:
                for r,q in zip(rows,TEXT): # the best tokens, as at temperature 0. The text would give other tokens
                    ids=x.chat([dict(role='user',content=q)]).tolist()
                    with x.session(200) as s:
                        h=s.append(ids)
                        for _ in range(60):ids.append(int(x.select(h,1)[0][0,0]));h=s.append(ids[-1:])
                    r[:len(ids)]=ids
            guesses.attach(m,good,guesses.pack(rows,1024));guesses.attach(m,bad,guesses.pack(np.random.default_rng(1).integers(0,1024,(50,200)),1024))
            passes={}
            for f in (good,bad):
                for more in ((),('--memory','1')):
                    for a,b in zip(ask,base):r=run(f,*more,*a);self.assertEqual((r['text'],r['state'],r['tokens']),(b['text'],b['state'],b['tokens']));passes[f]=passes.get(f,0)+r['passes']*(a[1]=='0') # at .8 this model writes noise
            self.assertLess(passes[good],passes[bad]*.75)
class Drafted(Server):
    """All tests of the server with a draft model."""
    options=('--draft','itself')
class Limited(Server):
    """The same with weights and conversations on the disk."""
    options=('--memory','1')
class Program(unittest.TestCase):
    def test_key_and_commands(self):
        with tempfile.TemporaryDirectory() as d:
            m=d+'/m.zdram';rng=np.random.default_rng(3);synthetic.compact(m,seed=3,kv=1,calm=True,text=synthetic.tokenizer(rng)[0]);e=d+'/e.zdram';synthetic.exact(e,seed=1,text=synthetic.tokenizer(rng)[0])
            run=lambda *a,**k:subprocess.run([PROGRAM,*a],capture_output=True,timeout=60,**k);one=run('run',m,'--temperature','0','--max-tokens','30',TEXT[0]);self.assertEqual(one.returncode,0,one.stderr)
            for o in (('--memory','1'),('--memory','1','--ram-only'),('--threads','1'),('--memory','500')):self.assertEqual(run('run',m,'--temperature','0','--max-tokens','30',*o,TEXT[0]).stdout,one.stdout,o)
            self.assertEqual(run('run',m,'--temperature','0','--max-tokens','30',input=TEXT[0].encode()).stdout,one.stdout);talk=run('chat',m,'--temperature','0','--max-tokens','30',input=(TEXT[0]+'\n/memory\n/reset\n'+TEXT[0]+'\n/exit\n').encode());self.assertEqual(talk.stdout,one.stdout*2);self.assertIn(b'memory of this program',talk.stderr)
            self.assertEqual(run('run',e,'--memory','1','--temperature','0','--max-tokens','9','x').stdout,run('run',e,'--temperature','0','--max-tokens','9','x').stdout);i=json.loads(run('info',m,'--json').stdout);self.assertEqual((i['kind'],i['layers'],i['tokenizer']),('compact',3,True));b=json.loads(run('bench',m,'--json').stdout);self.assertGreater(b['prompt_ms'],0)
            for a,code in ((('run',m,'--nonsense','1','x'),2),(('dance',m),2),(('run',),2),(('run',m,'--threads','0','x'),2),(('run',d+'/missing','x'),1),(('serve',m,'--host','0.0.0.0','--port','1'),1)):r=run(*a);self.assertEqual(r.returncode,code,a);self.assertTrue(r.stderr)
            Path(d+'/bad').write_bytes(Path(m).read_bytes()[:-1]);self.assertEqual(run('info',d+'/bad').returncode,1)
            Server.model=m;p=Server.start(env=dict(ZERODRAM_KEY='secret'))
            try:
                b=dict(messages=[dict(role='user',content='Hi')],max_tokens=4)
                for head,want in (({},401),({'Authorization':'Bearer secreT'},401),({'Authorization':'Bearer secret'},200)):self.assertEqual(Server.call(b,head=head)[0],want)
                self.assertEqual(Server.call(None,'/health','GET')[0],401)
            finally:p.terminate();p.wait(20);p.stderr.close()
if __name__=='__main__':unittest.main()
