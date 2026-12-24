"""stress.py PROGRAM MODEL LIMIT_MB [WORDS]: four long texts at once, then short questions; the peak of the process against the limit"""
import json, subprocess, sys, threading, time, urllib.request
program, model, limit = sys.argv[1:4]
words = int(sys.argv[4]) if len(sys.argv) > 4 else 900
port = 8391
p = subprocess.Popen([program, 'serve', model, '--memory', limit, '--port', str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
url = f'http://127.0.0.1:{port}'
def get(path):
    return json.load(urllib.request.urlopen(url + path, timeout=100))
def ask(text, n):
    r = urllib.request.Request(url + '/v1/chat/completions', json.dumps(
        {'messages': [{'role': 'user', 'content': text}], 'max_tokens': n, 'temperature': 0}).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=300))
try:
    for _ in range(200):
        try: get('/health'); break
        except OSError: time.sleep(.1)
    t = time.time()
    vocabulary = open(__file__).read().split() + 'the river of a small town in winter has old bridges and many birds that sing at night'.split()
    texts = [' '.join(vocabulary[(i * (7 + k) + k) % len(vocabulary)] for i in range(words)) for k in range(4)]
    out = [None] * 4
    def go(i): out[i] = ask(texts[i] + '\nWhat is this text about?', 40)
    job = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    for j in job: j.start()
    for j in job: j.join()
    more = ask('Name three rivers of Italy.', 40)
    e = get('/engine')
    print(limit, 'MB:', 'prompt tokens', [o['usage']['prompt_tokens'] for o in out], '%.0f s' % (time.time() - t),
          {k: v for k, v in e.items() if not isinstance(v, (list, dict)) and ('peak' in k or 'mem' in k or 'limit' in k or 'foot' in k)},
          {k: v for k, v in (e.get('memory') or {}).items()} if isinstance(e.get('memory'), dict) else '')
    print(more['choices'][0]['message']['content'][:90].replace('\n', ' '))
finally:
    p.terminate(); p.wait()
