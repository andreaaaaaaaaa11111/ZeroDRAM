import http.client, json, sys, threading, time, subprocess, socket
prog, model, mb, words = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
p = subprocess.Popen([prog, 'serve', model, '--port', '47399', '--memory', mb, *sys.argv[5:]], stderr=subprocess.DEVNULL)
def get(path):
    c = http.client.HTTPConnection('127.0.0.1', 47399, timeout=60); c.request('GET', path); return json.loads(c.getresponse().read())
for _ in range(600):
    try: get('/health'); break
    except OSError: time.sleep(.05)
stop = False
def watch():
    last = None
    while not stop:
        h = get('/health'); m, w = h['memory'], h['work']
        now = (time.time(), w['tokens'], w['experts_read'], w['bytes_read'])
        free = {k: int(subprocess.run(['sysctl', '-n', 'vm.' + k], capture_output=True, text=True).stdout) * 16384 / 1e9 for k in ('page_free_count', 'page_pageable_external_count')}
        if last: print(f"{now[0] - t0:5.1f} s process {m['process'] / 1e9:.2f} returned {m['returned'] / 1e9:.2f} held {m['weights_held'] / 1e9:.2f} conv {m['conversations'] / 1e9:.2f} | {(now[1] - last[1]) / (now[0] - last[0]):5.1f} tokens/s, {(now[2] - last[2]) / max(1, now[1] - last[1]):6.1f} read/token, {(now[3] - last[3]) / (now[0] - last[0]) / 1e9:.2f} GB/s | free {free['page_free_count']:.2f} files {free['page_pageable_external_count']:.2f}", flush=True)
        last = now; time.sleep(1)
t0 = time.time()
t = threading.Thread(target=watch); t.start()
time.sleep(4)
for q in ('Explain how a bicycle stays upright.', 'Write a Python function that merges two sorted lists.'):
    c = http.client.HTTPConnection('127.0.0.1', 47399, timeout=600)
    c.request('POST', '/v1/chat/completions', json.dumps(dict(messages=[dict(role='user', content=q)], max_tokens=words, seed=1)), {'Content-Type': 'application/json'})
    x = json.loads(c.getresponse().read()); print('--', x['usage'], flush=True)
stop = True; t.join(); p.terminate(); p.wait()
