"""A server on this computer that sends parts of files as slowly as a network: python shelf.py PORT MB_PER_SECOND DELAY FILE [NAME ...]
Writes list.json for ZERODRAM_MODELS next to itself: --list FOLDER"""
import http.server, json, os, sys, threading, time

port, speed, delay = int(sys.argv[1]), float(sys.argv[2]) * 1e6, float(sys.argv[3])
files = {os.path.basename(p): p for p in sys.argv[4:]}
lock, free = threading.Lock(), [0.]
total = [0, 0]


class Shelf(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        if self.path == '/total':
            body = json.dumps(total).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        p = files[self.path.strip('/')]
        size = os.path.getsize(p)
        a, b = (int(x) for x in self.headers['Range'][6:].split('-'))
        total[0] += 1
        time.sleep(delay)
        self.send_response(206)
        self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
        self.send_header('Content-Length', str(b + 1 - a))
        self.end_headers()
        with open(p, 'rb') as f:
            f.seek(a)
            n = b + 1 - a
            try:
                while n:
                    block = f.read(min(n, 65536))
                    n -= len(block)
                    if speed:
                        with lock:  # all connections share the speed
                            now = time.monotonic()
                            free[0] = max(free[0], now) + len(block) / speed
                            wait = free[0] - now
                        if wait > 0:
                            time.sleep(wait)
                    self.wfile.write(block)
                    total[1] += len(block)
            except OSError:
                pass

    def log_message(self, *a):
        pass


http.server.ThreadingHTTPServer(('127.0.0.1', port), Shelf).serve_forever()
