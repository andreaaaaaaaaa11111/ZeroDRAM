"""cool.py [HOT] [COLD] -- COMMAND ..: runs a program on the slow cores only, and stops it while the Mac is warm.
Above HOT degrees everything waits until it is below COLD again."""
import os, signal, subprocess, sys, time
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
i = sys.argv.index('--')
hot, cold = [float(x) for x in sys.argv[1:i]] or (60., 50.)
p = subprocess.Popen(['/usr/sbin/taskpolicy', '-c', os.environ.get('LEVEL', 'utility')] + sys.argv[i + 1:], start_new_session=True)
most, waited, stopped, t = 0., 0., False, time.time()


def end(*_):
    os.killpg(p.pid, signal.SIGCONT)
    os.killpg(p.pid, signal.SIGTERM)
    sys.exit(1)


signal.signal(signal.SIGTERM, end)
signal.signal(signal.SIGINT, end)
while p.poll() is None:
    time.sleep(2)
    try:
        v = [float(x) for x in subprocess.run([S + '/temp'], capture_output=True, text=True).stdout.split()]
    except Exception:
        continue
    most = max(most, v[0])
    if not stopped and (v[0] > hot or v[3] > 0):
        os.killpg(p.pid, signal.SIGSTOP)
        stopped, since = True, time.time()
    elif stopped and v[0] < cold:
        os.killpg(p.pid, signal.SIGCONT)
        stopped = False
        waited += time.time() - since
print(f'[cool: hottest {most:.0f} C, waited {waited:.0f} of {time.time() - t:.0f} s]', flush=True)
sys.exit(p.returncode)
