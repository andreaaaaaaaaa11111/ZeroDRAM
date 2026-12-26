"""Runs one share of all tests: python share.py 2/3

Every file of tests is in exactly one of the shares, and those that read experts are there once more with packed
experts. So the shares together are all tests, and several machines need less time for them than one."""
import glob
import os
import subprocess
import sys

# seconds on the slowest machine, a Mac with an Intel processor. A file that is missing here counts as a minute
PLAIN = dict(test_source=263, test_engine=257, test_gpu=238, test_light=234, test_deep=122, test_hybrid=105, test_library=64,
             test_packed=53, test_server=45, test_files=27, test_text=22, test_reader=21, test_program=19, test_tools=18,
             test_page=12, test_app=9)
PACKED = dict(test_engine=259, test_source=256, test_light=209, test_deep=90, test_hybrid=55)


def shares(parts):
    files = [os.path.basename(f)[:-3] for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test*.py'))]
    units = [(PLAIN.get(f, 60), f, False) for f in files] + [(PACKED[f], f, True) for f in PACKED]
    out = [[] for _ in range(parts)]
    for unit in sorted(units, reverse=True):  # the longest first, each to the share with the least so far
        min(out, key=lambda share: sum(seconds for seconds, *_ in share)).append(unit)
    return out


if __name__ == '__main__':
    share, parts = map(int, sys.argv[1].split('/'))
    failed = []
    for _, name, packed in shares(parts)[share - 1]:
        print(f'\n== {name}' + ' with packed experts' * packed, flush=True)
        env = {k: v for k, v in os.environ.items() if k != 'ZERODRAM_STORAGE'} | ({'ZERODRAM_STORAGE': '1'} if packed else {})
        if subprocess.run([sys.executable, '-m', 'unittest', '-v', name], env=env).returncode:
            failed.append(name + ' (packed)' * packed)
    sys.exit('failed: ' + ', '.join(failed) if failed else 0)
