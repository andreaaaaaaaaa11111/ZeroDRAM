"""rows.py FILE.jsonl NAME: rows of the table 'Speed and memory' in docs/results.md"""
import json, sys
for l in open(sys.argv[1]):
    x = json.loads(l)
    v, n = sorted(x['tokens_per_second_all']), x['tokens']
    print('| %s | %g GB | %.1f (%.1f to %.1f) | %.1f | %.1f GB | %.1f GB | %.0f | %.0f | %s | disk %d' % (
        sys.argv[2], x['limit_mb'] / 1000, x['tokens_per_second'], v[0], v[-1], x['first_ms'] / 1000, x['system_bytes'] / 1e9,
        x['process_peak'] / 1e9, x['experts_used'] / n if 'experts_used' in x else -1, x['experts_read'] / n,
        f"{x['bytes_read'] / n / 1e6:,.0f}", x['disk_mb_s']))
