import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    if 'mode' not in r: continue
    print(r['mode'], 'all: %.1f tok/s %.1f W %d mJ' % (r['tokens'], r['watt'], r['mj']))
    for x in r['lines']: print('  %4d s %5.1f tok/s %5.1f W %4d mJ low %.2f  %s' % (x['seconds'], x['tokens'], x['watt'], x['mj'], x['slow'], x['heat']))
