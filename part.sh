# part.sh PROGRAM MODEL SHA GB: a part of a model in $PARTLY, from a server on this computer
f=${2:t}; mkdir -p $PARTLY; rm -f $PARTLY/$f.part
$PY - $PARTLY $2 $3 <<'P'
import json, os, sys
d, p, sha = sys.argv[1:]
json.dump(dict(models=[dict(id='m', file=os.path.basename(p), name='m', bytes=os.path.getsize(p), experts=1, sha256=sha, url='http://127.0.0.1:18765/' + os.path.basename(p))]), open(d + '/list.json', 'w'))
P
$PY ${0:h}/shelf.py 18765 0 0 $2 & s=$!
sleep 1
ZERODRAM_MODELS=$PARTLY/list.json ZERODRAM_FOLDER=$PARTLY $1 get m --disk $(( $4 * 1000 )) 2>&1 | tail -c 300 | tr '\r' '\n' | tail -2
kill $s
