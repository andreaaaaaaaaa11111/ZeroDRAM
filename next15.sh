# quick comparisons with some layers: next15.sh NAME LAYERS options ...
cd /content/lab
n=$1; l=$2; shift 2
python3 zlab.py run /content/m --stats /content/s.pt --data /content/big2.npz --rows 256 --tests 4 --damp .03 --pull .3 --half --fast \
  --cache 6.5 --every $((l > 1 ? l - 1 : 1)) --layers $l "$@" > /content/$n.log 2>&1
{ echo "== $n $*"; grep -E "layer $((l - 1)):|weights:|Error|error:" /content/$n.log | grep -v what= | cut -c10-; } | tee -a /content/all.log
