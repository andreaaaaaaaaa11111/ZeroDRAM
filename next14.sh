# Are the weights fitted too closely to the sample texts? 256 rows, the questions of MMLU are unlike all samples.
# next14.sh NAME options ...
cd /content/lab
export PYTHONPATH=/content/zd/python
n=$1; shift
python3 zlab.py run /content/m --stats /content/s.pt --data /content/big2.npz --rows 256 --tests 4 --damp .03 --pull .3 --half --fast \
  --cache 6.5 --every 24 "$@" > /content/$n.log 2>&1
{ echo "== $n $*"; grep -E "layer 47|weights:| KL |right answers|Error|error:" /content/$n.log | grep -v what= | cut -c10-; } | tee -a /content/all.log
