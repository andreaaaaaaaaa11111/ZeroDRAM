# cheaper weights that every token needs, two runs at once
cd /content/lab
export PYTHONPATH=/content/zd/python
B="run /content/m --stats /content/s.pt --data /content/big.npz --rows 256 --tests 4 --damp .03 --pull .3 --half --fast --cache 6.5 --every 24"
one() {
  n=$1; shift
  python3 zlab.py $B "$@" > /content/$n.log 2>&1
  { echo "== $n"; grep -E "layer 47|weights:|all|Error|error:" /content/$n.log | grep -v what=; } | tee -a /content/all.log
}
one d15 --step 7e-6 --table 7e-6 --floor 4e-6 --dense 1.5 &
one d1p --step 7e-6 --table 7e-6 --floor 4e-6 --prior 4096 &
wait
