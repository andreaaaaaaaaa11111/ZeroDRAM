# the whole model: early routes, then which step gives which size and quality
cd /content/lab
export PYTHONPATH=/content/zd/python
quiet() { grep --line-buffered -v -i warn; }
python3 ahead.py /content/m /content/s.pt 16 2>&1 | quiet | tee /content/ahead.log
B="run /content/m --stats /content/s.pt --data /content/big.npz --rows 256 --tests 4 --damp .03 --pull .3 --half --fast --cache 6.5 --every 12"
for x in "3e-5 2e-5" "1.8e-5 1.2e-5" "1.1e-5 .7e-5"; do
  set -- $x
  python3 zlab.py $B --step $1 --table $2 2>&1 | quiet | tee /content/step$1.log
done
