# the whole model: which step gives which size and quality (3e-5 left almost nothing of the experts)
cd /content/lab
export PYTHONPATH=/content/zd/python
quiet() { grep --line-buffered -v -i warn; }
B="run /content/m --stats /content/s.pt --data /content/big.npz --rows 256 --tests 4 --damp .03 --pull .3 --half --fast --cache 6.5 --every 12"
for x in "7e-6 5e-6" "4e-6 3e-6"; do
  set -- $x
  python3 zlab.py $B --step $1 --table $2 2>&1 | quiet | tee /content/step$1.log
done
