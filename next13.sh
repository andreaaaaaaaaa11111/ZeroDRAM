# the first complete compression: 2,048 rows, everything kept for the file and for the tuning. next13.sh NAME options ...
cd /content/lab
export PYTHONPATH=/content/zd/python
n=$1; shift
python3 zlab.py run /content/m --stats /content/s.pt --data /content/big.npz --rows 2048 --tests 4 --damp .03 --pull .3 \
  --half --fast --cache 6.5 --every 6 --tune /content/tune$n --parts /content/parts$n --out later --keep /content/keep$n.pt "$@" 2>&1 |
  grep --line-buffered -v -i warn | tee /content/$n.log
