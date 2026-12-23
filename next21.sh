# the complete compression from varied texts, for the file and for the tuning: next21.sh NAME options ...
export PYTHONPATH=/content/zd/python
n=$1; F=/mnt/local-scratch; shift
python3 zlab.py run /content/m --stats $F/s3.pt --data /content/big3.npz --rows 2048 --tests 4 --damp .1 --pull .3 --half --fast \
  --cache 6.5 --every 6 --tune $F/tune$n --parts $F/parts$n --out later --keep $F/keep$n.pt "$@" 2>&1 |
  grep --line-buffered -v -i warn | tee /content/$n.log
