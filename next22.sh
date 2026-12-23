# tuning, file and check after next21.sh: next22.sh NAME STEPS. The new engine is in /content/zd2
export PYTHONPATH=/content/zd2/python
n=$1; F=/mnt/local-scratch
python3 tune.py $F/tune$n /content/m --rows 16 --steps $2 --every 100 --pack 16 --out $F/tuned$n.pt --keep $F/best$n.pt 2>&1 |
  grep --line-buffered -v -i warn | tee /content/tune$n.log
python3 zlab.py join /content/m --parts $F/parts$n --tuned $F/tuned$n.pt --out $F/$n.zdram 2>&1 | tee /content/join$n.log
python3 check.py $F/$n.zdram $F/best$n.pt /content/m 2>&1 | tee /content/check$n.log
