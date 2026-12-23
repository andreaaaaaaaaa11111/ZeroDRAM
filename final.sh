# After the compression B, with the programs of the published version: final.sh [STEPS]
F=/mnt/local-scratch; export PYTHONPATH=/content/zd2/python
cd /content/zd2/large
python3 - <<'PY'
import numpy as np
a, b = np.load('/content/texts.npz'), np.load('/content/big3.npz')
print('the published script makes the same texts:', [k + ' ' + str(np.array_equal(a[k], b[k])) for k in ('train', 'test', 'names')])
PY
python3 compress.py run /content/m --data /content/texts.npz --statistics $F/s3.pt --layers 2 --every 1 --parts /content/partsT --fast 2>&1 |
  grep --line-buffered -v -i warn | tee /content/T.log
for i in 0 1; do
  cmp /content/partsT/$i.experts $F/partsB/$i.experts && echo experts of layer $i: the same
  cmp /content/partsT/$i.pickle $F/partsB/$i.pickle && echo rest of layer $i: the same
done
ls -la /content/partsT $F/partsB | grep -E ' [01]\.'
N="--name Qwen3-30B-A3B-Instruct-2507 --license Apache-2.0 --origin https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507"
(python3 compress.py join /content/m --parts $F/partsB --out $F/B0.zdram $N > /content/joinB0.log 2>&1 &)
python3 tune.py $F/tuneB /content/m --steps ${1:-300} --out $F/tunedB.pt --keep $F/bestB.pt 2>&1 |
  grep --line-buffered -v -i warn | tee /content/tuneB.log
python3 compress.py join /content/m --parts $F/partsB --tuned $F/tunedB.pt --out $F/B.zdram $N 2>&1 | tee /content/joinB.log
python3 check.py $F/B.zdram $F/bestB.pt /content/m 2>&1 | tee /content/checkB.log
