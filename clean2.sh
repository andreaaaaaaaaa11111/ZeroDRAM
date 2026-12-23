# The published compressor on two layers: does it make the same bytes as the lab version did?
F=/mnt/local-scratch; export PYTHONPATH=/content/zd2/python
cd /content/zd2/large
python3 compress.py run /content/m --data /content/texts.npz --statistics $F/s3.pt --layers 2 --every 1 --parts /content/partsT --fast 2>&1 |
  grep --line-buffered -v -i warn | tee /content/T.log
for i in 0 1; do
  cmp /content/partsT/$i.experts $F/partsB/$i.experts && echo experts of layer $i: the same
  cmp /content/partsT/$i.pickle $F/partsB/$i.pickle && echo rest of layer $i: the same
done
