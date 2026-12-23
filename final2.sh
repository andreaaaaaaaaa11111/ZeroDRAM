# The finished file of the 30B model with the newest engine in /content/zd4: equal bits everywhere, speeds, quality with --skip.
F=/mnt/local-scratch; Z=/content/zd4; f=$F/C.zdram
export PYTHONPATH=$Z/python ZERODRAM_PAUSE=0
cd /content/lab
g++ -std=c++20 -O2 -I$Z/include bits.cpp -L$Z/python/zerodram -lzerodram -Wl,-rpath,$Z/python/zerodram -o /content/bits4 || exit 1
(
/content/bits4 $f 12 0 0 0            # GPU
/content/bits4 $f 12                  # CPU
/content/bits4 $f 7 0 3000000000      # CPU with 3 GB
/content/bits4 $f 12 0 2000000000 0 3000000000
/content/bits4 $f 12 0 1000000000 0 1000000000
) 2>&1 | tee /content/bitsC.log
sed "s#/content/zd2#$Z#" speed.sh > /content/speed4.sh
rm -f /content/answers_C_{gpu,cpu}.jsonl
bash /content/speed4.sh $f /content/answers_C_gpu.jsonl gpu 2>&1 | tee /content/speedC_gpu.log
z=$Z/python/zerodram/zerodram
for o in "--gpu" "--gpu --gpu-memory 4000" ""; do
  for c in 1024 4096; do echo "bench $o $c"; $z bench $f $o --context $c --json; done
done 2>&1 | tee /content/benchC.log
cd $Z/large
python3 check.py $f $F/lastC.pt /content/m 2>&1 | grep --line-buffered -v -i warn | tee /content/checkC.log
python3 compress.py compare /content/m --data /content/texts4.npz --file $f --after 4 --skip .1 2>&1 | grep --line-buffered -v -i warn | tee /content/cmp_C_skip.log
echo finished
