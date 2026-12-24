# DeepSeek V4 Flash, the whole model. v4run.sh [ROWS STEP DENSE]. Finished layers go to Drive one by one.
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work/v4; R=/mnt/local-scratch; P=/content/partsV; export PYTHONPATH=/content/zd6/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -e /content/speed.txt ] || bash /content/lab/speed.sh > /dev/null 2>&1  # before, because nothing else may use the GPU meanwhile
mkdir -p $P $W/parts; cd /content/zd6/large
cp /content/zd7/large/deepseek.py .
cp -n /content/v4.npz $W/
(for i in whole $(seq 0 42); do
   if [ $i = whole ]; then until [ -e $P/0.npy ]; do sleep 5; done; else until [ -e $P/$i.npy ]; do sleep 5; done; fi
   for x in pickle experts npy; do [ -e $P/$i.$x ] && cp $P/$i.$x $W/parts/; done
   cp /content/v4.log $W/v4.txt
 done; cp $P/whole.pickle $W/parts/; cp /content/v4.log $W/v4.txt; echo "$(date +%T) all layers are on Drive") > /content/v4copy.log 2>&1 &
python3 deepseek.py run $R/v4 --data /content/v4.npz --statistics $R/sv4.pt --rows ${1:-1024} --step ${2:-1e-6} --dense ${3:-3} --parts $P --every 1 --after 4 --tests 4 --exam 48 --keep $R/keepV.pt 2>&1 | grep --line-buffered -v -E 'W12|[Ww]arn' > /content/v4.log
tail -5 /content/v4.log; cp /content/v4.log $W/v4.txt; cp $R/keepV.pt $W/
