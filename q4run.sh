#!/bin/bash
# q4run.sh STAGE: Qwen4-35B-A3B on a machine with one GPU. Finished layers go to Drive at once.
R=/content; D=/content/drive/MyDrive/ZeroDRAM/work/q4; Z=$R/zd
export PYTHONPATH=$Z/python PATH=$PATH:/usr/local/cuda/bin PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
SET="--data $R/q4.npz --statistics $R/sq4.pt --book $R/book.npy --rows ${ROWS:-896} --exam 49 --step ${STEP:-7e-6} --dense ${DENSE:-1.5} --table 1.6e-5 --group ${GROUP4:-16}"
case $1 in
setup)
  (hf download Qwen/Qwen4-35B-A3B --local-dir $R/q4 > $R/dl.log 2>&1; date +%T >> $R/dl.log) &
  git clone -q -b qwen4 https://github.com/andreaaaaaaaaa11111/ZeroDRAM.git $Z; (cd $Z && NVCC=none ./build.sh > $R/build.log 2>&1)
  cp $D/q4.npz $D/sq4.pt $R/; ls -la $R/*.npz $R/*.pt; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | sed -n 2p; df -h $R | tail -1;;
trial) cd $Z/large && python3 qwen4.py run $R/q4 $SET --layers ${2:-3} --parts $R/trial 2>&1 | grep --line-buffered -v -E '[Ww]arn' | tee $R/trial.txt;;
grams) # beside the run
  CUDA_VISIBLE_DEVICES= nice -n 19 python3 $(dirname $0)/grams_cpu.py $R/q4 $R/book.npy $R/partsQ/grams.bin ${2:-8} 2>&1 | tee $R/grams.txt; cp $R/partsQ/grams.bin $R/grams.txt $D/parts2/;;
run) cd $Z/large && python3 qwen4.py run $R/q4 $SET --parts $R/partsQ --copy $D/parts2 --keep $R/keepQ.pt 2>&1 | grep --line-buffered -v -E '[Ww]arn' | tee $R/run.txt
  cp $R/run.txt $D/run2.txt; cp $R/keepQ.pt $D/;;
esac
