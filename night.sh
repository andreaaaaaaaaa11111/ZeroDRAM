# Compresses both DeepSeek models on a fresh Colab machine. Every result goes to Drive at once.
# tmux; bash night.sh
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; L=/content/lab; Z=/content/zd
R=/mnt/local-scratch; [ -w $R ] || { R=/content/r; mkdir -p $R; }
export PYTHONPATH=$Z/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ls $W/texts4.npz || exit 1 # Drive must be connected
mkdir -p $W/logs $W/r1 $W/v4
say() { echo "$(date +%T) == $*" | tee -a /content/night.log; }
quiet() { grep --line-buffered -v -E 'W12|[Ww]arn|ransformers'; }
(while sleep 45; do cp /content/*.log $W/logs/ 2>/dev/null; done) &
say "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader), $(nproc) CPUs, $R $(df -h $R | tail -1 | awk '{print $4}') free, /content $(df -h /content | tail -1 | awk '{print $4}') free"
[ $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) -gt 70000 ] || { say 'the GPU is too small'; exit 1; }
[ -d $Z ] || git clone -q -b next https://github.com/andreaaaaaaaaa11111/ZeroDRAM.git $Z
cd $Z && say "$(git log --oneline | head -1)" && NVCC=none ./build.sh > /content/build.log 2>&1; say "$(tail -1 /content/build.log)"
cp $W/texts4.npz $R/
python3 $L/get.py deepseek-ai/DeepSeek-R1-0528-Qwen3-8B $R/r1 2>&1 | tail -1 | tee -a /content/night.log
(python3 $L/get.py deepseek-ai/DeepSeek-V4-Flash-0731 $R/v4 2>&1 | tail -1 >> /content/night.log; say 'V4 is here'; touch $R/v4.here) &
python3 $L/r1texts.py $R/texts4.npz $R/r1 $R/r1.npz 2>&1 | quiet > /content/r1texts.log; cp $R/r1.npz $W/; say 'texts for R1'
cd $Z/large
r1() { # the model with 8 billion weights
  python3 compress.py statistics $R/r1 --data $R/r1.npz --statistics $R/sr1.pt --rows 256 --fast 2>&1 | quiet > /content/sr1.log
  cp $R/sr1.pt $W/r1/; say 'statistics of R1'
  python3 compress.py run $R/r1 --data $R/r1.npz --statistics $R/sr1.pt --rows 2048 --step 1.35e-5 --table 1.1e-5 --parts $R/partsR --keep $R/keepR.pt --fast 2>&1 | quiet > /content/r1.log
  say "R1: $(tail -1 /content/r1.log)"
  cp -r $R/partsR $R/keepR.pt $W/r1/
  python3 compress.py join $R/r1 --parts $R/partsR --out $R/deepseek-r1-8b.zdram --name DeepSeek-R1-0528-Qwen3-8B --license MIT --origin https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B 2>&1 | quiet | tee -a /content/night.log
  cp $R/deepseek-r1-8b.zdram $D/models/; say 'R1 is on Drive'
}
test1() { # its quality, next to that of GGUF files
  python3 $L/ggufs.py unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF $R/g UD-IQ3_XXS Q3_K_M Q4_K_M > /content/ggufs.log 2>&1
  python3 compress.py compare $R/r1 --data $R/r1.npz --after 4 --file $R/deepseek-r1-8b.zdram 2>&1 | quiet > /content/cmp-ours.log
  for q in UD-IQ3_XXS Q3_K_M Q4_K_M; do python3 compress.py compare $R/r1 --data $R/r1.npz --after 4 --gguf $R/g/DeepSeek-R1-0528-Qwen3-8B-$q.gguf 2>&1 | quiet > /content/cmp-$q.log; done
  say 'comparison of R1'
}
v4() { # the model with 284 billion weights
  until [ -e $R/v4.here ]; do sleep 5; done
  [ -e $R/v4.npz ] || python3 $L/v4texts.py $R/r1.npz $R/r1 $R/v4 $R/v4.npz 2>&1 | quiet > /content/v4texts.log
  cp $R/v4.npz $W/
  if [ -e $W/v4/sv4.pt ]; then cp $W/v4/sv4.pt $R/; else
    python3 deepseek.py statistics $R/v4 --data $R/v4.npz --statistics $R/sv4.pt --rows 64 2>&1 | quiet > /content/sv4.log
    cp $R/sv4.pt $W/v4/
  fi
  say 'statistics of V4'
  wait $T1 # the comparison needs the GPU, too
  (while sleep 30; do for i in $(seq 0 42); do if [ -e $R/partsV/$i.npy ] && [ ! -e $W/v4/$i.npy ]; then sleep 2; cp $R/partsV/$i.pickle $R/partsV/$i.experts $W/v4/ && cp $R/partsV/$i.npy $W/v4/; fi; done; done) &
  python3 deepseek.py run $R/v4 --data $R/v4.npz --statistics $R/sv4.pt --rows ${ROWS:-1024} --step 1e-6 --dense 3 --parts $R/partsV --every 6 2>&1 | quiet > /content/v4.log
  say "V4: $(tail -1 /content/v4.log)"
  sleep 60; cp $R/partsV/whole.pickle $W/v4/; ls $W/v4 | wc -l
  say 'V4 is on Drive'
}
[ -e $D/models/deepseek-r1-8b.zdram ] || r1
test1 & T1=$!
v4
