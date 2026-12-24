#!/bin/bash
# v4test.sh STAGE: the finished file of DeepSeek V4. Stages: room join build digest compare chat limits. Results go to Drive one by one.
R=/mnt/local-scratch; D=/content/drive/MyDrive/ZeroDRAM; W=$D/work/v4; F=$R/deepseek-v4-flash.zdram; Z=${ZD:-/content/zd7}
P=$Z/python/zerodram/zerodram; T=/content/v4test; mkdir -p $T $W
export PYTHONPATH=$Z/python PATH=$PATH:/usr/local/cuda/bin
keep() { tee $T/$1.txt; cp $T/$1.txt $W/$1.txt; }
case $1 in
room) # what goes is on Drive or can be computed or loaded again
  ls $D/work/partsC | wc -l; ls $D/work/r1 $D/work/n8 | head -5; ls -la $D/models
  rm -rf $R/partsC $R/partsN $R/partsR $R/n8 $R/r1; rm -f $R/{sn8,sr1,s4,tunedC,keepN,keepR}.pt; df -h $R /content | tail -2;;
join)
  (cd $Z/large && time python3 deepseek.py join $R/v4 --parts /content/partsV --out $F --name DeepSeek-V4-Flash-0731 --license MIT \
    --origin https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) 2>&1 | keep join; ls -la $F
  (cp $F $D/models/ && echo "$(date +%T) the file is on Drive" >> /content/v4copy.log) &;;
build)
  cd $Z && ./build.sh 2>&1 | tail -2; $P --version
  g++ -std=c++20 -O2 -Iinclude /content/lab/bits.cpp -Lpython/zerodram -lzerodram -Wl,-rpath,$Z/python/zerodram -o $T/bits && echo bits built;;
digest) # the same bits with every limit and thread count
  { for o in "8 0 0" "12 1 100000000000" "5 0 24000000000"; do echo "$(date +%T) threads flags memory: $o"; timeout 1200 $T/bits $F $o; done; date +%T; } 2>&1 | keep digest;;
compare)
  cd $Z/large && python3 deepseek.py compare $R/v4 --keep $R/keepV.pt --file $F --most ${2:-8} --skip ${3:-0} 2>&1 | grep -v -E 'W12|[Ww]arn' | keep compare${3:-0};;
chat)
  { for q in 'Un treno parte alle 9:40 e viaggia per 2 ore e 35 minuti. A che ora arriva?' 'Write a Python function that checks if a number is prime.' \
      'Spiega a un bambino che cosa sono le stelle, in quattro frasi.' 'What is the capital of Australia, and why is it not Sydney?'; do
      echo "== $q"; timeout 600 $P run $F --memory 100000 --max-tokens 200 --temperature 0 "$q"; echo; done; } 2>&1 | keep chat;;
limits) # MB ...
  shift; cd $Z/bench; for m in "$@"; do timeout 2400 python3 open.py $T/open.jsonl v4=$F,$m --questions 2 --words 60 --wait 20; done 2>&1 | tee -a $T/limits.txt
  cp $T/open.jsonl $W/open.txt; cp $T/limits.txt $W/limits.txt;;
esac
