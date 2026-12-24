#!/bin/bash
# speed.sh: speed and two answers of the dense models on this machine, while the compressor of V4 pauses.
P=$(pgrep -f 'deepseek.py run' | tr '\n' ' ')
[ -n "$P" ] && kill -STOP $P
trap '[ -n "$P" ] && kill -CONT $P; echo "goes on: $P"' EXIT
sleep 3
R=/mnt/local-scratch; Z=/content/zd6/python/zerodram/zerodram; D=/content/drive/MyDrive/ZeroDRAM/work/logs
{
date -u; nvidia-smi | grep MiB
for f in deepseek-r1-8b nemotron-cascade-8b; do
  [ -f $R/$f.zdram ] || continue
  echo "== $f"
  timeout 100 $Z bench $R/$f.zdram --context 1024 --gpu --json
  timeout 100 $Z bench $R/$f.zdram --context 1024 --json
  timeout 100 $Z run $R/$f.zdram --gpu --max-tokens 1200 --temperature 0.6 --top-p 0.95 --seed 1 --think 'Un treno parte alle 9:40 e viaggia per 2 ore e 35 minuti, con una sosta di 12 minuti compresa. A che ora arriva? Rispondi in italiano.'
  echo
  timeout 100 $Z run $R/$f.zdram --gpu --max-tokens 1200 --temperature 0.6 --top-p 0.95 --seed 2 --think 'Write a Python function that returns the longest palindromic substring of a string, and explain its complexity in one sentence.'
  echo
done
date -u
} 2>&1 | tee /content/speed.txt
cp /content/speed.txt $D/speed8b.txt
