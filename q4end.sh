#!/bin/bash
# q4end.sh: after q4run.sh run and q4run.sh grams: writes the file of Qwen4, copies it to Drive, tries and compares it, and gives the
# machine back as soon as Drive has everything (not if /content/stay exists).
R=/content; D=/content/drive/MyDrive/ZeroDRAM; W=$D/work/q4; Z=$R/zq; F=$R/qwen4-35b.zdram; P=$Z/python/zerodram/zerodram
export PYTHONPATH=$Z/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
say() { echo "$(date +%T) $*" | tee -a $R/end.txt; }
while pgrep -f 'q4run.sh run' > /dev/null || pgrep -f 'q4run.sh grams' > /dev/null; do sleep 3; done
[ -s $R/partsQ/last.pickle ] && [ -s $R/partsQ/grams.bin ] || { say "a part is missing, nothing done"; exit 1; }
say "run and table are complete"
tail -3 $R/grams.txt >> $R/end.txt
(cd $Z/large && python3 qwen4.py join $R/q4 --parts $R/partsQ --out $F --name Qwen4-35B-A3B --origin https://huggingface.co/Qwen/Qwen4-35B-A3B) 2>&1 |
  grep -v -E '[Ww]arn' | tee -a $R/end.txt
[ -s $F ] || { say "no file"; exit 1; }
(cp $F $D/models/ && say "copied to the folder of Drive") &
(say "sha256 $(sha256sum $F)") &
$P info $F 2>&1 | head -30 >> $R/end.txt
g++ -std=c++20 -O2 -I$Z/include $R/lab2/bits.cpp -L$Z/python/zerodram -lzerodram -Wl,-rpath,$Z/python/zerodram -o $R/bits
for o in "8 0 0" "12 1 6000000000" "5 0 2500000000"; do say "threads flags memory: $o | $(timeout 900 $R/bits $F $o 2>&1 | tail -1)"; done
for q in 'Un treno parte alle 9:40 e viaggia per 2 ore e 35 minuti. A che ora arriva?' 'Write a Python function that checks if a number is prime.' \
  'Spiega a un bambino che cosa sono le stelle, in quattro frasi.' 'What is the capital of Australia, and why is it not Sydney?'; do
  say "== $q"; timeout 400 $P run $F --max-tokens 160 --temperature 0 "$q" >> $R/end.txt 2>&1; echo >> $R/end.txt
done
cp $R/end.txt $W/
say "compare"
(cd $Z/large && python3 qwen4.py compare $R/q4 --keep $R/keepQ.pt --file $F) 2>&1 | grep -v -E '[Ww]arn' | tee -a $R/end.txt
wait
cp $R/end.txt $W/; cp $R/run.txt $W/run2.txt
[ "$(stat -c %s $F)" = "$(stat -c %s $D/models/$(basename $F))" ] || { say "the copy is not complete"; exit 1; }
sent() { awk '/eth0/ {print $10}' /proc/net/dev; }
quiet=0; while [ $quiet -lt 9 ]; do a=$(sent); sleep 20; [ $(($(sent) - a)) -lt 3000000 ] && quiet=$((quiet + 1)) || quiet=0; done
say "nothing goes out any more"; cp $R/end.txt $W/; sleep 60
[ -e $R/stay ] || curl -s -X POST "http://$TBE_RUNTIME_ADDR/unassign"
