# after the run of Nemotron: comparisons on the GPU with texts that were not used before, then DeepSeek V4
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd6/python
cd /content/zd6/large
while pgrep -f 'compress.py (run|join)' > /dev/null || [ ! -e $D/models/nemotron-cascade-8b.zdram ]; do sleep 3; done
sleep 5
one() { python3 compress.py compare "$@" --after 4 2>&1 | grep --line-buffered -v -E 'W12|[Ww]arn'; }
one $R/n8 --data $R/n8.npz --file $R/nemotron-cascade-8b.zdram > /content/cmp-n8.log; tail -3 /content/cmp-n8.log
one $R/r1 --data /content/r1.npz --file $R/deepseek-r1-8b.zdram > /content/cmp-r1.log; tail -3 /content/cmp-r1.log
for q in UD-IQ3_XXS Q3_K_M Q4_K_M; do one $R/r1 --data /content/r1.npz --gguf $R/g/DeepSeek-R1-0528-Qwen3-8B-$q.gguf > /content/cmp-r1-$q.log; echo $q; tail -3 /content/cmp-r1-$q.log; done
cp /content/cmp-*.log $W/logs/; for f in /content/cmp-*.log; do cp $f $W/logs/$(basename $f .log).txt; done; echo "$(date +%T) compared"
