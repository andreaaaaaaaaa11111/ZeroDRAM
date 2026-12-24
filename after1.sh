# DeepSeek R1 8B: comparisons on the GPU with texts that were not used before
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd6/python
cd /content/zd6/large
one() { python3 compress.py compare "$@" --after 4 2>&1 | grep --line-buffered -v -E 'W12|[Ww]arn'; }
one $R/r1 --data /content/r1.npz --file $R/deepseek-r1-8b.zdram > /content/cmp-r1.log; tail -3 /content/cmp-r1.log
for q in UD-IQ3_XXS Q3_K_M Q4_K_M; do one $R/r1 --data /content/r1.npz --gguf $R/g/DeepSeek-R1-0528-Qwen3-8B-$q.gguf > /content/cmp-r1-$q.log; echo $q; tail -3 /content/cmp-r1-$q.log; done
for f in /content/cmp-*.log; do cp $f $W/logs/$(basename $f .log).txt; done; echo "$(date +%T) compared"
