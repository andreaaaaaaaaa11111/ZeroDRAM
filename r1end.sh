# after the run of R1: the file, Drive, and the comparison with GGUF files
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd5/python
cd /content/zd5/large
while pgrep -f 'compress.py run' > /dev/null; do sleep 3; done
cp /content/r1.log $W/logs/
python3 compress.py join $R/r1 --parts $R/partsR --out $R/deepseek-r1-8b.zdram --name DeepSeek-R1-0528-Qwen3-8B --license MIT --origin https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B 2>&1 | tail -3
cp $R/deepseek-r1-8b.zdram $D/models/; cp -r $R/partsR $R/keepR.pt $W/r1/; echo "$(date +%T) on Drive"
python3 /content/lab/ggufs.py unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF $R/g UD-IQ3_XXS Q3_K_M Q4_K_M 2>&1 | tail -3
one() { python3 compress.py compare $R/r1 --data /content/r1.npz --after 4 "$@" 2>&1 | grep -v -E 'W12|[Ww]arn'; }
one --file $R/deepseek-r1-8b.zdram > /content/cmp-ours.log; tail -4 /content/cmp-ours.log
for q in UD-IQ3_XXS Q3_K_M Q4_K_M; do one --gguf $R/g/DeepSeek-R1-0528-Qwen3-8B-$q.gguf > /content/cmp-$q.log; echo $q; tail -4 /content/cmp-$q.log; done
cp /content/cmp-*.log $W/logs/; echo "$(date +%T) compared"
