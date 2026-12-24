# The three finished models in new files, whose scales use the whole range of half precision, and how good these are on texts that
# nothing was chosen with. Then the full run of DeepSeek V4.
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd6/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/zd6/large
quiet() { grep --line-buffered -v -E 'W12|[Ww]arn|ransformers'; }
join() { python3 compress.py join "$@" 2>&1 | quiet | tail -2; }
(mkdir -p $R/partsC; cp -n $W/partsC/* $R/partsC/; echo "$(date +%T) parts of the 30B are here"; ls $R/partsC | wc -l
 join /content/m --parts $R/partsC --tuned $R/tunedC.pt --out $R/qwen3-30b.zdram --name Qwen3-30B-A3B-Instruct-2507 --license Apache-2.0 \
   --origin https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507; ls -l $R/qwen3-30b.zdram) > /content/again30.log 2>&1 &
last=$!
(join $R/r1 --parts $R/partsR --out $R/deepseek-r1-8b.zdram --name DeepSeek-R1-0528-Qwen3-8B --license MIT --origin https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
 python3 compress.py compare $R/r1 --data /content/r1.npz --file $R/deepseek-r1-8b.zdram --after 4 2>&1 | quiet > /content/cmp-r1-new.log; cp /content/cmp-r1-new.log $W/logs/cmp-r1-new.txt) &
one=$!
(join $R/n8 --parts $R/partsN --out $R/nemotron-cascade-8b.zdram --name Nemotron-Cascade-8B --license nvidia-open-model-license --origin https://huggingface.co/nvidia/Nemotron-Cascade-8B
 python3 compress.py compare $R/n8 --data $R/n8.npz --file $R/nemotron-cascade-8b.zdram --after 4 2>&1 | quiet > /content/cmp-n8-new.log; cp /content/cmp-n8-new.log $W/logs/cmp-n8-new.txt)
wait $one; tail -n 2 /content/cmp-r1-new.log; tail -n 2 /content/cmp-n8-new.log
wait $last; cat /content/again30.log
python3 compress.py compare /content/m --data /content/texts4.npz --file $R/qwen3-30b.zdram --after 4 2>&1 | quiet > /content/cmp-30-new.log; cp /content/cmp-30-new.log $W/logs/cmp-30-new.txt; tail -n 2 /content/cmp-30-new.log
(cp $R/deepseek-r1-8b.zdram $R/nemotron-cascade-8b.zdram $R/qwen3-30b.zdram $D/models/; echo "$(date +%T) the new files are on Drive") > /content/again-copy.log 2>&1 &
[ "$1" = stop ] || bash /content/lab/v4run.sh
