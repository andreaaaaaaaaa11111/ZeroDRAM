# Nemotron again, all layers: later layers correct the errors of the earlier ones, so a few layers cannot be exchanged. Then file,
# comparison with files of others (GGUF files in $R/gn), and the full run of DeepSeek V4.
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd6/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/zd6/large; mkdir -p $W/n8 $W/logs; rm -rf $R/partsN6 $R/partsNold $R/partsN
quiet() { grep --line-buffered -v -E 'W12|[Ww]arn|ransformers'; }
python3 compress.py run $R/n8 --data $R/n8.npz --statistics $R/sn8.pt --rows 1024 --step 1.35e-5 --table 1.1e-5 --parts $R/partsN --keep $R/keepN.pt --fast 2>&1 | quiet > /content/n8.log
tail -12 /content/n8.log; cp /content/n8.log $W/logs/n8.txt; [ -e $R/partsN/35.pickle ] || exit
rm $R/nemotron-cascade-8b.zdram
(python3 compress.py join $R/n8 --parts $R/partsN --out $R/nemotron-cascade-8b.zdram --name Nemotron-Cascade-8B --license nvidia-open-model-license --origin https://huggingface.co/nvidia/Nemotron-Cascade-8B 2>&1 | tail -2
 cp $R/nemotron-cascade-8b.zdram $D/models/; echo "$(date +%T) Nemotron is on Drive") > /content/n8join.log 2>&1 &
sleep 20
for f in $R/gn/*.gguf; do
  n=$(basename $f .gguf); python3 compress.py compare $R/n8 --data $R/n8.npz --gguf $f --after 4 2>&1 | quiet > /content/cmp-n8-${n##*-8B-}.log; cp /content/cmp-n8-${n##*-8B-}.log $W/logs/cmp-n8-${n##*-8B-}.txt
done
wait; cat /content/n8join.log; [ -e $R/nemotron-cascade-8b.zdram ] || exit
python3 compress.py compare $R/n8 --data $R/n8.npz --file $R/nemotron-cascade-8b.zdram --after 4 2>&1 | quiet > /content/cmp-n8.log; tail -3 /content/cmp-n8.log; cp /content/cmp-n8.log $W/logs/cmp-n8.txt
bash /content/lab/v4run.sh
