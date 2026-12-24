# Nemotron: rounds the first layers again (some columns were too long for 32 bits), then file and comparison. After that
# the full run of DeepSeek V4. n8fix.sh LAYERS
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd6/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/zd6/large; mkdir -p $W/n8 $W/logs
quiet() { grep --line-buffered -v -E 'W12|[Ww]arn|ransformers'; }
while pgrep -f 'after1.sh' > /dev/null; do sleep 2; done
python3 compress.py run $R/n8 --data $R/n8.npz --statistics $R/sn8.pt --rows 1024 --step 1.35e-5 --table 1.1e-5 --parts $R/partsN6 --layers $1 --fast 2>&1 | quiet > /content/n8fix.log
tail -5 /content/n8fix.log
for ((i = 0; i < $1; i++)); do [ -e $R/partsN6/$i.pickle ] || exit; done
mkdir -p $R/partsNold; for ((i = 0; i < $1; i++)); do mv $R/partsN/$i.pickle $R/partsNold/; cp $R/partsN6/$i.pickle $R/partsN/; done
python3 compress.py join $R/n8 --parts $R/partsN --out $R/nemotron-cascade-8b.zdram --name Nemotron-Cascade-8B --license nvidia-open-model-license --origin https://huggingface.co/nvidia/Nemotron-Cascade-8B 2>&1 | tail -2
[ -e $R/nemotron-cascade-8b.zdram ] || exit
cp $R/nemotron-cascade-8b.zdram $D/models/ & cp /content/n8.log /content/n8fix.log /content/sn8.log $W/logs/
python3 compress.py compare $R/n8 --data $R/n8.npz --file $R/nemotron-cascade-8b.zdram --after 4 2>&1 | quiet > /content/cmp-n8.log; tail -3 /content/cmp-n8.log; cp /content/cmp-n8.log $W/logs/cmp-n8.txt
wait; echo "$(date +%T) Nemotron is on Drive"
bash /content/lab/v4run.sh
