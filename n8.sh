# Nemotron-Cascade-8B: statistics, compression, file, comparison. n8.sh [STEP TABLE ROWS]
D=/content/drive/MyDrive/ZeroDRAM; W=$D/work; R=/mnt/local-scratch; export PYTHONPATH=/content/zd5/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/zd5/large; mkdir -p $W/n8
quiet() { grep --line-buffered -v -E 'W12|[Ww]arn|ransformers'; }
[ -e $R/sn8.pt ] || python3 compress.py statistics $R/n8 --data $R/n8.npz --statistics $R/sn8.pt --rows 256 --fast 2>&1 | quiet > /content/sn8.log
tail -1 /content/sn8.log; cp $R/sn8.pt $R/n8.npz $W/n8/
python3 compress.py run $R/n8 --data $R/n8.npz --statistics $R/sn8.pt --rows ${3:-1024} --step ${1:-1.35e-5} --table ${2:-1.1e-5} --parts $R/partsN --keep $R/keepN.pt --fast 2>&1 | quiet > /content/n8.log
tail -12 /content/n8.log
python3 compress.py join $R/n8 --parts $R/partsN --out $R/nemotron-cascade-8b.zdram --name Nemotron-Cascade-8B --license nvidia-open-model-license --origin https://huggingface.co/nvidia/Nemotron-Cascade-8B 2>&1 | tail -2
cp $R/nemotron-cascade-8b.zdram $D/models/; cp /content/n8.log /content/sn8.log $W/logs/; echo "$(date +%T) Nemotron is on Drive"
