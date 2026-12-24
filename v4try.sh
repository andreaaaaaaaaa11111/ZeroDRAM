# settings for few samples per expert: errors of the first layers on new text
R=/mnt/local-scratch; export PYTHONPATH=/content/zd5/python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/zd5/large
while pgrep -f 'compress.py run' > /dev/null; do sleep 3; done
i=0
for c in "$@"; do
  i=$((i+1)); echo "== $c"
  python3 deepseek.py run $R/v4 --data /content/v4.npz --statistics $R/sv4.pt --layers 6 --rows 256 --step 1e-6 --dense 3 $c > /content/try$i.log 2>&1
  grep -E 'layer [345]:|Error|need' /content/try$i.log | cut -c 10-240; cp /content/try$i.log /content/drive/MyDrive/ZeroDRAM/work/logs/
done
