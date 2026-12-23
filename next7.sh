# the whole way with the first two layers of the model with experts
cd /content/lab
export PYTHONPATH=/content/zd/python
quiet() { grep -v -i warn; }
python3 mini.py /content/m /content/m2 2
python3 zlab.py stats /content/m2 --data /content/big.npz --stats /content/m2.pt --rows 24 2>&1 | quiet | tail -3
rm -rf /content/parts2 /content/tune2
python3 zlab.py run /content/m2 --stats /content/m2.pt --data /content/big.npz --rows 64 --tests 1 --step 1e-4 --table 6e-5 --damp .03 --pull .3 --half --every 1 \
  --parts /content/parts2 --out /content/m2a.zdram --keep /content/m2a.pt --tune /content/tune2 2>&1 | quiet | tail -14
python3 tune.py /content/tune2 /content/m2 --rows 2 --steps 30 --every 100 --rate 1e-3 --out /content/tuned2.pt --keep /content/m2b.pt 2>&1 | quiet
python3 zlab.py join /content/m2 --parts /content/parts2 --out /content/m2b.zdram --tuned /content/tuned2.pt 2>&1 | quiet
python3 check.py /content/m2a.zdram /content/m2a.pt /content/m2 2 4
python3 check.py /content/m2b.zdram /content/m2b.pt /content/m2 2 4
