# the whole way with the small model: statistics, compression, tuning with new texts, file, comparison
cd /content/lab
export PYTHONPATH=/content/zd/python
python3 zlab.py stats /content/s --data /content/big.npz --stats /content/s4.pt --rows 96 2>&1 | grep -v -i warn | tail -3
rm -rf /content/parts
bash try.sh /content/s /content/s4.pt "--data /content/big.npz --rows 48 --tests 4 --step 1e-4 --table 6e-5 --damp .03 --pull .3 --half --out /content/a.zdram --keep /content/a.pt --tune /content/tune.pt"
tail -3 /content/last.log
python3 tune.py /content/tune.pt /content/s --type float32 --rows 2 --steps 60 --every 100 --rate 1e-3 --out /content/tuned.pt --keep /content/b.pt 2>&1 | grep -v -i warn
python3 zlab.py join /content/s --out /content/b.zdram --tuned /content/tuned.pt 2>&1 | grep -v -i warn
python3 check.py /content/a.zdram /content/a.pt /content/s 2 6
python3 check.py /content/b.zdram /content/b.pt /content/s 2 6
