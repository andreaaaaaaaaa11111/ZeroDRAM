# tuning of the small model: 2 rows per step
cd /content/lab
Q='--data /content/big.npz --rows 192 --tests 4 --step 1e-4 --table 6e-5 --damp .03 --pull .3'
bash try.sh /content/s /content/s3.pt "$Q --tune /content/tune.pt"
python3 tune.py /content/tune.pt /content/s --type float32 --rows 2 --steps 200 --every 100 --rate 1e-3 2>&1 | grep -v -i warn
