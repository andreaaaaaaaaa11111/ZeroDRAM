# new statistics, order of the dimensions, cache
cd /content/lab
python3 zlab.py stats /content/s --data /content/big.npz --rows 48 --stats /content/s3.pt 2>&1 | grep -v -i warn | tail -5
Q='--data /content/big.npz --rows 48 --tests 4 --step 1e-4 --table 6e-5 --damp .03 --pull .3'
bash try.sh /content/s /content/s3.pt "$Q --plain" "$Q" "$Q --exact"
