# the file of the small model, compared with the simulation
cd /content/lab
export PYTHONPATH=/content/zd/python
Q='--data /content/big.npz --rows 48 --tests 4 --step 1e-4 --table 6e-5 --damp .03 --pull .3'
bash try.sh /content/s /content/s3.pt "$Q --out /content/q06.zdram --keep /content/keep.pt"
tail -5 /content/last.log
python3 check.py /content/q06.zdram /content/keep.pt /content/s 4 6
