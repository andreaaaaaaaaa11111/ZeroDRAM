# statistics of the whole model
cd /content/lab
export PYTHONPATH=/content/zd/python
python3 zlab.py stats /content/m --data /content/big.npz --stats /content/s.pt --rows 384 --more 2048 --fast 2>&1 | grep --line-buffered -v -i warn | tee /content/stats.log
