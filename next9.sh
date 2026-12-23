# sums of distances from the mean: with quick products too
cd /content/lab
export PYTHONPATH=/content/zd/python
B="run /content/m2 --stats /content/m2.pt --data /content/big.npz --rows 64 --tests 1 --step 3e-5 --table 2e-5 --damp .03 --pull .3 --half --every 1"
for f in "" --fast; do echo "products: $f"; python3 zlab.py $B $f 2>&1 | grep -v -i warn | grep -E "layer| all |GB for|Error"; done
