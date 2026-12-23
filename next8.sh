# first two layers on the A100: quick products against FP32, experts in batches against one after the other
cd /content/lab
export PYTHONPATH=/content/zd/python
quiet() { grep -v -i warn; }
python3 mini.py /content/m /content/m2 2
python3 zlab.py stats /content/m2 --data /content/big.npz --stats /content/m2.pt --rows 24 --more 16 --fast 2>&1 | quiet | tail -2
B="run /content/m2 --stats /content/m2.pt --data /content/big.npz --rows 64 --tests 1 --step 3e-5 --table 2e-5 --damp .03 --pull .3 --half --every 1"
for f in "" --fast; do echo "products: $f"; python3 zlab.py $B $f --tune /content/tune2 2>&1 | quiet | grep -v "=" | tail -11; done
for p in 1 16; do python3 tune.py /content/tune2 /content/m2 --rows 8 --steps 20 --every 100 --pack $p 2>&1 | quiet | grep -E "all|step|free"; done
