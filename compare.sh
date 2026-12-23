# other files of the same model on the same texts
cd /content/lab
for f in ${@:-UD-TQ1_0 UD-IQ2_M UD-Q2_K_XL UD-Q3_K_XL Q4_K_M}; do
  python3 zlab.py gguf /content/m --data /content/big2.npz --tests 4 --gguf /content/g/Qwen3-30B-A3B-Instruct-2507-$f.gguf > /content/gguf-$f.log 2>&1
  { echo "== $f"; grep -E "GB| KL |right answers|Error|error:" /content/gguf-$f.log; } | tee -a /content/all.log
done
