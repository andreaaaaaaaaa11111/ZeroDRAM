# the small dense model: token tables, 8-bit inputs, GGUF files for comparison
cd /content/lab
[ -s /content/big.npz ] || (nice python3 data.py /content/m /content/big.npz 1024 > /content/data.log 2>&1 &)
pip install -q gguf 2>&1 | tail -1
python3 zlab.py stats /content/s --stats /content/s2.pt --rows 32 --length 512 2>&1 | tail -2
mkdir -p /content/g; for q in Q2_K Q3_K_M Q4_K_M; do
hf download unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-$q.gguf --local-dir /content/g > /dev/null 2>&1
python3 zlab.py gguf /content/s --gguf /content/g/Qwen3-0.6B-$q.gguf --tests 4 2>&1 | grep -E 'GB| all |rror'
done
Q='--rows 48 --tests 4 --pull .1'
bash try.sh /content/s /content/s2.pt "$Q --step 1e-4" "$Q --step 1e-4 --exact" "$Q --step 5e-5"
