# Everything for the whole model on a new machine: engine, packages, texts, weights
cd /content
R=Qwen/Qwen3-30B-A3B-Instruct-2507
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1
[ -d zd ] || git clone -q -b large https://github.com/andreaaaaaaaaa11111/ZeroDRAM.git zd
(cd zd && ./build.sh 2>&1 | tail -2)
pip install -q gguf 2>&1 | tail -1
python3 lab/get.py $R /content/m 1 2>&1 | tail -1
nohup python3 lab/data.py /content/m /content/big.npz 4608 > /content/data.log 2>&1 &
python3 lab/get.py $R /content/m 2>&1 | tail -1
