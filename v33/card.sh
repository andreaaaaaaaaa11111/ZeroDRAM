#!/bin/bash
# DeepSeek V4 on a rented computer with an NVIDIA GPU. Everything stays in /content, the results in /content/out.
#   curl -sL https://raw.githubusercontent.com/andreaaaaaaaaaa11111/ZeroDRAM/lab/v33/card.sh | bash -s [test] [model] [measure]
set -u
cd /content && mkdir -p out m
here() { date +%H:%M:%S; }
raw=https://raw.githubusercontent.com/andreaaaaaaaaaa11111/ZeroDRAM/lab/v33
for step in "$@"; do
    case $step in
    model) # in the background
        nohup python3 -c "
import os, time
os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'
from huggingface_hub import hf_hub_download
t = time.time()
print(hf_hub_download('dgjy/DeepSeek-V4-Flash-0731-ZeroDRAM', 'deepseek-v4-flash.zdram', local_dir='/content/m'), round(time.time() - t), 's')
open('/content/out/model.done', 'w').write('yes')
" > out/model.log 2>&1 &
        ;;
    test)
        nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader
        lscpu | grep -E 'Model name|^CPU\(s\)|Thread'; free -g | sed -n 2p; df -h /content | tail -1
        [ -d z ] || git clone -q --depth 1 -b v33 https://github.com/andreaaaaaaaaaa11111/ZeroDRAM z
        (cd z && git fetch -q --depth 1 origin v33 && git reset -q --hard FETCH_HEAD && git log -1 --format='%h %s' && time ./build.sh) || exit 1
        cd z/tests && echo "$(here) tests" && PYTHONPATH=/content/z/python timeout 1500 python3 -m unittest -v test_gpu 2>&1 | tail -25
        cd /content; echo "$(here) end of the tests"
        ;;
    measure)
        until [ -e out/model.done ]; do sleep 2; done
        curl -sL $raw/card.py -o card.py
        PYTHONPATH=/content/z/python:/content/z/bench python3 -u card.py m/deepseek-v4-flash.zdram out 2>&1 | tee out/card.log
        ;;
    esac
done
