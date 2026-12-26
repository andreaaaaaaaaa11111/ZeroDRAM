#!/bin/bash
# Makes the file of gpt-oss-20b on a machine of Colab without a GPU, in /content: colab.sh BRANCH
set -eo pipefail
cd /content
raw=https://raw.githubusercontent.com/andreaaaaaaaaa11111/ZeroDRAM
[ -d z ] || git clone -q --depth 1 -b "${1:-v34}" https://github.com/andreaaaaaaaaa11111/ZeroDRAM z
curl -sfL -o inputs.npz $raw/lab/oss/inputs.npz
pip -q install -U huggingface_hub 2>&1 | tail -1
(cd z && NVCC=none ./build.sh > ../build.log 2>&1; tail -1 ../build.log) &
time hf download openai/gpt-oss-20b --local-dir model --include '*.json' --include '*.jinja' --include 'model-*.safetensors' --include LICENSE --include USAGE_POLICY | tail -1
wait
ls -la model z/python/zerodram/zerodram | awk '{print $5, $9}'
time PYTHONPATH=z/python python z/large/gptoss.py make model gpt-oss-20b.zdram inputs.npz | tail -3
sha256sum gpt-oss-20b.zdram
python lab/oss/patch.py gpt-oss-20b.zdram lab/oss/blocks.npy  # which blocks differ from those of the Mac
echo "wanted: 279fb295a8c236d4e4f545186336125f49af3c12d46bcf0fbc1ba3cb4010b02b"
date
