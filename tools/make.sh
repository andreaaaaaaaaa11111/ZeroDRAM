#!/bin/bash
# Makes the weight files of docs/results.md from public files.
#
#   tools/make.sh 135m [DIRECTORY]    exact files in seconds, then the compact ones (about half an hour)
#   tools/make.sh 360m [DIRECTORY]    the same with the larger model (about an hour)
#   EXACT=1 tools/make.sh 135m        only the exact files
#
# DIRECTORY (models) receives the results, and DIRECTORY/source the downloads: the INT8 export of SmolLM2 and for 135m
# also its 8-bit GGUF file from huggingface.co, and two text corpora of NLTK from GitHub. Every download is compared
# with a checksum. The models are licensed under Apache-2.0. Steps whose result is there are skipped, so the script can
# be stopped and started again. PYTHON: an interpreter with numpy and onnx (python3).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
size=${1:-}
to=${2:-$here/models}
python=${PYTHON:-python3}
hub=https://huggingface.co
nltk=https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora
case $size in
135m)
    export=$hub/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681
    sum=0fab87142e3eb1fcacb881f8282e7473e62ad66920c347b81f088da6fda2da37
    ;;
360m)
    export=$hub/onnx-community/SmolLM2-360M-Instruct-ONNX/resolve/fe7c7db4c8921c9e3fa1c65cfd296fb3b1b1a8f9
    sum=5ee6c8dc6791050d8779687a16c8167643a234e00ea41e06a92e05f88003dbb3
    ;;
*)
    sed -n '2,/^set/p' "$0" | sed '$d; s/^# \{0,1\}//'
    exit 2
    ;;
esac

[[ -x $here/python/zerodram/zerodram ]] || "$here/build.sh"
export PYTHONPATH=$here/python
source=$to/source
mkdir -p "$source/$size"

fetch() { # URL SHA-256 FILE
    if [[ ! -e $3 ]]; then
        echo "download $1"
        curl -fL --progress-bar -o "$3.part" "$1"
        mv "$3.part" "$3"
    fi
    if [[ $(openssl dgst -sha256 -r "$3" | cut -c1-64) != "$2" ]]; then
        echo "$3 is not the expected file. Delete it and try again" >&2
        exit 1
    fi
}
zd() { "$python" -m zerodram "$@"; }
make() { # FILE COMMAND ..., unless the file exists
    [[ -e $1 ]] || "${@:2}"
}

fetch "$export/onnx/model_int8.onnx" $sum "$source/$size/model_int8.onnx"
fetch "$export/tokenizer.json" 7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7 \
    "$source/$size/tokenizer.json"
fetch "$export/tokenizer_config.json" 7b85619980209ca801effcd87e5df7084a21abc3d8b8d27003a6b4ffcce170ef \
    "$source/$size/tokenizer_config.json"
name=SmolLM2-$(tr m M <<<"$size")-Instruct
about=(--tokenizer "$source/$size/tokenizer.json" --tokenizer-config "$source/$size/tokenizer_config.json"
    --name "$name" --license Apache-2.0 --origin "$hub/HuggingFaceTB/$name")
exact=$to/exact-$size.zdram
fast=$to/exact-$size-fast.zdram
make "$exact" zd convert "$source/$size/model_int8.onnx" "$exact" "${about[@]}"
make "$fast" zd convert "$source/$size/model_int8.onnx" "$fast" "${about[@]}" --plain
[[ -z ${EXACT:-} ]] || exit 0

fetch $nltk/gutenberg.zip 2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611 "$source/gutenberg.zip"
fetch $nltk/udhr.zip 97e4c9dfa4a402f243d60b03d511afb04cf63f92f9ad1be9108b511448c329fa "$source/udhr.zip"
make "$source/texts" "$python" "$here/tools/calibration.py" "$source/gutenberg.zip" "$source/udhr.zip" "$source/texts"
samples=$source/$size/samples.npy
make "$samples" zd samples "$fast" "$samples" "$source"/texts/*.txt --windows 100000 --chats 1400 \
    --prompts "$source/texts/questions"

if [[ $size = 135m ]]; then
    fetch $hub/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf \
        5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 "$source/$size/model-Q8_0.gguf"
    steps=("$source/$size/model-Q8_0.gguf")
else # no better source with a known checksum: the INT8 export, so its errors stay
    steps=("$source/$size/model_int8.onnx" --layers 4.45e-5 --table 7.3e-5)
fi
plain=$source/$size/compact.zdram # without the table of likely next tokens
make "$plain" zd compress "${steps[0]}" "$plain" --samples "$samples" "${about[@]}" "${steps[@]:1}"

# The table of likely next tokens, from text that the model writes itself. The large model takes that of the small one:
# this saves time, and the table saves about as many passes in its answers.
compact=$to/compact-$size.zdram
written=$source/135m/written.npy
[[ -e $written ]] || written=$source/$size/written.npy
make "$written" zd guesses "$plain" "$compact" --save "$written"
zd guesses "$plain" "$compact" --rows "$written"
zd repack "$compact" "$to/compact-$size-fast.zdram" --plain
for f in "$exact" "$fast"; do
    zd guesses "$f" "$f" --rows "$written"
done
ls -l "$to"/*-"$size"*.zdram
